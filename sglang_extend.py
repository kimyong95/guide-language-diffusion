"""SGLang 0.5.23 extended with group generation: requests sharing custom_params["group"] generate the same tokens, each
picked from the product of the group's requests' distributions, and are scheduled together.

GroupLogitProcessor picks each group's token and gives it to all of its requests. run_group_scheduler_process keeps a
group's requests in the same batches: GroupPrefillAdder prefills them through SGLang's chunked prefill, each up to its
last input token, then extends all of their last input tokens in one batch, and group_retract_decode retracts them
together. group_completions serves a group over HTTP.
"""

import functools
import os
import types
import uuid

import torch
from fastapi import Request
from pydantic import BaseModel, Field, FiniteFloat, PositiveInt
from sglang.srt.entrypoints.engine import Engine
from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest
from sglang.srt.layers.sampler import Sampler
from sglang.srt.managers.io_struct import GenerateReqInput
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.schedule_policy import AddReqResult, PrefillAdder
from sglang.srt.managers.scheduler import Scheduler, run_scheduler_process
from sglang.srt.sampling.custom_logit_processor import CustomLogitProcessor
from sglang.srt.sampling.sampling_params import TOP_K_ALL

# Read by the scheduler processes, spawned after this import, so that every TP rank takes the same token.
os.environ["SYNC_TOKEN_IDS_ACROSS_TP"] = "1"


def group(req):
    """The group of an SGLang request from group_generate, None for one from generate."""
    return (req.sampling_params.custom_params or {}).get("group")


def sample_tokens(probs, all_sampling_params):
    """One token per row, by SGLang's own Sampler._sample_from_probs.

    Args:
        probs: (G, V), each row's softmax at its temperature
        all_sampling_params: list (G) of SamplingParams, each row's

    Returns:
        (G) int
    """
    top_ks = [sampling_params.top_k for sampling_params in all_sampling_params]
    top_ps = [sampling_params.top_p for sampling_params in all_sampling_params]
    min_ps = [sampling_params.min_p for sampling_params in all_sampling_params]
    need_top_k_sampling = any(top_k != TOP_K_ALL for top_k in top_ks)
    need_top_p_sampling = any(top_p != 1.0 for top_p in top_ps)
    need_min_p_sampling = any(min_p > 0 for min_p in min_ps)
    sampling_info = types.SimpleNamespace(
        sampling_mask_batch_indices=None,
        sampling_seed=None,
        top_ks=torch.tensor(top_ks, dtype=torch.int32, device=probs.device),
        top_ps=torch.tensor(top_ps, dtype=torch.float, device=probs.device),
        min_ps=torch.tensor(min_ps, dtype=torch.float, device=probs.device),
        need_top_k_sampling=need_top_k_sampling,
        need_top_p_sampling=need_top_p_sampling,
        need_min_p_sampling=need_min_p_sampling,
        max_top_k=max(top_ks),
    )
    simple_sampling_case = not (need_top_k_sampling or need_top_p_sampling or need_min_p_sampling)
    # _sample_from_probs uses no attribute of self.
    return Sampler._sample_from_probs(None, probs, sampling_info, None, simple_sampling_case)[0]


class GroupLogitProcessor(CustomLogitProcessor):
    """Samples each group's next token from the product of its requests' distributions under the group's sampling
    parameters, as SGLang's Sampler samples a request's, and leaves it the only finite logit in each of the group's rows.

    The product is q ∝ Π_k p_k^w_k of p_k, the model under the group's request k, and w_k, the request's weight. A
    row's custom_params hold its group, the group's size G and its request's weight; its sampling parameters are its
    request's own. TP ranks sample on their own, so SYNC_TOKEN_IDS_ACROSS_TP has SGLang make them agree.
    """

    def __call__(self, logits, custom_param_list):
        """
        Args:
            logits: (B, V), one row per request of a group
            custom_param_list: list (B) of dict, each row's custom_params, its request at "__req__"

        Returns:
            (B, V), modified in place; the row of a request with input left to prefill, whose token SGLang discards,
            as given

        Raises:
            RuntimeError: a group has other than its size of requests sampling in the batch
        """
        rows = [i for i, params in enumerate(custom_param_list) if params["__req__"].extend_end >= len(params["__req__"].full_untruncated_fill_ids)]
        if not rows:
            return logits
        custom_param_list = [custom_param_list[i] for i in rows]
        groups = {}
        for i, params in enumerate(custom_param_list):
            groups.setdefault(params["group"], []).append(i)
        if any(len(members) != custom_param_list[members[0]]["size"] for members in groups.values()):
            raise RuntimeError(f"groups split across batches, requests per group: { {group: len(members) for group, members in groups.items()} }")

        group_indices = {group: g for g, group in enumerate(groups)}
        rows_group = torch.tensor([group_indices[params["group"]] for params in custom_param_list], device=logits.device)
        weights = torch.tensor([params["weight"] for params in custom_param_list], dtype=torch.double, device=logits.device)
        # Finite, so that the matmul's zeros for other groups' rows give 0, not NaN; 0 · log 0 = 0.
        weighted_log_p = logits[rows].double().log_softmax(-1).mul_(weights[:, None]).nan_to_num_(nan=0.)
        log_q = torch.nn.functional.one_hot(rows_group).T.double() @ weighted_log_p  # (G, V), unnormalized
        all_sampling_params = [custom_param_list[members[0]]["__req__"].sampling_params for members in groups.values()]
        temperatures = torch.tensor([sampling_params.temperature for sampling_params in all_sampling_params], dtype=torch.double, device=logits.device)
        tokens = sample_tokens(log_q.div_(temperatures[:, None]).softmax(-1).float(), all_sampling_params)
        logits[rows] = torch.full_like(logits[rows], float("-inf")).scatter_(1, tokens[rows_group, None].long(), 0)
        return logits


class GroupPrefillAdder(PrefillAdder):
    """SGLang's PrefillAdder that has a group's requests sample their first token in the same batch.

    A group opens at a request of it once the batch has rows for all of its requests. Each of its requests is then
    prefilled as the scheduler's chunked request, up to its last input token, and parked in scheduler.parked_reqs;
    once all are, they extend their last input tokens in one batch. Other requests wait while a group is open.
    """

    def __init__(self, *args, scheduler, **kwargs):
        super().__init__(*args, **kwargs)
        self.scheduler = scheduler

    def add_one_req(self, req, has_chunked_req, truncation_align_size):
        open_reqs = [r for r in (*self.scheduler.parked_reqs, self.scheduler.chunked_req) if r is not None and group(r)]
        open_group = group(open_reqs[0]) if open_reqs else None
        if open_group is None and group(req) is None:
            return super().add_one_req(req, has_chunked_req, truncation_align_size)
        if has_chunked_req:
            return AddReqResult.OTHER
        if open_group is not None and group(req) != open_group:
            return AddReqResult.CONTINUE
        if open_group is None:
            size = req.sampling_params.custom_params["size"]
            num_held_rows = sum(r.kv.holds_kv for r in self.can_run_list)
            if len(self.can_run_list) + size > self.scheduler.get_num_allocatable_reqs(len(self.running_batch.reqs), running_batch=self.running_batch, num_held_rows=num_held_rows):
                return AddReqResult.NO_TOKEN

        context_len = len(req.full_untruncated_fill_ids) - 1 - req.prefix_len
        self.rem_chunk_tokens = context_len if self.rem_chunk_tokens is None else min(self.rem_chunk_tokens, context_len)
        result = super().add_one_req(req, has_chunked_req, truncation_align_size)
        return AddReqResult.OTHER if result == AddReqResult.CONTINUE else result

    def add_chunked_req(self, req):
        if group(req) is None:
            return super().add_chunked_req(req)
        context_len = len(req.full_untruncated_fill_ids) - 1 - req.prefix_len
        if context_len > 0:
            self.chunked_req_limit = context_len if self.chunked_req_limit is None else min(self.chunked_req_limit, context_len)
            return super().add_chunked_req(req)

        if req not in self.scheduler.parked_reqs:
            self.scheduler.parked_reqs += (req,)
        parked_reqs = self.scheduler.parked_reqs
        if len(parked_reqs) < req.sampling_params.custom_params["size"]:
            return None
        num_added, attributes, memory_budget_attributes = len(self.can_run_list), dict(vars(self)), dict(vars(self.memory_budget))
        self.chunked_req_limit = None
        for parked_req in parked_reqs:
            parked_req.init_next_round_input()
            super().add_chunked_req(parked_req)
        if len(self.can_run_list) - num_added < len(parked_reqs):
            for parked_req in parked_reqs:
                parked_req.extend_end = parked_req.prefix_len
            del self.can_run_list[num_added:]
            vars(self).update(attributes)
            vars(self.memory_budget).update(memory_budget_attributes)
            if not self.running_batch.reqs:
                raise RuntimeError(f"the KV cache cannot hold group {group(req)} even alone")
            return req  # stays the chunked request, so that the next prefill retries
        self.scheduler.parked_reqs = ()
        return None


def group_decode_retraction_order(reqs, decode_retraction_order=ScheduleBatch._get_decode_retraction_order):
    """ScheduleBatch._get_decode_retraction_order with each group's requests moved up to its first."""
    indices = {}
    for i in decode_retraction_order(reqs):
        indices.setdefault(group(reqs[i]) or reqs[i].rid, []).append(i)
    return [i for group_indices in indices.values() for i in group_indices]


def group_retract_decode(batch, retract_decode=ScheduleBatch.retract_decode):
    """ScheduleBatch.retract_decode, then retracting the requests left of each group it retracted part of."""
    retracted_reqs, new_token_ratio, reqs_to_abort = retract_decode(batch)
    groups = {group(req) for req in retracted_reqs} - {None}
    keep_indices = [i for i, req in enumerate(batch.reqs) if group(req) not in groups]
    for i, req in enumerate(batch.reqs):
        if group(req) in groups:
            batch.release_req(i, len(keep_indices))
            retracted_reqs.append(req)
    batch.filter_batch(keep_indices=keep_indices)
    return retracted_reqs, new_token_ratio, reqs_to_abort


def run_group_scheduler_process(*args, **kwargs):
    """SGLang's run_scheduler_process, groups admitted by GroupPrefillAdder and retracted by group_retract_decode."""
    Scheduler.parked_reqs = ()
    Scheduler.get_prefill_adder_class = lambda self: functools.partial(GroupPrefillAdder, scheduler=self)
    ScheduleBatch._get_decode_retraction_order = staticmethod(group_decode_retraction_order)
    ScheduleBatch.retract_decode = group_retract_decode
    return run_scheduler_process(*args, **kwargs)


class GroupEngine(Engine):
    """SGLang's Engine, its scheduler processes run by run_group_scheduler_process."""

    run_scheduler_process_func = staticmethod(run_group_scheduler_process)


class GumbelLogitProcessor(CustomLogitProcessor):
    """Reuses one vocabulary-indexed Gumbel vector throughout each completion."""

    def __call__(self, logits, custom_param_list):
        for row, params in zip(logits, custom_param_list, strict=True):
            if "noise_tensor" not in params:
                params["noise_tensor"] = torch.tensor(params["noise"], device=row.device, dtype=torch.float32)
            noise = params["noise_tensor"]
            scores = row.float() / params["temperature"]
            k = params["top_k"]
            if k > 0 or params["top_p"] < 1 or params["min_p"] > 0:
                scores, ids = scores.topk(k if k > 0 else scores.numel())
                probs = scores.softmax(0)
                excluded = probs.cumsum(0) - probs >= params["top_p"]
                excluded |= probs < params["min_p"] * probs[0]
                scores.masked_fill_(excluded, -torch.inf)
                noise = noise[ids]
            else:
                ids = None
            winner = (scores + noise).argmax(0, keepdim=True)
            row.fill_(-torch.inf).scatter_(0, winner if ids is None else ids[winner], 0.)
        return logits


class GumbelCompletionRequest(ChatCompletionRequest):
    """Supply one finite Gumbel draw per model vocabulary ID, including padded IDs."""

    gumbel_noise: list[FiniteFloat]
    temperature: FiniteFloat = Field(default=1., gt=0)
    top_k: int = -1
    top_p: FiniteFloat = Field(default=1., gt=0, le=1)
    min_p: FiniteFloat = Field(default=0., ge=0, le=1)


async def gumbel_completions(request: GumbelCompletionRequest, raw_request: Request):
    """Applies temperature and truncation before fixed Gumbel-Max at every step."""
    from sglang.srt.entrypoints.http_server import openai_v1_chat_completions
    chat = raw_request.app.state.openai_serving_chat
    size = chat.tokenizer_manager.model_config.vocab_size
    if len(request.gumbel_noise) != size:
        return chat.create_error_response(f"gumbel_noise needs {size} values, got {len(request.gumbel_noise)}")
    if request.top_k != -1 and not 1 <= request.top_k <= size:
        return chat.create_error_response(f"top_k must be -1 or between 1 and {size}")
    if request.n != 1:
        return chat.create_error_response("One Gumbel vector requires n=1")

    # Let SGLang apply penalties, then greedily take the processor's single winner.
    request.custom_params = dict(noise=request.gumbel_noise, temperature=request.temperature,
                                 top_k=request.top_k, top_p=request.top_p, min_p=request.min_p)
    request.custom_logit_processor = GumbelLogitProcessor.to_str()
    request.temperature, request.top_k, request.top_p, request.min_p = 0., 1, 1., 0.
    return await openai_v1_chat_completions(request, raw_request)


class GroupCompletionRequest(BaseModel, extra="forbid"):
    """A group of prompts to generate one response from.

    Attributes:
        messages: list (G), each prompt's messages
        weights: list (G), each prompt's weight w_k in the product Π_k p_k^w_k
        temperature, top_k, top_p, min_p: applied to the product, greedy at temperature 0
        presence_penalty, repetition_penalty: applied to each p_k
    """

    model: str
    messages: list[list[dict]]
    weights: list[FiniteFloat]
    max_completion_tokens: PositiveInt
    chat_template_kwargs: dict | None = None
    temperature: FiniteFloat = 0.
    top_k: int = -1
    top_p: FiniteFloat = 1.
    min_p: FiniteFloat = 0.
    presence_penalty: FiniteFloat = 0.
    repetition_penalty: FiniteFloat = 1.


async def group_completions(request: GroupCompletionRequest, raw_request: Request):
    """Generates one response from the product of a group's distributions, in the format of /v1/chat/completions."""
    from sglang.srt.entrypoints.http_server import get_global_state
    chat = raw_request.app.state.openai_serving_chat
    tokenizer_manager = chat.tokenizer_manager
    size = len(request.messages)
    try:
        if not 0 < size == len(request.weights):
            raise ValueError(f"{size} prompts and {len(request.weights)} weights; a group needs as many of both, at least one")

        input_ids = []
        for messages in request.messages:
            prompt, _ = chat._convert_to_internal_request(ChatCompletionRequest(
                model=request.model, messages=messages, chat_template_kwargs=request.chat_template_kwargs,
            ))
            input_ids.append(prompt.input_ids or tokenizer_manager.tokenizer.encode(prompt.text))
        custom_params = {"group": uuid.uuid4().hex, "size": size}
        sampling_params = [
            {"temperature": request.temperature, "top_k": request.top_k, "top_p": request.top_p, "min_p": request.min_p,
             "presence_penalty": request.presence_penalty, "repetition_penalty": request.repetition_penalty,
             "max_new_tokens": request.max_completion_tokens, "custom_params": {**custom_params, "weight": weight}}
            for weight in request.weights
        ]

        # SGLang would wait forever for a group over these limits, or cut its requests at different lengths.
        info = get_global_state().scheduler_info
        max_running_requests = (await tokenizer_manager.get_internal_state())[0]["effective_max_running_requests_per_dp"]
        num_tokens = [len(ids) + request.max_completion_tokens for ids in input_ids]
        if size > max_running_requests:
            raise ValueError(f"a group of {size} prompts exceeds the server's {max_running_requests} running requests")
        if max(num_tokens) > info["max_req_input_len"] or sum(num_tokens) > info["max_total_num_tokens"]:
            raise ValueError(f"the group's prompts and max_completion_tokens exceed {info['max_req_input_len']} tokens for one prompt or {info['max_total_num_tokens']} in total")

        reqs = GenerateReqInput(input_ids=input_ids, sampling_params=sampling_params, custom_logit_processor=GroupLogitProcessor.to_str())
        # Without the HTTP request, a disconnect cannot abort part of the group, which would stop the server.
        outputs = await tokenizer_manager.generate_request(reqs, None).__anext__()
    except ValueError as error:
        return chat.create_error_response(str(error))
    return {
        "model": request.model,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": outputs[0]["text"]},
            "finish_reason": outputs[0]["meta_info"]["finish_reason"]["type"],
        }],
    }

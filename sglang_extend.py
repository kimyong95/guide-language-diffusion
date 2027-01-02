"""SGLang 1.0.1 extended with group generation: requests sharing custom_params["group"] generate the same tokens, each
picked from the product of the group's requests' distributions.

SGLang prefills a group's requests in any batches, each without its last token, which GroupLogitProcessor outputs at the
end of the prefill. SGLang then decodes them together, one token per step, each picked by GroupLogitProcessor and given
to all of them. run_group_scheduler_process keeps groups whole:

- group-FCFS: GroupPrefillAdder starts to prefill a group, first come first served, once all of its requests fit.
- group-retraction: group_retract_decode retracts all of a group's requests when memory runs out.
- group-abort: group_abort_request aborts all of a group's requests when any one is aborted.
- group-decoding: group_update_running_batch asserts that only whole groups decode.

group_completions serves a group over HTTP.
"""

import collections
import copy
import os
import uuid

import numpy as np
import torch
from fastapi import Request
from pydantic import BaseModel, FiniteFloat, PositiveInt
from sglang.srt.entrypoints.engine import Engine
from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest
from sglang.srt.layers.attention import qwen_sparse_attn_backend
from sglang.srt.layers.sampler import Sampler
from sglang.srt.managers import schedule_batch, scheduler
from sglang.srt.managers.io_struct import GenerateReqInput
from sglang.srt.managers.req import Req
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.prefill_admission import CLIP_MAX_NEW_TOKENS, AddReqResult, PrefillAdder
from sglang.srt.runtime_context import get_schedule
from sglang.srt.sampling.custom_logit_processor import CustomLogitProcessor
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo, SamplingFacts

# Read by the scheduler processes, spawned after this import, so that every TP rank takes the same token.
os.environ["SGLANG_SYNC_TOKEN_IDS_ACROSS_TP"] = "1"


def group(req):
    """The group of an SGLang request from group_generate, None for one from generate."""
    return (req.sampling_params.custom_params or {}).get("group")


def group_requests(input_ids, weights, sampling_params):
    """One group's SGLang requests, one per prompt.

    A request leaves its prompt's last token to custom_params["last_token"], which it outputs first: the group's
    response is what follows the first output token.

    Args:
        input_ids: list (G) of list of int, each prompt's tokens
        weights: list (G) of float, each prompt's weight w_k in the product Π_k p_k^w_k
        sampling_params: dict, the group's SGLang sampling parameters, max_new_tokens included

    Returns:
        list (G) of list of int, each request's input_ids
        list (G) of dict, each request's sampling_params
    """
    custom_params = {"group": uuid.uuid4().hex, "size": len(input_ids)}
    return [ids[:-1] for ids in input_ids], [
        {**sampling_params, "max_new_tokens": sampling_params["max_new_tokens"] + 1,
         "custom_params": {**custom_params, "weight": weight, "last_token": ids[-1]}}
        for ids, weight in zip(input_ids, weights, strict=True)
    ]


def is_prefilling(req):
    """Whether req is yet to output the token after its prefill, whose input is full_untruncated_fill_ids."""
    return len(req.origin_input_ids) + len(req.output_ids) == len(req.full_untruncated_fill_ids)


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
    facts = SamplingFacts.from_top_ks(
        min(top_ks), max(top_ks), need_top_p=any(top_p != 1.0 for top_p in top_ps), need_min_p=any(min_p > 0 for min_p in min_ps),
    )
    sampling_info = SamplingBatchInfo(
        vocab_size=probs.shape[-1],
        top_ks=torch.tensor(top_ks, dtype=torch.int32, device=probs.device),
        top_ps=torch.tensor(top_ps, dtype=torch.float, device=probs.device),
        min_ps=torch.tensor(min_ps, dtype=torch.float, device=probs.device),
        facts=facts,
    )
    # _sample_from_probs uses no attribute of self.
    return Sampler._sample_from_probs(None, probs, sampling_info, None, not facts.truncates)[0]


class GroupLogitProcessor(CustomLogitProcessor):
    """Picks each request's next token and leaves it the only finite logit in the request's row.

    A prefilling request outputs its last_token. A decoding group samples one token for all of its requests from the
    product of their distributions under the group's sampling parameters, as SGLang's Sampler samples a request's.

    The product is q ∝ Π_k p_k^w_k of p_k, the model under the group's request k, and w_k, the request's weight. A
    row's custom_params are its request's from group_requests; its sampling parameters are its request's own.
    """

    def __call__(self, logits, custom_param_list):
        """
        Args:
            logits: (B, V), one row per request of a group
            custom_param_list: list (B) of dict, each row's custom_params, its request at "__req__"

        Returns:
            (B, V), modified in place

        Raises:
            RuntimeError: a group has other than its size of requests decoding in the batch
        """
        tokens = torch.tensor([params["last_token"] for params in custom_param_list], device=logits.device)
        rows = [i for i, params in enumerate(custom_param_list) if not is_prefilling(params["__req__"])]
        if rows:
            tokens[rows] = self.sample_groups(logits[rows], [custom_param_list[i] for i in rows])
        return logits.fill_(float("-inf")).scatter_(1, tokens[:, None], 0)

    def sample_groups(self, logits, custom_param_list):
        """The next token of each row's group, (B) int64, from __call__'s arguments with only decoding requests."""
        groups = {}
        for i, params in enumerate(custom_param_list):
            groups.setdefault(params["group"], []).append(i)
        if any(len(members) != custom_param_list[members[0]]["size"] for members in groups.values()):
            raise RuntimeError(f"groups split across batches, requests per group: { {group: len(members) for group, members in groups.items()} }")

        group_indices = {group: g for g, group in enumerate(groups)}
        rows_group = torch.tensor([group_indices[params["group"]] for params in custom_param_list], device=logits.device)
        weights = torch.tensor([params["weight"] for params in custom_param_list], dtype=torch.double, device=logits.device)
        # Finite, so that the matmul's zeros for other groups' rows give 0, not NaN; 0 · log 0 = 0.
        weighted_log_p = logits.double().log_softmax(-1).mul_(weights[:, None]).nan_to_num_(nan=0.)
        log_q = torch.nn.functional.one_hot(rows_group).T.double() @ weighted_log_p  # (G, V), unnormalized
        all_sampling_params = [custom_param_list[members[0]]["__req__"].sampling_params for members in groups.values()]
        temperatures = torch.tensor([sampling_params.temperature for sampling_params in all_sampling_params], dtype=torch.double, device=logits.device)
        tokens = sample_tokens(log_q.div_(temperatures[:, None]).softmax(-1).float(), all_sampling_params)
        return tokens[rows_group].long()


def group_reset_for_retract(req, reset_for_retract=Req.reset_for_retract):
    """Req.reset_for_retract, a group's request leaving its last output token to last_token, as group_requests its
    prompt's."""
    if group(req) and not is_prefilling(req):
        req.sampling_params.custom_params["last_token"] = req.output_ids.pop()
    reset_for_retract(req)


class GroupPrefillAdder(PrefillAdder):
    """SGLang's PrefillAdder with group-FCFS: a group waits at the front of the waiting queue until all of its requests
    fit, which are then all prefilled before the next decode step.

    Attributes:
        scheduler: the process's Scheduler, set by get_group_prefill_adder_class
    """

    scheduler = None

    def add_one_req(self, req, has_chunked_req, truncation_align_size):
        # The memory left does not count the rest of an unfinished chunked request, so only its own group may join it.
        chunked_req = self.new_chunked_req or self.scheduler.chunked_req
        if chunked_req is not None and group(req) != group(chunked_req):
            return AddReqResult.OTHER
        if group(req):
            # Requests leave the waiting queue after the pass that adds them.
            group_reqs = [r for r in self.scheduler.waiting_queue if group(r) == group(req)]
            is_first = len(group_reqs) == req.sampling_params.custom_params["size"] and req is group_reqs[0]
            if is_first and not self.fits(group_reqs):
                return AddReqResult.NO_TOKEN
        return super().add_one_req(req, has_chunked_req, truncation_align_size)

    def fits(self, reqs):
        """Whether waiting requests all fit in the request slots and the KV memory left, each charged as add_one_req
        charges it once added."""
        num_allocatable_reqs = self.scheduler.get_num_allocatable_reqs(
            len(self.running_batch.reqs), running_batch=self.running_batch, num_held_rows=sum(r.kv.holds_kv for r in self.can_run_list),
        )
        num_tokens = sum(
            self.ceil_paged_tokens(len(r.origin_input_ids) + len(r.output_ids)) + self.per_req_token_overhead + self._admitted_decode_tokens(r)
            for r in reqs
        )
        return len(self.can_run_list) + len(reqs) <= num_allocatable_reqs and num_tokens < self.rem_total_tokens


def get_group_prefill_adder_class(self):
    """Scheduler.get_prefill_adder_class, returning GroupPrefillAdder."""
    GroupPrefillAdder.scheduler = self
    return GroupPrefillAdder


def get_split_reqs(batch):
    """The requests of batch whose group is not all in it."""
    num_reqs = collections.Counter(map(group, batch.reqs))
    return [req for req in batch.reqs if group(req) and num_reqs[group(req)] < req.sampling_params.custom_params["size"]]


def group_update_running_batch(self, batch, update_running_batch=Scheduler.update_running_batch):
    """Scheduler.update_running_batch, first asserting group-decoding: each group in batch is whole."""
    split_reqs = get_split_reqs(batch)
    assert not split_reqs, f"split groups about to decode, requests per group: {dict(collections.Counter(map(group, split_reqs)))}"
    return update_running_batch(self, batch)


def group_decode_retraction_order(reqs, decode_retraction_order=schedule_batch.decode_retraction_order):
    """schedule_batch.decode_retraction_order with each group's requests moved up to its first."""
    indices = {}
    for i in decode_retraction_order(reqs):
        indices.setdefault(group(reqs[i]) or reqs[i].rid, []).append(i)
    return [i for group_indices in indices.values() for i in group_indices]


def group_retract_decode(*, batch, request_retirer, retract_decode=schedule_batch.retract_decode):
    """schedule_batch.retract_decode with group-retraction: then retracts the requests left of a group it retracted part
    of."""
    retracted_reqs, new_token_ratio, reqs_to_abort = retract_decode(batch=batch, request_retirer=request_retirer)
    split_reqs = get_split_reqs(batch)
    for req in split_reqs:
        request_retirer.retract(req, evict_for_req_count=0, offload_kv=True)
    batch.filter_batch(reqs_to_exclude=split_reqs)
    return retracted_reqs + split_reqs, new_token_ratio, reqs_to_abort


def group_abort_request(self, recv_req, abort_request=Scheduler.abort_request):
    """Scheduler.abort_request with group-abort: aborting any request in a group aborts all of its siblings in the
    same tick so groups are never split across waiting or running batches."""
    if recv_req.abort_all:
        return abort_request(self, recv_req)
    all_reqs = [
        *(req for request_list in self.request_lists().values() for req in request_list),
        *self.collect_inflight_reqs(),
    ]
    aborted_groups = {group(req) for req in all_reqs if group(req) and recv_req.matches(req.rid)}
    abort_request(self, recv_req)
    seen_rids = set()
    for req in all_reqs:
        if group(req) in aborted_groups and not recv_req.matches(req.rid) and req.rid not in seen_rids:
            seen_rids.add(req.rid)
            sibling_req = copy.copy(recv_req)
            sibling_req.rid = req.rid
            abort_request(self, sibling_req)


def run_group_scheduler_process(*args, **kwargs):
    """SGLang's run_scheduler_process with group-FCFS, group-retraction, group-abort and group-decoding, and Qwen4's
    sparse decode run by SGLang's Triton kernel before Hopper."""
    # The default kernel fails to compile before Hopper: https://github.com/sgl-project/sglang/pull/58729
    qwen_sparse_attn_backend.is_hip = lambda: torch.cuda.get_device_capability()[0] < 9
    Req.reset_for_retract = group_reset_for_retract
    Scheduler.get_prefill_adder_class = get_group_prefill_adder_class
    Scheduler.update_running_batch = group_update_running_batch
    Scheduler.abort_request = group_abort_request
    schedule_batch.decode_retraction_order = group_decode_retraction_order
    scheduler.retract_decode = group_retract_decode
    return scheduler.run_scheduler_process(*args, **kwargs)


class GroupEngine(Engine):
    """SGLang's Engine, its scheduler processes run by run_group_scheduler_process."""

    run_scheduler_process_func = staticmethod(run_group_scheduler_process)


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

        # SGLang would wait forever for a group over these limits, or cut its requests at different lengths.
        info = get_global_state().scheduler_info
        max_running_requests = (await tokenizer_manager.get_internal_state())[0]["effective_max_running_requests_per_dp"]
        num_tokens = [len(ids) + request.max_completion_tokens for ids in input_ids]
        # GroupPrefillAdder.fits charges this on top of num_tokens to a group retracted at its last token.
        num_extra_tokens = size * (min(request.max_completion_tokens + 1, CLIP_MAX_NEW_TOKENS) + 2 * get_schedule().page_size)
        max_total_num_tokens = info["max_total_num_tokens"] - num_extra_tokens
        if size > max_running_requests:
            raise ValueError(f"a group of {size} prompts exceeds the server's {max_running_requests} running requests")
        if max(num_tokens) > info["max_req_input_len"] or sum(num_tokens) > max_total_num_tokens:
            raise ValueError(f"the group's prompts and max_completion_tokens exceed {info['max_req_input_len']} tokens for one prompt or {max_total_num_tokens} in total")

        input_ids, sampling_params = group_requests(input_ids, request.weights, {
            "temperature": request.temperature, "top_k": request.top_k, "top_p": request.top_p, "min_p": request.min_p,
            "presence_penalty": request.presence_penalty, "repetition_penalty": request.repetition_penalty,
            "max_new_tokens": request.max_completion_tokens,
        })
        reqs = GenerateReqInput(input_ids=input_ids, sampling_params=sampling_params, custom_logit_processor=GroupLogitProcessor.to_str())
        outputs = await tokenizer_manager.generate_request(reqs, raw_request).__anext__()
    except ValueError as error:
        return chat.create_error_response(str(error))
    return {
        "model": request.model,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": tokenizer_manager.tokenizer.decode(outputs[0]["output_ids"][1:], skip_special_tokens=True)},
            "finish_reason": outputs[0]["meta_info"]["finish_reason"]["type"],
        }],
    }


class LogProbsRequest(BaseModel, extra="forbid"):
    """Scores responses under N candidate prompts server-side, returning mean per-token log-probabilities (N, M)."""

    model: str
    messages: list[list[dict]]
    responses: list[str]
    chat_template_kwargs: dict | None = None


async def log_probs(request: LogProbsRequest, raw_request: Request):
    """Prefill-only endpoint scoring each response under all N candidate prompts, returning mean_logprobs (N, M)."""
    from sglang.srt.entrypoints.http_server import get_global_state
    chat = raw_request.app.state.openai_serving_chat
    tokenizer_manager = chat.tokenizer_manager
    tok = tokenizer_manager.tokenizer

    N, M = len(request.messages), len(request.responses)
    try:
        if N < 1 or M < 1:
            raise ValueError("messages and responses must both be non-empty")

        def encode_messages(msgs: list[dict]) -> list[int]:
            prompt, _ = chat._convert_to_internal_request(ChatCompletionRequest(
                model=request.model, messages=msgs, chat_template_kwargs=request.chat_template_kwargs,
            ))
            return prompt.input_ids or tok.encode(prompt.text)

        prompt_ids = [encode_messages(m) for m in request.messages]
        max_req_input_len = get_global_state().scheduler_info["max_req_input_len"]
        max_p_len = max(len(p) for p in prompt_ids)
        start_lens = [len(p) - 1 for p in prompt_ids]
        mean_lp = np.zeros((N, M), dtype=np.float64)

        for j, resp_text in enumerate(request.responses):
            r_ids = tok.encode(resp_text, add_special_tokens=False) if resp_text else []
            r_ids = r_ids[:max(0, max_req_input_len - max_p_len - 2)] + [tok.eos_token_id]
            reqs = GenerateReqInput(
                input_ids=[p + r_ids for p in prompt_ids],
                sampling_params=[{"max_new_tokens": 0}] * N,
                return_logprob=[True] * N,
                logprob_start_len=start_lens,
            )
            outputs = await tokenizer_manager.generate_request(reqs, raw_request).__anext__()
            lp = np.array(
                [[float(e[0]) if e[0] is not None else 0.0 for e in outputs[i]["meta_info"]["input_token_logprobs"][1:]] for i in range(N)],
                dtype=np.float64,
            )
            mean_lp[:, j] = lp.mean(axis=1)
    except ValueError as error:
        return chat.create_error_response(str(error))

    return {"model": request.model, "mean_logprobs": mean_lp.tolist()}

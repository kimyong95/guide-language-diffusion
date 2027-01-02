"""Generate each response on the matching SGLang server with the fewest queued requests on Tailscale.

    python sglang_client.py --model qwen4-35b-a3b --prompt "What is 2 + 2?"
"""

import argparse
import asyncio

from tailscale_client import TailscaleClient

# Qwen's recommended sampling parameters for general tasks, from each model's card on Hugging Face, except that both
# penalties are disabled for all models because the coding tasks need repetition
SAMPLING_PARAMS = {
    "qwen4-35b-a3b": {
        "thinking": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0, "repetition_penalty": 1.0},
        "instruct": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0, "repetition_penalty": 1.0},
    },
    "qwen-next-instruct": {
        "instruct": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0, "repetition_penalty": 1.0},
    },
    "qwen3.8-27b": {
        "thinking": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0, "repetition_penalty": 1.0},
        "instruct": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0, "repetition_penalty": 1.0},
    },
    "qwen3.5-4b": {
        "thinking": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0, "repetition_penalty": 1.0},
        "instruct": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0, "repetition_penalty": 1.0},
    },
    "qwen3.5-9b": {
        "thinking": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0, "repetition_penalty": 1.0},
        "instruct": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0, "repetition_penalty": 1.0},
    },
}

class SGLangClient(TailscaleClient):
    """Generates responses on the SGLang servers, one request per prompt or per group of prompts.

    generate samples under the model's SAMPLING_PARAMS of the mode enable_thinking picks; group_generate decodes
    greedily (temperature=0.0) by default or samples under SAMPLING_PARAMS when greedy=False.
    """

    tag = "tag:sglang-server"

    def __init__(
        self, name="qwen4-35b-a3b", *, max_new_tokens=8192,
        enable_thinking=False, reasoning_effort="low", timeout=3600,
    ):
        super().__init__(timeout)
        self.model_name = name
        self.max_new_tokens = max_new_tokens
        self.enable_thinking = enable_thinking
        self.reasoning_effort = reasoning_effort
        self.sampling_params = SAMPLING_PARAMS[name]["thinking" if enable_thinking else "instruct"]

    async def get_workload(self, url: str) -> int | None:
        """Returns the queued request count, or None if the server serves another model."""
        model_info = (await self.get(f"{url}/model_info")).json()
        if model_info["served_model_name"] != self.model_name:
            return None
        ranks = (await self.get(f"{url}/v1/loads?include=core")).json()["loads"]
        return sum(rank["num_waiting_reqs"] for rank in ranks) if ranks else None

    async def complete(self, path: str, data: dict, workload: int = 1) -> str:
        """Returns the response to one request for a chat completion or group completion."""
        chat_template_kwargs = {"enable_thinking": self.enable_thinking}
        # Qwen4 rejects a reasoning_effort when thinking is disabled.
        if self.enable_thinking:
            chat_template_kwargs["reasoning_effort"] = self.reasoning_effort
        completion = await self.post(path, {
            "model": self.model_name,
            "max_completion_tokens": self.max_new_tokens,
            "chat_template_kwargs": chat_template_kwargs,
            **data,
        }, workload)
        return completion["choices"][0]["message"]["content"] or ""

    async def generate(self, prompt: str, *, system_prompt: str | None = None) -> str:
        """Samples one response to a prompt.

        Args:
            prompt: The user message.
            system_prompt: Optional system message prepended before the user message.

        Returns:
            The response, including thinking when enabled.

        Raises:
            RuntimeError: No server is ready, or the request failed.
        """
        messages = [{"role": "user", "content": prompt}]
        if system_prompt is not None:
            messages.insert(0, {"role": "system", "content": system_prompt})
        data = {"messages": messages, "separate_reasoning": False, **self.sampling_params}
        return await self.complete("v1/chat/completions", data)

    async def group_generate(
        self, prompts: list[str], weights: list[float], *, system_prompts: list[str | None] | None = None,
        greedy: bool = True,
    ) -> str:
        """Generates one response to a group of prompts from the product of the group's distributions Π_k p_k^w_k,
        decoding greedily (temperature=0.0) when greedy is True or sampling under SAMPLING_PARAMS otherwise.

        Args:
            prompts: The group's user messages.
            weights: The group's weights w_k, one per prompt.
            system_prompts: Optional system message per prompt, prepended before its user message when not None.
            greedy: Whether to decode greedily (temperature=0.0); False uses the client's SAMPLING_PARAMS.

        Returns:
            The response, including thinking when enabled.

        Raises:
            RuntimeError: No server is ready, or the request failed.
        """
        if system_prompts is None:
            messages = [[{"role": "user", "content": prompt}] for prompt in prompts]
        else:
            messages = [
                [{"role": "user", "content": prompt}]
                if system_prompt is None
                else [{"role": "system", "content": system_prompt}, {"role": "user", "content": prompt}]
                for prompt, system_prompt in zip(prompts, system_prompts, strict=True)
            ]
        sampling_params = {"temperature": 0.0} if greedy else self.sampling_params
        data = {"messages": messages, "weights": weights, **sampling_params}
        return await self.complete("v1/chat/group_completions", data, workload=len(prompts))

    async def log_probs(self, prompt: str, system_prompts: list[str | None], responses: list[str]) -> list[list[float]]:
        """Scores responses under each system prompt at /v1/chat/log_probs (base-free).

        Args:
            prompt: The user message.
            system_prompts: The N candidate system messages (None omits the system message).
            responses: The M responses to score.

        Returns:
            mean_logprobs of shape (N, M).
        """
        chat_template_kwargs = {"enable_thinking": self.enable_thinking}
        if self.enable_thinking:
            chat_template_kwargs["reasoning_effort"] = self.reasoning_effort
        messages = [
            [{"role": "user", "content": prompt}]
            if system_prompt is None
            else [{"role": "system", "content": system_prompt}, {"role": "user", "content": prompt}]
            for system_prompt in system_prompts
        ]
        return (await self.post("v1/chat/log_probs", {
            "model": self.model_name,
            "messages": messages,
            "responses": responses,
            "chat_template_kwargs": chat_template_kwargs,
        }, workload=len(system_prompts)))["mean_logprobs"]


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="qwen4-35b-a3b", help="Model alias for discovery")
    parser.add_argument("--prompt", nargs="+", default=["What is 2 + 2?"])
    parser.add_argument("--max-new-tokens", type=int, default=8192)
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--reasoning-effort", default="low")
    args = parser.parse_args()
    client = SGLangClient(
        args.model, max_new_tokens=args.max_new_tokens,
        enable_thinking=args.enable_thinking, reasoning_effort=args.reasoning_effort,
    )
    for response in await asyncio.gather(*map(client.generate, args.prompt)):
        print(response)


if __name__ == "__main__":
    asyncio.run(main())

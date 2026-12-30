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

RAW_SAMPLING_PARAMS = {
    "temperature": 1.0,
    "top_p": 1.0,
    "top_k": -1,
    "min_p": 0.0,
    "presence_penalty": 0.0,
    "repetition_penalty": 1.0,
}


class SGLangClient(TailscaleClient):
    """Generates responses on the SGLang servers, one request per prompt or per group of prompts.

    generate and group_generate sample under sampling_params: when sampling is "default", the model's
    SAMPLING_PARAMS of the mode enable_thinking picks; when sampling is "raw", RAW_SAMPLING_PARAMS.
    """

    tag = "tag:sglang-server"

    def __init__(
        self, name="qwen4-35b-a3b", *, max_new_tokens=8192,
        enable_thinking=False, reasoning_effort="low", sampling="default",
        timeout=3600, sampling_params=None,
    ):
        super().__init__(timeout)
        self.model_name = name
        self.max_new_tokens = max_new_tokens
        self.enable_thinking = enable_thinking
        self.reasoning_effort = reasoning_effort
        if sampling_params is not None:
            self.sampling_params = sampling_params
        elif sampling == "default":
            self.sampling_params = SAMPLING_PARAMS[name]["thinking" if enable_thinking else "instruct"]
        elif sampling == "raw":
            self.sampling_params = RAW_SAMPLING_PARAMS
        else:
            raise ValueError(f"Unknown sampling={sampling!r}; expected 'default' or 'raw'")

    async def get_workload(self, url: str) -> int | None:
        """Returns the queued request count, or None if the server serves another model."""
        model_info = (await self.get(f"{url}/model_info")).json()
        if model_info["served_model_name"] != self.model_name:
            return None
        ranks = (await self.get(f"{url}/v1/loads?include=core")).json()["loads"]
        return sum(rank["num_waiting_reqs"] for rank in ranks) if ranks else None

    async def complete(self, path: str, data: dict, sampling_params: dict | None, workload: int = 1) -> str:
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
            **self.sampling_params,
            **(sampling_params or {}),
        }, workload)
        return completion["choices"][0]["message"]["content"] or ""

    async def generate(self, prompt: str, sampling_params: dict | None = None) -> str:
        """Samples one response to a prompt.

        Args:
            prompt: The user message.
            sampling_params: SGLang sampling parameters overriding the client's, e.g. {"temperature": 0.0}.

        Returns:
            The response, including thinking when enabled.

        Raises:
            RuntimeError: No server is ready, or the request failed.
        """
        data = {"messages": [{"role": "user", "content": prompt}], "separate_reasoning": False}
        return await self.complete("v1/chat/completions", data, sampling_params)

    async def group_generate(self, prompts: list[str], weights: list[float], sampling_params: dict | None = None) -> str:
        """Generates one response to a group of prompts, each token sampled under sampling_params from the product of
        the group's distributions Π_k p_k^w_k.

        Args:
            prompts: The group's user messages.
            weights: The group's weights w_k, one per prompt.
            sampling_params: SGLang sampling parameters overriding the client's, e.g. {"temperature": 0.0}.

        Returns:
            The response, including thinking when enabled.

        Raises:
            RuntimeError: No server is ready, or the request failed.
        """
        data = {"messages": [[{"role": "user", "content": prompt}] for prompt in prompts], "weights": weights}
        return await self.complete("v1/chat/group_completions", data, sampling_params, workload=len(prompts))


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="qwen4-35b-a3b", help="Model alias for discovery")
    parser.add_argument("--prompt", nargs="+", default=["What is 2 + 2?"])
    parser.add_argument("--max-new-tokens", type=int, default=8192)
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--reasoning-effort", default="low")
    parser.add_argument("--sampling", choices=("default", "raw"), default="default")
    args = parser.parse_args()
    client = SGLangClient(
        args.model, max_new_tokens=args.max_new_tokens,
        enable_thinking=args.enable_thinking, reasoning_effort=args.reasoning_effort,
        sampling=args.sampling,
    )
    for response in await asyncio.gather(*map(client.generate, args.prompt)):
        print(response)


if __name__ == "__main__":
    asyncio.run(main())

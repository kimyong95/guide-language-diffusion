"""Send each batch to the least-loaded matching SGLang worker on Tailscale.

    python sglang_client.py --model qwen4-35b-a3b --prompt "What is 2 + 2?"
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import logging
import os
import random
import subprocess

import requests

from utils import retry

# Qwen's recommended sampling parameters for general tasks, from each model's card on Hugging Face.
SAMPLING_PARAMS = {
    "qwen4-35b-a3b": {
        "thinking": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0, "repetition_penalty": 1.0},
        "instruct": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5, "repetition_penalty": 1.0},
    },
    "qwen-coder-next": {
        "instruct": {"temperature": 1.0, "top_p": 0.95, "top_k": 40},
    },
    "qwen-next-instruct": {
        "instruct": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0},
    },
    "qwen-next-thinking": {
        "thinking": {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0},
    },
    "qwen3.8-27b": {
        "thinking": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0, "repetition_penalty": 1.0},
        "instruct": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5, "repetition_penalty": 1.0},
    },
    "qwen3.5-4b": {
        "thinking": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5, "repetition_penalty": 1.0},
        "instruct": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5, "repetition_penalty": 1.0},
    },
    "qwen3.5-9b": {
        "thinking": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5, "repetition_penalty": 1.0},
        "instruct": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5, "repetition_penalty": 1.0},
    },
}


class SGLangClient:
    """Sends each batch to one worker, as one concurrent request per prompt, or per group of prompts.

    generate and group_generate sample under sampling_params, by default the model's SAMPLING_PARAMS
    of the mode enable_thinking picks.
    """

    def __init__(
        self, name="qwen4-35b-a3b", *, max_new_tokens=8192,
        enable_thinking=False, reasoning_effort="low", timeout=3600, sampling_params=None,
    ):
        self.model_name = name
        self.max_new_tokens = max_new_tokens
        self.enable_thinking = enable_thinking
        self.reasoning_effort = reasoning_effort
        self.timeout = timeout
        self.sampling_params = sampling_params or SAMPLING_PARAMS[name]["thinking" if enable_thinking else "instruct"]
        self.session = requests.Session()
        self.session.trust_env = False
        self.session.proxies = {"http": os.environ.get("TAILSCALE_HTTP_PROXY")}
        self.session.mount("http://", requests.adapters.HTTPAdapter(pool_maxsize=1024))

    @staticmethod
    def tailscale_urls() -> list[str]:
        """Lists online SGLang peers visible to this trainer."""
        socket = os.environ.get("TAILSCALE_SOCKET", "/var/run/tailscale/tailscaled.sock")
        status = json.loads(subprocess.check_output(["tailscale", f"--socket={socket}", "status", "--json"], timeout=10))
        return [
            f"http://{ip}:8080"
            for peer in (status.get("Peer") or {}).values()
            if peer.get("Online") and "tag:server" in (peer.get("Tags") or [])
            for ip in (peer.get("TailscaleIPs") or []) if ":" not in ip
        ]

    def get(self, url: str) -> dict:
        """Returns the JSON response of a GET request."""
        response = self.session.get(url, timeout=5, allow_redirects=False)
        response.raise_for_status()
        return response.json()

    def get_workload(self, url: str) -> int | None:
        """Returns the running plus queued request count, or None if the worker is not ready or serves another model."""
        try:
            # A worker finishing its last requests before it stops answers 503 here.
            self.session.get(f"{url}/ready", timeout=5, allow_redirects=False).raise_for_status()
            if self.get(f"{url}/model_info")["served_model_name"] != self.model_name:
                return None
            ranks = self.get(f"{url}/v1/loads?include=core")["loads"]
            return sum(rank["num_running_reqs"] + rank["num_waiting_reqs"] for rank in ranks) if ranks else None
        except (requests.RequestException, ValueError, KeyError, TypeError) as error:
            logging.warning("Skipping %s: %s", url, error)
            return None

    def select_worker(self) -> str:
        """Returns the least-loaded worker's URL, breaking ties without advancing the trainer's seeded random."""
        urls = self.tailscale_urls()
        random.SystemRandom().shuffle(urls)
        with ThreadPoolExecutor() as pool:
            loads = {url: load for url, load in zip(urls, pool.map(self.get_workload, urls)) if load is not None}
        if not loads:
            raise RuntimeError(f"No ready SGLang worker at tag:server on TCP 8080 for {self.model_name}")
        return min(loads, key=loads.get)

    def complete(self, url: str, sampling_params: dict) -> str:
        """Returns the response to one request for a chat completion or group completion."""
        chat_template_kwargs = {"enable_thinking": self.enable_thinking}
        # Qwen4 rejects a reasoning_effort when thinking is disabled.
        if self.enable_thinking:
            chat_template_kwargs["reasoning_effort"] = self.reasoning_effort
        response = self.session.post(
            url, allow_redirects=False, timeout=(15, self.timeout),
            json={
                "model": self.model_name,
                "max_completion_tokens": self.max_new_tokens,
                "chat_template_kwargs": chat_template_kwargs,
                **sampling_params,
            },
        )
        if not response.ok:
            raise RuntimeError(f"SGLang returned HTTP {response.status_code}: {response.text[:1000]}")
        return response.json()["choices"][0]["message"]["content"] or ""

    @retry((requests.RequestException, RuntimeError))
    def complete_all(self, path: str, all_sampling_params: list[dict]) -> list[str]:
        """Sends every request at once to one worker, selected anew on a retry, and returns the responses in input order."""
        url = f"{self.select_worker()}/{path}"
        with ThreadPoolExecutor(max_workers=len(all_sampling_params)) as pool:
            return list(pool.map(self.complete, [url] * len(all_sampling_params), all_sampling_params))

    def generate(self, prompts: list[str], sampling_params: dict | None = None) -> list[str]:
        """Samples one response per prompt.

        Args:
            prompts: The user messages.
            sampling_params: SGLang sampling parameters overriding the client's, e.g. {"temperature": 0.0}.

        Returns:
            The responses in input order, including thinking when enabled.

        Raises:
            RuntimeError: No worker is ready, or a request failed.
        """
        params = {**self.sampling_params, **(sampling_params or {})}
        return self.complete_all("v1/chat/completions", [
            {"messages": [{"role": "user", "content": prompt}], "separate_reasoning": False, **params}
            for prompt in prompts
        ])

    def group_generate(self, all_prompts: list[list[str]], all_weights: list[list[float]], sampling_params: dict | None = None) -> list[str]:
        """Generates one response per group of prompts, each token sampled under sampling_params from the product of
        the group's distributions Π_k p_k^w_k.

        Args:
            all_prompts: Each group's user messages.
            all_weights: Each group's weights w_k, one per prompt.
            sampling_params: SGLang sampling parameters overriding the client's, e.g. {"temperature": 0.0}.

        Returns:
            The responses in input order, including thinking when enabled.

        Raises:
            RuntimeError: No worker is ready, or a request failed.
        """
        params = {**self.sampling_params, **(sampling_params or {})}
        return self.complete_all("v1/chat/group_completions", [
            {"messages": [[{"role": "user", "content": prompt}] for prompt in prompts], "weights": weights,
             **params}
            for prompts, weights in zip(all_prompts, all_weights, strict=True)
        ])


def main():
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
    for response in client.generate(args.prompt):
        print(response)


if __name__ == "__main__":
    main()

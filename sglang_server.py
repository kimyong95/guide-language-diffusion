"""Serve one model for multiple runs. Extra flags are passed to SGLang.

    python sglang_server.py --model qwen-next-instruct --port 30000 --tp 2

Besides SGLang's endpoints, /v1/chat/group_completions generates one response per group of prompts, sampled from
the product of their distributions, and /stop stops the server once its requests finish.
"""

import argparse
import os
import signal

os.environ.setdefault("SGLANG_LOGPROB_CHUNK_SIZE", "256")

import torch
from sglang.srt.utils import get_device_sm, kill_process_tree

from sglang_extend import group_completions, log_probs, run_group_scheduler_process

QUANT_MODELS = {
    "qwen4-35b-a3b": {
        "int4": "intel-ai/Qwen4-35B-A3B-W4A16-BF16PLE-AutoRound",
        "fp8": "Qwen/Qwen4-35B-A3B-FP8",
        "nvfp4": "nvidia/Qwen4-35B-A3B-NVFP4",
    },
    "qwen-coder-next": {
        "int4": "inference-optimization/Qwen3-Coder-Next.w4a16",
        "fp8": "Qwen/Qwen3-Coder-Next-FP8",
        "nvfp4": "RedHatAI/Qwen3-Coder-Next-NVFP4",
    },
    "qwen-next-instruct": {
        "int4": "RedHatAI/Qwen3-Next-80B-A3B-Instruct-quantized.w4a16",
        "fp8": "Qwen/Qwen3-Next-80B-A3B-Instruct-FP8",
        "nvfp4": "nvidia/Qwen3-Next-80B-A3B-Instruct-NVFP4",
    },
    "qwen-next-thinking": {
        "int4": "RedHatAI/Qwen3-Next-80B-A3B-Thinking-quantized.w4a16",
        "fp8": "Qwen/Qwen3-Next-80B-A3B-Thinking-FP8",
        "nvfp4": "nvidia/Qwen3-Next-80B-A3B-Thinking-NVFP4",
    },
    "qwen3.8-27b": {
        "int4": "RedHatAI/Qwen3.8-27B-INT4",
        "fp8": "Qwen/Qwen3.8-27B-FP8",
        "nvfp4": "nvidia/Qwen3.8-27B-NVFP4",
    },
    "qwen3.5-4b": {
        "int4": "Qwen/Qwen3.5-4B",
        "fp8": "Qwen/Qwen3.5-4B",
        "nvfp4": "Qwen/Qwen3.5-4B",
    },
    "qwen3.5-9b": {
        "int4": "Qwen/Qwen3.5-9B",
        "fp8": "Qwen/Qwen3.5-9B",
        "nvfp4": "Qwen/Qwen3.5-9B",
    },
}


def model_path(model_name: str, quant: str = "auto") -> str:
    """Resolves a project model alias or accepts a checkpoint path directly."""
    if model_name not in QUANT_MODELS:
        return model_name
    if quant == "auto":
        sm = get_device_sm()
        quant = "nvfp4" if sm >= 100 else "fp8" if sm >= 89 else "int4"
    return QUANT_MODELS[model_name][quant]


async def stop():
    """Makes /ready answer 503, then stops the server once its requests finish."""
    os.kill(os.getpid(), signal.SIGTERM)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--model", "--model-path", default="qwen4-35b-a3b", help="Checkpoint or alias: " + ", ".join(QUANT_MODELS))
    parser.add_argument("--quant", choices=("auto", "int4", "fp8", "nvfp4"), default="auto")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=30000)
    parser.add_argument("--tp", "--tp-size", type=int, default=torch.cuda.device_count(), help="Tensor parallel size (default: all visible GPUs)")
    parser.add_argument("--random-seed", type=int, default=0)
    args, extra = parser.parse_known_args()

    from sglang.srt.entrypoints.http_server import app, launch_server
    from sglang.srt.server_args import prepare_server_args
    server_args = prepare_server_args([
        "--model-path", model_path(args.model, args.quant),
        "--served-model-name", args.model,
        "--host", args.host, "--port", str(args.port),
        "--tp-size", str(args.tp),
        "--random-seed", str(args.random_seed),
        "--disable-radix-cache",
        *(["--disable-custom-all-reduce"] if os.environ.get("NCCL_P2P_DISABLE") == "1" else []),
        "--enable-custom-logit-processor",
        "--trust-remote-code",  # Qwen4's tokenizer is code in its repo.
        "--json-model-override-args", '{"language_model_only": true}',  # SGLang rejects --language-model-only for Qwen4.
        *extra,
    ])

    app.post("/v1/chat/group_completions")(group_completions)
    app.post("/v1/chat/log_probs")(log_probs)
    app.post("/stop")(stop)
    try:
        launch_server(server_args, run_scheduler_process_func=run_group_scheduler_process)
    finally:
        kill_process_tree(os.getpid(), include_parent=False)


if __name__ == "__main__":
    main()

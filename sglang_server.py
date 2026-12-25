"""Serve one model for multiple runs. Extra flags are passed to SGLang.

    python sglang_server.py --model qwen-next-instruct --port 30000 --tp 2

Besides SGLang's endpoints, /v1/chat/group_completions generates one response per group of prompts, sampled from
the product of their distributions, and /stop stops the server once its requests finish.
"""

import argparse
import json
import math
import os
from pathlib import Path
import signal

from sglang.srt.utils import kill_process_tree

from sglang_extend import group_completions, run_group_scheduler_process

QUANT_MODELS = {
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
        from sglang.srt.utils.common import get_device_sm
        sm = get_device_sm()
        quant = "nvfp4" if sm >= 100 else "fp8" if sm >= 89 else "int4"
    return QUANT_MODELS[model_name][quant]


def weights_mb(path: str) -> float:
    """Returns the size of a checkpoint without its mtp layers, which SGLang does not load. Downloads it if needed."""
    from sglang.srt.utils.hf_transformers.common import download_from_hf
    size = 0
    for file in Path(download_from_hf(path, allow_patterns=["*.safetensors"])).glob("*.safetensors"):
        with open(file, "rb") as f:
            header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
        offsets = [tensor["data_offsets"] for name, tensor in header.items() if name != "__metadata__" and not name.startswith("mtp.")]
        size += sum(end - start for start, end in offsets)
    return size / 2**20


def estimate_max_running_requests(path: str, tp: int, mem_fraction_static: float | None = None) -> int:
    """Estimates SGLang's max_running_requests, to use as --cuda-graph-max-bs-decode.

    Each running request holds one linear attention state, so the limit N is how many states fit in their share of the
    kv-cache. Per GPU, in MB:

        N = a (f M - W) / s - 1

    Unless f is given, SGLang picks it from N, which gives N = (a (M - K - W) - s) / (s + 2 a):

        f = (M - K - 2 N) / M
        K = 512 + 1.5 C + 128 G + 8 P

    where

        M  GPU memory.
        W  Weights.
        s  Linear attention state of one request.
        a  Share of the kv-cache for the states: r / (1 + r), with SGLang's --mamba-full-memory-ratio r = 0.9.
        f  SGLang's --mem-fraction-static, which sets aside 2 MB per decode graph batch size.
        K  Memory set aside besides the decode graphs.
        C  SGLang's --chunked-prefill-size.
        G  Tensor parallel size.
        P  Number of prefill graphs.

    The estimate is slightly high, since W leaves out what SGLang allocates besides the checkpoint. That is safe: SGLang
    skips the graphs above the real limit.

    Args:
        path: Checkpoint on the hub or on disk.
        tp: Tensor parallel size.
        mem_fraction_static: SGLang's --mem-fraction-static, or None if SGLang picks it.

    Returns:
        The estimate, or 256 for a model without linear attention.
    """
    from sglang.srt.arg_groups.cuda_graph_hook import generate_prefill_cuda_graph_batch_sizes
    from sglang.srt.utils.common import get_device_memory_capacity
    from transformers import AutoConfig
    config = AutoConfig.from_pretrained(path).get_text_config()
    num_layers = (getattr(config, "layer_types", None) or []).count("linear_attention")
    if not num_layers:
        return 256

    M = get_device_memory_capacity()
    W = weights_mb(path) / tp

    key_dim = config.linear_num_key_heads * config.linear_key_head_dim
    value_dim = config.linear_num_value_heads * config.linear_value_head_dim
    ssm_bytes = 4 * value_dim * config.linear_key_head_dim
    conv_bytes = 2 * (config.linear_conv_kernel_dim - 1) * (2 * key_dim + value_dim)
    s = num_layers * (ssm_bytes + conv_bytes) / 2**20 / tp

    a = 0.9 / 1.9
    if mem_fraction_static is not None:
        N = a * (mem_fraction_static * M - W) / s - 1
    else:
        # SGLang's default chunk size for each GPU memory size.
        C = 2048 if M < 20 * 1024 else 4096 if M < 60 * 1024 else 8192 if M < 160 * 1024 else 16384
        P = len(generate_prefill_cuda_graph_batch_sizes(C))
        K = 512 + 1.5 * C + 128 * tp + 8 * P
        N = (a * (M - K - W) - s) / (s + 2 * a)
    return max(1, math.ceil(N))


async def stop():
    """Makes /ready answer 503, then stops the server once its requests finish."""
    os.kill(os.getpid(), signal.SIGTERM)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--model", "--model-path", default="qwen-next-instruct", help="Checkpoint or alias: " + ", ".join(QUANT_MODELS))
    parser.add_argument("--quant", choices=("auto", "int4", "fp8", "nvfp4"), default="auto")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=30000)
    parser.add_argument("--tp", "--tp-size", type=int, help="Tensor parallel size (default: all visible GPUs)")
    parser.add_argument("--mem-fraction-static", type=float, help="Share of GPU memory for the weights and kv-cache (default: SGLang's choice)")
    parser.add_argument("--random-seed", type=int, default=0)
    args, extra = parser.parse_known_args()
    if args.mem_fraction_static is not None:
        extra += ["--mem-fraction-static", str(args.mem_fraction_static)]
    if args.tp is None:
        import torch
        args.tp = torch.cuda.device_count()

    from sglang.srt.entrypoints.http_server import app, launch_server
    from sglang.srt.server_args import prepare_server_args
    path = model_path(args.model, args.quant)
    server_args = prepare_server_args([
        "--model-path", path,
        "--served-model-name", args.model,
        "--host", args.host, "--port", str(args.port),
        "--tp-size", str(args.tp),
        "--random-seed", str(args.random_seed),
        "--disable-radix-cache",
        "--disable-custom-all-reduce",
        "--enable-custom-logit-processor",
        "--cuda-graph-max-bs-decode", str(estimate_max_running_requests(path, args.tp, args.mem_fraction_static)),
        *extra,
    ])

    app.post("/v1/chat/group_completions")(group_completions)
    app.post("/stop")(stop)
    try:
        launch_server(server_args, run_scheduler_process_func=run_group_scheduler_process)
    finally:
        kill_process_tree(os.getpid(), include_parent=False)


if __name__ == "__main__":
    main()

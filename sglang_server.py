"""Serve one model for multiple runs. Extra flags are passed to SGLang.

    python sglang_server.py --model qwen-next-instruct --port 30000 --tp 2

Besides SGLang's endpoints, /v1/chat/group_completions generates one response per group of prompts, sampled from
the product of their distributions, and /stop stops the server once its requests finish.
"""

import argparse
import copy
import os
import signal

from sglang.srt.arg_groups.overrides import declare_resolution, resolving_view
from sglang.srt.arg_groups.resolution_hooks import register_resolution_hook
from sglang.srt.model_executor.cuda_graph_config import with_phase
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


@register_resolution_hook("handle_gpu_memory_settings")
def bound_max_bs_decode(server_args, previous):
    """Raises SGLang's default --cuda-graph-max-bs-decode to at least 160."""
    config = resolving_view(server_args).cuda_graph_config
    if config.decode.max_bs is None:
        default = copy.deepcopy(server_args)
        previous(default)
        max_bs = max(resolving_view(default).cuda_graph_config.decode.max_bs, 160)
        declare_resolution(server_args, "bound_max_bs_decode", cuda_graph_config=with_phase(config, "decode", max_bs=max_bs))
    previous(server_args)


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
    parser.add_argument("--random-seed", type=int, default=0)
    args, extra = parser.parse_known_args()
    if args.tp is None:
        import torch
        args.tp = torch.cuda.device_count()

    from sglang.srt.entrypoints.http_server import app, launch_server
    from sglang.srt.server_args import prepare_server_args
    server_args = prepare_server_args([
        "--model-path", model_path(args.model, args.quant),
        "--served-model-name", args.model,
        "--host", args.host, "--port", str(args.port),
        "--tp-size", str(args.tp),
        "--random-seed", str(args.random_seed),
        "--disable-radix-cache",
        "--disable-custom-all-reduce",
        "--enable-custom-logit-processor",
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

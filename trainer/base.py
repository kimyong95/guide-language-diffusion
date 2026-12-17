import ctypes
import math
import os
import random
import shlex
import subprocess
import sys
import tempfile
import numpy as np
import torch
import wandb
import tasks



class BaseTrainer:

    def __init__(self, config):
        self.config = config
        self.setup_mps()
        self.setup_wandb()
        self.setup_task()
        self.setup_pipeline()
        self.set_seed() # after setup_pipeline to prevent random port crash across same-seed runs
        self.log_code()
        self.response_table = wandb.Table(
            columns=["idx", "prompt", "response", "reward", "objective-evaluations"],
            log_mode="INCREMENTAL",
        )
        self.log_best_so_far_rewards = -math.inf

    def set_seed(self):
        """Seeds Python's random, NumPy and torch with config.seed."""
        random.seed(self.config.seed)
        np.random.seed(self.config.seed)
        torch.manual_seed(self.config.seed)

    def setup_mps(self):
        """Starts a private MPS daemon on the visible GPUs and makes this process and its children its clients, so
        they share each GPU, as exclusive-process compute mode requires.

        The daemon is started with the caller's CUDA_VISIBLE_DEVICES and serves only those GPUs, which its clients
        number from 0, so CUDA_VISIBLE_DEVICES is then renumbered 0, ..., n - 1 for its n GPUs, or left unset. CUDA
        must not be initialized yet, as it reads CUDA_VISIBLE_DEVICES once per process. The daemon quits within seconds of
        this process's exit, however it exits.
        """

        assert ctypes.CDLL("libcuda.so.1").cuDeviceGetCount(ctypes.byref(ctypes.c_int())) == 3, "CUDA is already initialized; import SGLang only after setup_mps"  # 3 is CUDA_ERROR_NOT_INITIALIZED, returned until cuInit.
        pipe_directory = tempfile.mkdtemp(prefix="mps-pipe-", dir="/tmp")  # A socket path must fit in 108 characters.
        log_directory = tempfile.mkdtemp(prefix="mps-log-", dir="/tmp")
        os.environ.update(CUDA_MPS_PIPE_DIRECTORY=pipe_directory, CUDA_MPS_LOG_DIRECTORY=log_directory)
        subprocess.run(["nvidia-cuda-mps-control", "-d"], check=True)
        # A watchdog, as atexit misses SIGTERM, SIGKILL and SGLang's SIGQUIT of its parent. setsid -f orphans it, so
        # SGLang's kill_process_tree of this process's children misses it.
        stop_mps = f"while kill -0 {os.getpid()} 2>/dev/null; do sleep 3; done; echo 'quit -t 10' | nvidia-cuda-mps-control; rm -rf {shlex.quote(pipe_directory)} {shlex.quote(log_directory)}"
        subprocess.run(["setsid", "-f", "bash", "-c", stop_mps], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in range(torch.cuda.device_count()))

    def setup_wandb(self):
        wandb.init(project="guide-language-diffusion", name=self.config.run_name, config=self.config.to_dict())

    def setup_task(self):
        self.task = tasks.get_reward_fn(self.config.task.name, concurrency=self.config.task.concurrency)

    def setup_pipeline(self, **kwargs):
        """Builds config.model's SGLang pipeline; kwargs go to sglang.Engine."""
        from pipeline import Pipeline  # Importing SGLang initializes CUDA, so only after setup_mps.
        cfg = self.config.model
        self.pipeline = Pipeline(
            cfg.name,
            cfg.max_new_tokens,
            enable_thinking=cfg.enable_thinking,
            reasoning_effort=cfg.reasoning_effort,
            seed=self.config.seed,
            quant=cfg.quant,
            **kwargs,
        )
        self.task.pipeline = self.pipeline

    def log_code(self):
        cwd = os.path.abspath(os.getcwd())
        imported_py_files = set()
        for module in sys.modules.values():
            path = getattr(module, "__file__", None)
            if path and path.endswith(".py"):
                abs_path = os.path.abspath(path)
                if abs_path.startswith(cwd):
                    imported_py_files.add(abs_path)

        wandb.run.log_code(".", include_fn=lambda path: path in imported_py_files)

    def log_rewards(self, objective_evaluations, rewards, extra={}):
        rewards_finite = rewards[rewards.isfinite()]
        reward_best = rewards_finite.max().item() if len(rewards_finite) else -math.inf
        self.log_best_so_far_rewards = max(self.log_best_so_far_rewards, reward_best)
        log_dict = {
            "objective-evaluations": objective_evaluations,
            "rewards-mean": rewards_finite.mean().item(),
            "rewards-median": rewards_finite.median().item() if len(rewards_finite) else math.nan,
            "reward-finite-ratio": len(rewards_finite) / len(rewards),
            "rewards-best": reward_best,
            "rewards-best-so-far": self.log_best_so_far_rewards,
            **extra,
        }
        wandb.log(log_dict)

    def log_responses(self, objective_evaluations, rewards, responses, prompts, extra={}):
        """Logs each response with its reward and the prompt that generated it to the incremental "responses" table.

        Args:
            objective_evaluations: int
            rewards: (N) float64
            responses: list (N) of str
            prompts: list (N) of str, the prompt that generated each response; None where no single prompt did
            extra: dict, further entries of the same wandb.log
        """
        for idx, (response, reward, prompt) in enumerate(zip(responses, rewards, prompts)):
            self.response_table.add_data(idx, prompt, response, reward.item(), objective_evaluations)
        log_dict = {
            "objective-evaluations": objective_evaluations,
            "responses": self.response_table,
            **extra,
        }
        wandb.log(log_dict)

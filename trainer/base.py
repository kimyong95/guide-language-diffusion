import math
import os
import random
import sys
import tempfile
import numpy as np
import torch
import wandb
import tasks
from sglang_client import SGLangClient
from tasks_client import TasksClient



class BaseTrainer:

    def __init__(self, config):
        self.config = config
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

    def setup_wandb(self):
        wandb.init(
            project="guide-language-diffusion",
            name=self.config.run_name,
            config=self.config.to_dict(),
            settings=wandb.Settings(x_file_stream_transmit_interval=60),
        )

    def setup_task(self):
        """Sets up the task, for its prompts only, and the client of the tasks servers, for its rewards."""
        self.task = tasks.get_reward_fn(self.config.task.name, concurrency=1)
        self.tasks_client = TasksClient(self.config.task.name)

    def setup_pipeline(self):
        """Sets up the shared SGLang client."""
        self.client = SGLangClient(**self.config.model.to_dict())

    async def generate_and_evaluate(self, prompt: str, system_prompt: str | None = None) -> tuple[str, float]:
        """Returns one response to the prompt and its reward."""
        response = await self.client.generate(prompt, system_prompt=system_prompt)
        reward = await self.tasks_client.evaluate(response)
        return response, reward

    def log_code(self):
        cwd = os.path.abspath(os.getcwd())
        pixi_dir = os.path.join(cwd, ".pixi") + os.sep
        imported_py_files = {
            abs_path
            for module in sys.modules.values()
            if (path := getattr(module, "__file__", None)) and path.endswith(".py")
            and (abs_path := os.path.abspath(path)).startswith(cwd + os.sep)
            and not abs_path.startswith(pixi_dir)
            and os.path.isfile(abs_path)
        }
        with tempfile.TemporaryDirectory() as tmp_dir:
            for abs_path in sorted(imported_py_files):
                dst = os.path.join(tmp_dir, os.path.relpath(abs_path, cwd))
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                os.symlink(abs_path, dst)
            wandb.run.log_code(tmp_dir)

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

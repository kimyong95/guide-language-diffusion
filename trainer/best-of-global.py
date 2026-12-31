"""Searches config.task.name's programs toward a higher reward by conditioning on the global top-E distinct
valid responses accumulated across all previous steps, with config.model.name inside SGLang, no training.

The dataset accumulates every response of finite reward seen across all previous steps, empty at first.
Every one of config.L steps samples config.M responses under the client's SAMPLING_PARAMS, all M at once,
and evaluates each once: each to the task's prompt (without a system prompt) while the dataset is empty, otherwise to
prompt_with_rewards built from the global top 1 to config.E finite responses with distinct contexts and rewards via
trainer.scs.Trainer.select_best_in_contexts. On prompt_with_rewards steps, when config.system_prompts is set to N
system prompts, config.M samples are split equally across them (M // N samples per system prompt); when it is None, all
config.M samples are generated without a system prompt.

Each step logs every reward and response to wandb, -inf and "" included.

Run python trainer/best-of-global.py --config config/best-of-global.py with an SGLang server and a tasks server on Tailscale.
"""

import asyncio
import math
import sys

import torch
import wandb
from absl import flags
from ml_collections import config_flags

from trainer.base import BaseTrainer
from trainer.scs import Trainer as SCSTrainer

FLAGS = flags.FLAGS


class Trainer(BaseTrainer):

    def __init__(self, config):
        if config.system_prompts is not None and (not config.system_prompts or config.M % len(config.system_prompts) != 0):
            raise ValueError("M must be a positive multiple of len(system_prompts)")
        super().__init__(config)

    async def run(self):
        """Runs config.L steps conditioning each step on the global top-E distinct finite responses."""
        task, L, M, E = self.task, self.config.L, self.config.M, self.config.E
        if self.config.system_prompts is None:
            system_prompts = [None] * M
        else:
            N = len(self.config.system_prompts)
            system_prompts = [system_prompt for system_prompt in self.config.system_prompts for _ in range(M // N)]
        dataset: list[tuple[str, float]] = []
        for l in range(L):
            if dataset:
                [in_contexts] = SCSTrainer.select_best_in_contexts(dataset, task, 1, E)
                prompts = [
                    task.prompt_with_rewards(
                        responses=[response for response, _ in in_contexts],
                        rewards=[reward for _, reward in in_contexts],
                    )
                ] * M
                responses, rewards = zip(*await asyncio.gather(*map(self.generate_and_evaluate, prompts, system_prompts)))
            else:
                prompts = [task.prompt()] * M
                responses, rewards = zip(*await asyncio.gather(*map(self.generate_and_evaluate, prompts)))
            rewards = torch.tensor(rewards, dtype=torch.float64)
            rewards_finite = rewards[rewards.isfinite()]
            batch_best = rewards_finite.max().item() if len(rewards_finite) else -math.inf
            dataset.extend(
                (response, reward)
                for response, reward in zip(responses, rewards.tolist(), strict=True)
                if math.isfinite(reward)
            )

            objective_evaluations = (l + 1) * M
            self.log_rewards(objective_evaluations=objective_evaluations, rewards=rewards)
            self.log_responses(objective_evaluations=objective_evaluations, rewards=rewards, responses=responses, prompts=prompts)
            print(
                f"[step {l + 1:3d}/{L} | eval {objective_evaluations:5d}/{L * M}] "
                f"batch_best={batch_best:8.4f} best={self.log_best_so_far_rewards:8.4f} "
                f"finite={len(rewards_finite):3d}/{M} hist={len(dataset)}",
                flush=True,
            )

        wandb.finish()


if __name__ == "__main__":
    config_flags.DEFINE_config_file("config", "config/best-of-global.py", "Global top-E best-of-global configuration.")
    FLAGS(sys.argv)
    trainer = Trainer(FLAGS.config)
    asyncio.run(trainer.run())

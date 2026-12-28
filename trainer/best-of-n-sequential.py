"""Searches for higher rewards by conditioning on the best responses so far, one response at a time.

Like best-of-n.py with one response per step, every response sampled under the client's default sampling params. Every
response of finite reward is kept in a single archive across both stages, which share a budget of config.L evaluations:

1. Warmup samples from the task's base prompt until config.E responses have distinct contexts and rewards.
2. Best-of-n samples from the prompt of the archive's top config.E responses with distinct contexts and rewards.

Run python trainer/best-of-n-sequential.py --config config/best-of-n-sequential.py with an SGLang server and a tasks
server on Tailscale.
"""

import asyncio
import math
import sys

import torch
import wandb
from absl import flags
from ml_collections import config_flags

from trainer.base import BaseTrainer
from trainer.bo import Trainer as BOTrainer

FLAGS = flags.FLAGS


class Trainer(BaseTrainer):
    """The trainer of best-of-n-sequential.

    Attributes:
        archive: list of (response, reward) with finite reward across both stages
        objective_evaluations: int, evaluations so far
        unlogged: list of (response, reward, prompt) since the last log of the responses
    """

    select_in_contexts = BOTrainer.select_in_contexts

    def __init__(self, config):
        if config.E < 1:
            raise ValueError("E must be positive")
        super().__init__(config)
        self.archive: list[tuple[str, float]] = []
        self.objective_evaluations = 0
        self.unlogged = []

    async def step(self, prompt: str):
        """Generates, evaluates and logs one response to the prompt, adding it to archive if its reward is finite."""
        response, reward = await self.generate_and_evaluate(prompt)
        self.objective_evaluations += 1
        if math.isfinite(reward):
            self.archive.append((response, reward))

        self.log_rewards(objective_evaluations=self.objective_evaluations, rewards=torch.tensor([reward], dtype=torch.float64))
        self.unlogged.append((response, reward, prompt))
        if self.objective_evaluations % self.config.log_responses_every == 0 or self.objective_evaluations == self.config.L:
            responses, rewards, prompts = zip(*self.unlogged)
            self.log_responses(
                objective_evaluations=self.objective_evaluations, rewards=torch.tensor(rewards, dtype=torch.float64),
                responses=responses, prompts=prompts,
            )
            self.unlogged = []
        print(f"[eval {self.objective_evaluations:5d}/{self.config.L}] reward={reward} best={self.log_best_so_far_rewards:8.4f}", flush=True)

    async def run_warmup(self):
        """Samples from the task's base prompt until archive has config.E examples."""
        while len(self.select_in_contexts(self.archive)) < self.config.E and self.objective_evaluations < self.config.L:
            await self.step(self.task.prompt())

    async def run_best_of_n(self):
        """Samples from the prompt of archive's best config.E examples until config.L evaluations."""
        while self.objective_evaluations < self.config.L:
            examples = self.select_in_contexts(self.archive)
            await self.step(self.task.prompt_with_rewards(responses=[response for response, _ in examples], rewards=[reward for _, reward in examples]))

    async def run(self):
        """Runs the warmup, then best-of-n."""
        await self.run_warmup()
        await self.run_best_of_n()
        wandb.finish()


if __name__ == "__main__":
    config_flags.DEFINE_config_file(
        "config",
        "config/best-of-n-sequential.py",
        "Conditioned sampling on the best responses so far, one response at a time.",
    )
    FLAGS(sys.argv)
    trainer = Trainer(FLAGS.config)
    asyncio.run(trainer.run())

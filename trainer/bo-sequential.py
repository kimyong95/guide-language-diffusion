"""Searches for higher rewards by mixing the most recent prompts, one response at a time.

Like bo.py with a batch of one, every response sampled under the client's default sampling params. Every response of
finite reward is kept in a single archive across both stages. The prompts are kept sorted ascending by the reward of
their best example. Two stages share a budget of config.L evaluations:

1. Warmup behaves like best-of-n-sequential: it samples from the task's base prompt until the archive has config.E
   responses with distinct contexts and rewards, then samples from the prompt of the archive's top config.E responses
   until the archive holds config.E * config.N valid responses with distinct contexts. The archive is then split into
   config.N consecutive chunks of config.E to form recent_prompts, sorted ascending by each chunk's best reward.
2. BO samples from the config.N prompts mixed by the weights BayesianOptimizer proposes, observes each reward right
   away, and maintains candidates as the top config.E finite responses (distinct contexts and rewards) since the last
   promotion. Once candidates has config.E entries and its best reward strictly exceeds max(recent_prompts.values()),
   it forms a new prompt (evicting the worst in recent_prompts), updates the archive and BO, and clears candidates.

Run python trainer/bo-sequential.py --config config/bo-sequential.py with an SGLang server and a tasks server on
Tailscale.
"""

import asyncio
import math
import sys

import torch
import wandb
from absl import flags
from ml_collections import config_flags

from trainer.base import BaseTrainer
from trainer.bo import BayesianOptimizer
from trainer.bo import Trainer as BOTrainer

FLAGS = flags.FLAGS


class Trainer(BaseTrainer):
    """The trainer of bo-sequential.

    Attributes:
        recent_prompts: dict of at most config.N prompts to the reward of their best example, ascending
        archive: list of (response, reward) with finite reward across both stages
        objective_evaluations: int, evaluations so far
        unlogged: list of (response, reward, prompt) since the last log of the responses
    """

    select_in_contexts = BOTrainer.select_in_contexts

    def __init__(self, config):
        if config.N < 2 or config.E < 1:
            raise ValueError("N must be at least 2, and E must be positive")
        super().__init__(config)
        self.bo = BayesianOptimizer(config.N, **config.bo)
        self.recent_prompts: dict[str, float] = {}
        self.archive: list[tuple[str, float]] = []
        self.objective_evaluations = 0
        self.unlogged = []

    async def group_generate_and_evaluate(self, prompts: list[str], weights: list[float]) -> tuple[str, float]:
        """Returns one response to the prompts mixed by the weights and its reward."""
        sampling_params = {"presence_penalty": 0.0, "repetition_penalty": 1.0}
        response = await self.client.group_generate(prompts, weights, sampling_params=sampling_params)
        reward = await self.tasks_client.evaluate(response)
        return response, reward

    def add_prompt(self, examples: list[tuple[str, float]]) -> str:
        """Adds the prompt of the examples, best first, to recent_prompts, keeping the best config.N, and returns it."""
        prompt = self.task.prompt_with_rewards([response for response, _ in examples], [reward for _, reward in examples])
        self.recent_prompts[prompt] = examples[0][1]
        self.recent_prompts = dict(sorted(self.recent_prompts.items(), key=lambda item: item[1])[-self.config.N:])
        return prompt

    def log_evaluation(self, response: str, reward: float, prompt: str | None = None, weights: list[float] | None = None):
        """Counts and logs one evaluation of a response to either a prompt or the prompts mixed by the weights."""
        self.objective_evaluations += 1
        self.log_rewards(
            objective_evaluations=self.objective_evaluations, rewards=torch.tensor([reward], dtype=torch.float64),
            extra={"bo-history": len(self.bo.obs_rewards)},
        )
        self.unlogged.append((response, reward, prompt))
        if self.objective_evaluations % self.config.log_responses_every == 0 or self.objective_evaluations == self.config.L:
            responses, rewards, prompts = zip(*self.unlogged)
            self.log_responses(
                objective_evaluations=self.objective_evaluations, rewards=torch.tensor(rewards, dtype=torch.float64),
                responses=responses, prompts=prompts,
            )
            self.unlogged = []
        print(
            f"[eval {self.objective_evaluations:5d}/{self.config.L}] weights={weights} reward={reward} "
            f"best={self.log_best_so_far_rewards:8.4f} prompts={len(self.recent_prompts)}/{self.config.N} {self.bo}",
            flush=True,
        )

    async def run_warmup(self):
        """Runs best-of-n-sequential until archive has config.E * config.N valid samples, then splits it into
        config.N prompts sorted ascending by best reward."""
        E, N = self.config.E, self.config.N
        seen_contexts = set()
        while len(self.archive) < E * N and self.objective_evaluations < self.config.L:
            examples = self.select_in_contexts(self.archive)
            if len(examples) == E:
                prompt = self.task.prompt_with_rewards([r for r, _ in examples], [v for _, v in examples])
            else:
                prompt = self.task.prompt()
            response, reward = await self.generate_and_evaluate(prompt)
            self.log_evaluation(response, reward, prompt=prompt)
            if not math.isfinite(reward):
                continue
            context = self.task.extract_in_context(response)
            if context is not None and context not in seen_contexts:
                seen_contexts.add(context)
                self.archive.append((response, reward))

        if len(self.archive) == E * N:
            for i in range(0, E * N, E):
                chunk = sorted(self.archive[i:i + E], key=lambda item: item[1], reverse=True)
                self.add_prompt(chunk)

    async def run_bo(self):
        """Proposes, generates and evaluates until config.L evaluations, promoting the top config.E candidates
        whenever their best beats the archive's best."""
        if len(self.recent_prompts) < self.config.N:
            return
        self.bo.set_prompts(list(self.recent_prompts))
        candidates: list[tuple[str, float]] = []
        while self.objective_evaluations < self.config.L:
            weights = self.bo.propose(1)
            response, reward = await self.group_generate_and_evaluate(self.bo.active_prompts, weights[0].tolist())
            self.bo.observe(weights, [reward])
            self.log_evaluation(response, reward, weights=weights[0].tolist())
            if not math.isfinite(reward):
                continue
            candidates = self.select_in_contexts(candidates + [(response, reward)])
            if len(candidates) == self.config.E and candidates[0][1] > max(self.recent_prompts.values()):
                self.archive.extend(candidates)
                self.add_prompt(candidates)
                self.bo.set_prompts(list(self.recent_prompts))
                candidates = []

    async def run(self):
        """Runs the warmup, then BO."""
        await self.run_warmup()
        await self.run_bo()
        wandb.finish()


if __name__ == "__main__":
    config_flags.DEFINE_config_file(
        "config",
        "config/bo-sequential.py",
        "Bayesian optimization of mixing weights w over the most recent prompts, one response at a time.",
    )
    FLAGS(sys.argv)
    trainer = Trainer(FLAGS.config)
    asyncio.run(trainer.run())

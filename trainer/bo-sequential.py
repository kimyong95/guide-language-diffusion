"""Searches for higher rewards by mixing the most recent prompts, one response at a time.

Like bo.py with a batch of one, every response sampled under the client's default sampling params. The mixture prompts
are kept sorted ascending by the reward of their best example. Two stages share a budget of config.L evaluations:

1. Warmup samples from the task's base prompt until it holds config.E * config.N valid responses with distinct contexts.
   Those responses are split into config.N consecutive chunks of config.E to form mixture_prompts, sorted ascending by
   each chunk's best reward.
2. BO samples from the config.N prompts mixed by the weights BayesianOptimizer proposes, observes each reward right
   away, and maintains historical_data as unpromoted finite responses keyed by their extracted in-context string.
   Whenever max reward in historical_data strictly exceeds min(mixture_prompts.values()) and
   select_in_contexts(historical_data) returns config.E entries, it removes those config.E entries from
   historical_data, forms a new prompt (evicting the worst in mixture_prompts), and updates BO.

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

FLAGS = flags.FLAGS


class Trainer(BaseTrainer):
    """The trainer of bo-sequential.

    Attributes:
        objective_evaluations: int, evaluations so far
        unlogged: list of (response, reward, prompt) since the last log of the responses
    """

    def __init__(self, config):
        if config.N < 2 or config.E < 1:
            raise ValueError("N must be at least 2, and E must be positive")
        super().__init__(config)
        self.bo = BayesianOptimizer(config.N, **config.bo)
        self.objective_evaluations = 0
        self.unlogged = []

    async def group_generate_and_evaluate(self, prompts: list[str], weights: list[float]) -> tuple[str, float]:
        """Returns one response to the prompts mixed by the weights and its reward."""
        sampling_params = {"presence_penalty": 0.0, "repetition_penalty": 1.0}
        response = await self.client.group_generate(prompts, weights, sampling_params=sampling_params)
        reward = await self.tasks_client.evaluate(response)
        return response, reward

    def select_in_contexts(self, historical_data: dict[str, float]) -> list[tuple[str, float]]:
        """Selects up to config.E (context, reward) entries with distinct rewards, highest reward first."""
        selected = []
        rewards = set()
        for context, reward in sorted(historical_data.items(), key=lambda item: item[1], reverse=True):
            if len(selected) >= self.config.E:
                break
            if reward in rewards:
                continue
            selected.append((context, reward))
            rewards.add(reward)
        return selected

    def add_prompt(self, mixture_prompts: dict[str, float], examples: list[tuple[str, float]]) -> dict[str, float]:
        """Adds the prompt of the examples, best first, to mixture_prompts, keeping the best config.N."""
        prompt = self.task.prompt_with_rewards(contexts=[context for context, _ in examples], rewards=[reward for _, reward in examples])
        mixture_prompts[prompt] = examples[0][1]
        return dict(sorted(mixture_prompts.items(), key=lambda item: item[1])[-self.config.N:])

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
            f"best={self.log_best_so_far_rewards:8.4f} prompts={len(self.bo.active_prompts)}/{self.config.N} {self.bo}",
            flush=True,
        )

    async def run_warmup(self) -> dict[str, float]:
        """Samples from task.prompt() until collecting config.E * config.N valid samples with distinct contexts, then
        splits them into config.N prompts sorted ascending by best reward and returns mixture_prompts."""
        E, N = self.config.E, self.config.N
        prompt = self.task.prompt()
        samples: dict[str, float] = {}
        while len(samples) < E * N:
            response, reward = await self.generate_and_evaluate(prompt)
            self.log_evaluation(response, reward, prompt=prompt)
            if not math.isfinite(reward):
                continue
            context = self.task.extract_in_context(response)
            if context is not None and context not in samples:
                samples[context] = reward

        mixture_prompts: dict[str, float] = {}
        items = list(samples.items())
        for i in range(0, E * N, E):
            chunk = sorted(items[i:i + E], key=lambda item: item[1], reverse=True)
            mixture_prompts = self.add_prompt(mixture_prompts, chunk)
        return mixture_prompts

    async def run_bo(self, mixture_prompts: dict[str, float]):
        """Proposes, generates and evaluates until config.L evaluations, rotating the top config.E distinct examples
        from historical_data into mixture_prompts whenever historical_data's best strictly beats
        min(mixture_prompts.values())."""
        self.bo.set_prompts(list(mixture_prompts))
        historical_data: dict[str, float] = {}
        while self.objective_evaluations < self.config.L:
            weights = self.bo.propose(1)
            response, reward = await self.group_generate_and_evaluate(self.bo.active_prompts, weights[0].tolist())
            self.bo.observe(weights, [reward])
            self.log_evaluation(response, reward, weights=weights[0].tolist())
            if not math.isfinite(reward):
                continue
            context = self.task.extract_in_context(response)
            if context is None or context in historical_data:
                continue
            historical_data[context] = reward
            if max(historical_data.values()) > min(mixture_prompts.values()):
                examples = self.select_in_contexts(historical_data)
                if len(examples) == self.config.E:
                    for context, _ in examples:
                        historical_data.pop(context)
                    mixture_prompts = self.add_prompt(mixture_prompts, examples)
                    self.bo.set_prompts(list(mixture_prompts))

    async def run(self):
        """Runs the warmup, then BO."""
        mixture_prompts = await self.run_warmup()
        await self.run_bo(mixture_prompts)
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

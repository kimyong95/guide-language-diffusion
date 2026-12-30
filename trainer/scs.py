"""Searches config.task.name's programs toward a higher reward by sequential conditioned sampling (SCS, Gideoni et al.,
2026) with config.model.name inside SGLang, no training.

The dataset is the responses of finite reward of the latest step that has any, with their rewards, empty at first.
Every one of config.L steps samples config.M responses under the client's SAMPLING_PARAMS, all M at once,
and evaluates each once: each to the task's prompt (without a system prompt) while the dataset is empty, otherwise to
prompt_with_rewards built from up to config.E in-context examples selected per sample by config.in_contexts_selection:
- "random": each sample draws min(config.E, len(dataset)) examples at random without replacement from the dataset.
- "best": every sample shares the dataset's top 1 to config.E finite responses with distinct contexts and rewards.
On prompt_with_rewards steps, when config.system_prompts is set to N system prompts, config.M samples are split equally
across them (M // N samples per system prompt); when it is None, all config.M samples are generated without a system
prompt. A step without a response of finite reward keeps the dataset unchanged, so the next step selects from it again,
as the paper retries such a generation.

Each step logs every reward and response to wandb, -inf and "" included.

Run python trainer/scs.py --config config/scs.py with an SGLang server and a tasks server on Tailscale.
"""

import asyncio
import math
import random
import sys

import torch
import wandb
from absl import flags
from ml_collections import config_flags

from trainer.base import BaseTrainer

FLAGS = flags.FLAGS


class Trainer(BaseTrainer):

    def __init__(self, config):
        if config.in_contexts_selection not in ("random", "best"):
            raise ValueError(f"Unknown in_contexts_selection={config.in_contexts_selection!r}; expected 'random' or 'best'")
        if config.system_prompts is not None and (not config.system_prompts or config.M % len(config.system_prompts) != 0):
            raise ValueError("M must be a positive multiple of len(system_prompts)")
        super().__init__(config)

    @staticmethod
    def select_random_in_contexts(
        dataset: list[tuple[str, float]],
        N: int,
        E: int,
    ) -> list[list[tuple[str, float]]]:
        """Selects N independent random subsets of min(E, len(dataset)) pairs without replacement."""
        e = min(E, len(dataset))
        return [random.sample(dataset, e) for _ in range(N)]

    @staticmethod
    def select_best_in_contexts(
        dataset: list[tuple[str, float]],
        task,
        N: int,
        E: int,
    ) -> list[list[tuple[str, float]]]:
        """Selects the top up to E pairs with distinct contexts and rewards, repeated N times."""
        in_contexts = []
        contexts, rewards = set(), set()
        for response, reward in sorted(dataset, key=lambda item: item[1], reverse=True):
            if len(in_contexts) >= E:
                break
            if reward in rewards:
                continue
            context = task.extract_in_context(response)
            if context is None or context in contexts:
                continue
            in_contexts.append((response, reward))
            contexts.add(context)
            rewards.add(reward)
        return [list(in_contexts) for _ in range(N)]

    @staticmethod
    def select_in_contexts(
        dataset: list[tuple[str, float]],
        task,
        N: int,
        E: int,
        mode: str,
    ) -> list[list[tuple[str, float]]]:
        """Selects N groups of up to E in-context (response, reward) pairs from a non-empty finite dataset."""
        if mode == "random":
            return Trainer.select_random_in_contexts(dataset, N, E)
        if mode == "best":
            return Trainer.select_best_in_contexts(dataset, task, N, E)
        raise ValueError(f"Unknown mode={mode!r}; expected 'random' or 'best'")

    async def run(self):
        """Runs config.L steps of sampling config.M responses conditioned on the dataset, evaluating them and replacing
        the dataset."""
        task, L, M, E = self.task, self.config.L, self.config.M, self.config.E
        mode = self.config.in_contexts_selection
        if self.config.system_prompts is None:
            system_prompts = [None] * M
        else:
            N = len(self.config.system_prompts)
            system_prompts = [system_prompt for system_prompt in self.config.system_prompts for _ in range(M // N)]
        dataset = []
        for l in range(L):
            if dataset:
                all_in_contexts = self.select_in_contexts(dataset, task, M, E, mode)
                prompts = [
                    task.prompt_with_rewards(
                        responses=[response for response, _ in in_contexts],
                        rewards=[reward for _, reward in in_contexts],
                    )
                    for in_contexts in all_in_contexts
                ]
                responses, rewards = zip(*await asyncio.gather(*map(self.generate_and_evaluate, prompts, system_prompts)))
            else:
                prompts = [task.prompt()] * M
                responses, rewards = zip(*await asyncio.gather(*map(self.generate_and_evaluate, prompts)))
            rewards = torch.tensor(rewards, dtype=torch.float64)
            dataset = [(response, reward) for response, reward in zip(responses, rewards.tolist()) if math.isfinite(reward)] or dataset

            objective_evaluations = (l + 1) * M
            self.log_rewards(objective_evaluations=objective_evaluations, rewards=rewards)
            self.log_responses(objective_evaluations=objective_evaluations, rewards=rewards, responses=responses, prompts=prompts)

        wandb.finish()


if __name__ == "__main__":
    config_flags.DEFINE_config_file("config", "config/scs.py", "Sequential conditioned sampling configuration.")
    FLAGS(sys.argv)
    trainer = Trainer(FLAGS.config)
    asyncio.run(trainer.run())

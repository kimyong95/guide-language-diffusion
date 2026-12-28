"""Searches config.task.name's programs toward a higher reward by sequential conditioned sampling with config.model.name
inside SGLang, no training, conditioning each step on the best responses of the latest step.

Every one of config.L steps samples config.M responses under the client's SAMPLING_PARAMS, all M at once,
and evaluates each once: each to the task's prompt before any finite response has been seen, otherwise to its
prompt_with_rewards using the dataset's top 1 to config.E finite responses with distinct contexts and distinct
rewards (used as-is without padding when fewer than config.E exist), so all config.M responses share the same prompt.
A step without a response of finite reward keeps the previous finite dataset unchanged, just like SCS.

Each step logs every reward and response to wandb, -inf and "" included.

Run python trainer/best-of-n.py --config config/best-of-n.py with an SGLang server and a tasks server on Tailscale.
"""

import asyncio
import math
import sys

import torch
import wandb
from absl import flags
from ml_collections import config_flags

from trainer.base import BaseTrainer

FLAGS = flags.FLAGS


class Trainer(BaseTrainer):

    def select_in_contexts(self, dataset: list[tuple[str, float]]) -> list[tuple[str, float]]:
        """Selects up to E responses with independently unique contexts and rewards."""
        selected = []
        contexts, rewards = set(), set()
        for response, reward in sorted(dataset, key=lambda item: item[1], reverse=True):
            if len(selected) >= self.config.E:
                break
            if reward in rewards:
                continue
            context = self.task.extract_in_context(response)
            if context is None or context in contexts:
                continue
            selected.append((response, reward))
            contexts.add(context)
            rewards.add(reward)
        return selected

    async def run(self):
        """Runs config.L steps of sampling config.M responses, evaluating them and updating the dataset."""
        task, L, M = self.task, self.config.L, self.config.M
        dataset = []
        for l in range(L):
            if dataset:
                examples = self.select_in_contexts(dataset)
                prompts = [task.prompt_with_rewards(responses=[r for r, _ in examples], rewards=[v for _, v in examples])] * M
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
    config_flags.DEFINE_config_file("config", "config/best-of-n.py", "Sequential conditioned sampling on the best responses configuration.")
    FLAGS(sys.argv)
    trainer = Trainer(FLAGS.config)
    asyncio.run(trainer.run())

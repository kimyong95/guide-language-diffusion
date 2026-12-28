"""Searches config.task.name's programs toward a higher reward by sequential conditioned sampling (SCS, Gideoni et al.,
2026) with config.model.name inside SGLang, no training.

The dataset is the responses of finite reward of the latest step that has any, with their rewards, empty at first.
Every one of config.L steps samples config.M responses under the client's SAMPLING_PARAMS, all M at once,
and evaluates each once: each to the task's prompt while the dataset is empty, otherwise to its
prompt_with_rewards of up to config.E in-context examples drawn from the dataset at random without replacement, as the
paper does. A step without a response of finite reward keeps the dataset, so the next step selects from it again, as the
paper retries such a generation.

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

    def select_in_contexts(self, dataset: list) -> list:
        """The dataset's in-context examples: config.E of them drawn at random without replacement.

        Args:
            dataset: list (D) of (str, float), the responses with their rewards, nonempty

        Returns:
            list (at most config.E) of (str, float)
        """
        return random.sample(dataset, min(self.config.E, len(dataset)))

    async def run(self):
        """Runs config.L steps of sampling config.M responses conditioned on the dataset, evaluating them and replacing
        the dataset."""
        task, L, M = self.task, self.config.L, self.config.M
        dataset = []
        for l in range(L):
            prompts = []
            for m in range(M):
                if dataset:
                    in_contexts = self.select_in_contexts(dataset)
                    prompts.append(task.prompt_with_rewards(responses=[response for response, _ in in_contexts], rewards=[reward for _, reward in in_contexts]))
                else:
                    prompts.append(task.prompt())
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

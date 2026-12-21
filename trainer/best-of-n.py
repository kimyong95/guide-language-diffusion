"""Searches config.task.name's programs toward a higher reward by sequential conditioned sampling with config.model.name
inside SGLang, no training, conditioning each step on the best responses of the latest step.

The dataset is the responses of finite reward of the latest step that has any, with their rewards, empty at first.
Every one of config.L steps samples config.M responses under the client's SAMPLING_PARAMS, all M in one generate call,
and evaluates each once: each to the task's prompt while the dataset is empty, otherwise to its
prompt_with_rewards using up to config.E examples with distinct contexts and distinct rewards,
so every one of a step's config.M responses has the same prompt. A step without a response of finite reward keeps the
dataset, so the next step selects from it again.

Each step logs every reward and response to wandb, -inf and "" included.

Run python trainer/best-of-n.py --config config/best-of-n.py with a tag:server worker available.
"""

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

    def run(self):
        """Runs config.L steps of sampling config.M responses conditioned on the dataset, evaluating them and replacing
        the dataset."""
        task, L, M = self.task, self.config.L, self.config.M
        dataset = []
        for l in range(L):
            if dataset:
                examples = self.select_in_contexts(dataset)
                prompt = task.prompt_with_rewards([r for r, _ in examples], [v for _, v in examples])
            else:
                prompt = task.prompt()
            prompts = [prompt] * M
            responses = self.client.generate(prompts)
            rewards = torch.tensor(task.evaluate(responses), dtype=torch.float64)
            dataset = [(response, reward) for response, reward in zip(responses, rewards.tolist()) if math.isfinite(reward)] or dataset

            objective_evaluations = (l + 1) * M
            self.log_rewards(objective_evaluations=objective_evaluations, rewards=rewards)
            self.log_responses(objective_evaluations=objective_evaluations, rewards=rewards, responses=responses, prompts=prompts)

        wandb.finish()


if __name__ == "__main__":
    config_flags.DEFINE_config_file("config", "config/best-of-n.py", "Sequential conditioned sampling on the best responses configuration.")
    FLAGS(sys.argv)
    trainer = Trainer(FLAGS.config)
    trainer.run()

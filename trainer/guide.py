"""Searches for higher rewards by mixing the latest N distinct prompts with sampled β weights.

Tracks the config.N most recent distinct prompts together with each prompt's latest batch of config.M IID rewards.
Until there are config.N distinct prompts, each step runs IID sampling (like best-of-n) and constructs the next prompt
from the batch's top config.E examples with distinct contexts and rewards. Once config.N distinct prompts exist, the
trainer alternates between:
  1. a guide step: shuffle each prompt's config.M IID rewards without replacement, drop nonfinite (-inf) prompts per
     draw j, compute guide.md's closed-form mixing weights w* from β_i = r_{i,j}, and generate one response per active
     draw via group_generate; then construct a new prompt from the batch's top config.E examples.
  2. an IID step: sample config.M IID responses from that new prompt to measure its reward distribution, store it in
     the rolling window of config.N prompts, and prepare the next guide step.

Run python trainer/guide.py --config config/guide.py with a tag:server worker available.
"""

import math
import random
import sys

import torch
import wandb
from absl import flags
from ml_collections import config_flags

from sglang_client import SGLangClient
from trainer.base import BaseTrainer

FLAGS = flags.FLAGS


def mixing_weights(beta: list[float]) -> list[float]:
    """Returns guide.md's w*, maximizing β_W = Σ w_i β_i subject to Σ w_i = 1 and (1/K) Σ w_i² = 1.

    Uniform weights for K = 1 or a constant β.

    Args:
        beta: list (K) of finite float, each active prompt's sampled reward β_i

    Returns:
        list (K) of float
    """
    K = len(beta)
    if K == 1:
        return [1.0]
    values = torch.tensor(beta, dtype=torch.float64)
    centered = values - values.mean()
    norm = centered.norm()
    if norm == 0:
        return [1.0 / K] * K
    return (1.0 / K + math.sqrt(K - 1.0 / K) * centered / norm).tolist()


class Trainer(BaseTrainer):

    def __init__(self, config):
        if config.N < 1 or config.M < 1 or config.E < 1:
            raise ValueError("N, M and E must be positive")
        super().__init__(config)

    def setup_pipeline(self):
        """Sets up the IID client and the group-generation client."""
        super().setup_pipeline()
        self.group_client = SGLangClient(**{
            **self.config.model.to_dict(),
            "sampling_params": dict(self.config.group_sampling_params),
        })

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

    def run_guide_step(self, recent_prompts: dict[str, list[float]]) -> tuple[list[str], list[float]]:
        """Samples M responses by drawing one reward per prompt without replacement and mixing active prompts.

        Prompts with nonfinite drawn rewards are ignored; if all N are nonfinite for a draw, falls back to the latest
        prompt with weight 1.
        """
        M = self.config.M
        prompts = list(recent_prompts.keys())
        all_rewards = [random.sample(rewards, M) for rewards in recent_prompts.values()]

        all_prompts, all_weights = [], []
        for j in range(M):
            active = [(p, r[j]) for p, r in zip(prompts, all_rewards) if math.isfinite(r[j])]
            if active:
                active_prompts, active_beta = zip(*active)
                all_prompts.append(list(active_prompts))
                all_weights.append(mixing_weights(list(active_beta)))
            else:
                all_prompts.append([prompts[-1]])
                all_weights.append([1.0])

        responses = self.group_client.group_generate(all_prompts, all_weights)
        rewards = [float(reward) for reward in self.task.evaluate(responses)]
        return responses, rewards

    def run(self):
        """Runs IID warmup until N distinct prompts are collected, then alternates guide and IID steps."""
        L, M, N = self.config.L, self.config.M, self.config.N
        recent_prompts: dict[str, list[float]] = {}
        prompt = self.task.prompt()

        for l in range(L):
            is_guide = len(recent_prompts) == N and (l - N) % 2 == 0
            if is_guide:
                responses, rewards = self.run_guide_step(recent_prompts)
                prompts = [None] * M
            else:
                prompts = [prompt] * M
                responses = self.client.generate(prompts)
                rewards = [float(reward) for reward in self.task.evaluate(responses)]
                recent_prompts.pop(prompt, None)
                recent_prompts[prompt] = rewards
                recent_prompts = dict(list(recent_prompts.items())[-N:])

            dataset = [(response, reward) for response, reward in zip(responses, rewards) if math.isfinite(reward)]
            examples = self.select_in_contexts(dataset)
            if examples:
                prompt = self.task.prompt_with_rewards([response for response, _ in examples], [reward for _, reward in examples])

            objective_evaluations = (l + 1) * M
            rewards_tensor = torch.tensor(rewards, dtype=torch.float64)
            self.log_rewards(objective_evaluations=objective_evaluations, rewards=rewards_tensor, extra={"step": l, "is-guide": int(is_guide)})
            self.log_responses(objective_evaluations=objective_evaluations, rewards=rewards_tensor, responses=responses, prompts=prompts)

            mode = "guide" if is_guide else "iid"
            print(
                f"[step {l + 1:3d}/{L} | {mode:5s} | eval {objective_evaluations:5d}/{L * M}] "
                f"batch_best={max((reward for _, reward in dataset), default=-math.inf):8.4f} best={self.log_best_so_far_rewards:8.4f} "
                f"finite={len(dataset):3d}/{M} prompts={len(recent_prompts)}/{N}",
                flush=True,
            )

        wandb.finish()


if __name__ == "__main__":
    config_flags.DEFINE_config_file(
        "config",
        "config/guide.py",
        "Alternating non-replacement sampled-β group generation and IID sampling.",
    )
    FLAGS(sys.argv)
    trainer = Trainer(FLAGS.config)
    trainer.run()

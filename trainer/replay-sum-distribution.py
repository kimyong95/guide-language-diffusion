"""Searches config.task.name's responses toward a higher reward with config.model.name inside SGLang, alternating exploit
steps that select one in-context prompt and explore steps that sample a sum mixture of recent prompts, no training.

A prompt is held as its in-context responses and their rewards, in_contexts, and built from them only where it is used,
by prompt: the task's prompt without in-context responses, prompts_with_rewards of them otherwise. A batch is config.M
responses sampled from the prompts of all_in_contexts with weights w, by the pipeline's group_generate, each token from
max(0, Σ_k w_k p_k(y_t | y_<t)) renormalized, under RAW_SAMPLING_PARAMS: temperature 1, without top-k, top-p, min-p or
penalties; each response is evaluated once, and R_l is batch l's max reward. A single prompt is one in_contexts of
weight 1.

Batch 0 is sampled from the task's prompt. Each later batch l is sampled from:
    l < config.K: the single prompt of batch l - 1's first config.E-combination by Batch.next_combination.
    explore, l - config.K even: the sum mixture of the prompts of the last config.K single-prompt batches, of
        guide.md's weights w*_i = 1/K + √(1 - 1/K²) (R_i - R̄) / σ_R.
    exploit, l - config.K odd: batch l - 1, of the explore sum mixture, makes config.N candidate prompts p_i of its
        next config.N config.E-combinations, and batch l - 2, of a single prompt p_base, is the dataset: its finite
        responses x_j in none of the candidates' in_contexts, with rewards r_j normalized to zero mean and unit
        variance. guide.md's importance sampling selects the single prompt of the highest R_i = Σ_j φ_ij r_j, φ_ij the
        snis ratio under p_base. Without a dataset it takes the first candidate.

Every step logs every reward and response to wandb, -inf and "" included, with its prompt when it is a single prompt.

Usage: CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python trainer/replay-sum-distribution.py --config config/replay-sum-distribution.py
"""

import sys

import numpy as np
import torch
import wandb
from absl import flags
from ml_collections import config_flags
from scipy.special import logsumexp, softmax

from trainer.base import BaseTrainer
from trainer.mixins import Batch

FLAGS = flags.FLAGS
RAW_SAMPLING_PARAMS = {"temperature": 1.0, "top_p": 1.0, "top_k": -1, "min_p": 0.0, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0}


class Trainer(BaseTrainer):

    def setup_pipeline(self, **kwargs):
        """BaseTrainer's pipeline, sampling under RAW_SAMPLING_PARAMS."""
        super().setup_pipeline(**kwargs)
        self.pipeline.sampling_params = RAW_SAMPLING_PARAMS

    @staticmethod
    def fit_weights(R: np.ndarray) -> np.ndarray:
        """guide.md's w* of a sum mixture of K prompts maximizing Σ_i w_i R_i subject to Σ_i w_i² ≤ K and
        Σ_i w_i = 1: w*_i = 1/K + √(1 - 1/K²) (R_i - R̄) / σ_R, uniform when σ_R is 0.

        Args:
            R: (K,) float, R_i

        Returns:
            (K,) float, w*
        """
        K = len(R)
        sigma_R = R.std()
        if sigma_R == 0:
            return np.full(K, 1 / K)
        return 1 / K + np.sqrt(1 - 1 / K**2) * (R - R.mean()) / sigma_R

    def prompt(self, in_contexts: tuple[list[str], list[float]]) -> str:
        """The prompt of in_contexts: the task's prompt without in-context responses, prompts_with_rewards of them
        otherwise.

        Args:
            in_contexts: list (E) of str, the in-context responses, and list (E) of float, their rewards

        Returns:
            str
        """
        responses, rewards = in_contexts
        return self.task.prompts_with_rewards(responses, rewards) if responses else self.task.prompt()

    def run(self):
        """Samples batch 0 from the task's prompt, then config.L - 1 batches from the single prompt of the previous
        batch's best combination while l < config.K, and then alternately from the explore sum mixture and the exploit
        selection."""
        L, K = self.config.L, self.config.K
        batches = [self.sample_batch([([], [])], np.ones(1), objective_evaluations=0)]
        objective_evaluations = len(batches[0].responses)

        for l in range(1, L):
            if l < K:
                all_in_contexts, w = [batches[-1].next_combination()], np.ones(1)
            elif (l - K) % 2 == 0:
                single_batches = [batch for batch in batches if len(batch.in_contexts[0]) == 1][-K:]
                R = np.array([batch.rewards.max() for batch in single_batches])
                all_in_contexts, w = [batch.in_contexts[0][0] for batch in single_batches], self.fit_weights(R)
            else:
                all_in_contexts, w = [self.select(candidate_batch=batches[-1], dataset_batch=batches[-2])], np.ones(1)

            batches.append(self.sample_batch(all_in_contexts, w, objective_evaluations))
            objective_evaluations += len(batches[-1].responses)

        wandb.finish()

    def select(self, candidate_batch: Batch, dataset_batch: Batch) -> tuple[list[str], list[float]]:
        """guide.md's importance sampling selection among candidate_batch's next config.N config.E-combinations, on
        dataset_batch's finite responses in none of them under its p_base.

        Args:
            candidate_batch: Batch, whose combinations make the candidate prompts
            dataset_batch: Batch, of p_base and the dataset

        Returns:
            the in_contexts of the candidate of the highest R_i; the first candidate's without a dataset
        """
        N = self.config.N
        candidate_in_contexts = [candidate_batch.next_combination() for _ in range(N)]
        excluded_responses = {response.strip() for responses, _ in candidate_in_contexts for response in responses}
        dataset_indices = [j for j in np.flatnonzero(np.isfinite(dataset_batch.rewards)) if dataset_batch.responses[j].strip() not in excluded_responses]
        if not dataset_indices:
            return candidate_in_contexts[0]
        all_in_contexts, w = dataset_batch.in_contexts
        log_p = self.pipeline.log_probs([self.prompt(in_contexts) for in_contexts in candidate_in_contexts + all_in_contexts], [dataset_batch.responses[j] for j in dataset_indices]).numpy()
        log_p_base = logsumexp(log_p[N:], axis=0, b=w[:, None])
        dataset_rewards = dataset_batch.rewards[dataset_indices]
        dataset_rewards = (dataset_rewards - dataset_rewards.mean()) / (dataset_rewards.std() or 1.0)
        R = softmax(log_p[:N] - log_p_base, axis=1) @ dataset_rewards
        return candidate_in_contexts[int(np.argmax(R))]

    def sample_batch(self, all_in_contexts: list[tuple[list[str], list[float]]], w: np.ndarray, objective_evaluations: int) -> Batch:
        """Samples config.M responses from the sum mixture of the prompts of all_in_contexts with weights w, evaluates
        each once and logs them to wandb.

        Args:
            all_in_contexts: list (G) of in_contexts
            w: (G,) float, their weights
            objective_evaluations: int, the run's evaluations before this batch

        Returns:
            Batch of in_contexts (all_in_contexts, w), the responses and their rewards
        """
        prompts = [self.prompt(in_contexts) for in_contexts in all_in_contexts]
        responses = self.pipeline.group_generate([prompts] * self.config.M, [w.tolist()] * self.config.M, "sum")
        rewards = np.array(self.task.evaluate(responses), dtype=np.float64)
        objective_evaluations += len(responses)
        self.log_rewards(objective_evaluations=objective_evaluations, rewards=torch.tensor(rewards, dtype=torch.float64))
        self.log_responses(objective_evaluations=objective_evaluations, rewards=torch.tensor(rewards, dtype=torch.float64), responses=responses, prompts=[prompts[0] if len(prompts) == 1 else None] * len(responses))
        return Batch((all_in_contexts, w), responses, rewards, self.config.E)


if __name__ == "__main__":
    config_flags.DEFINE_config_file("config", "config/replay-sum-distribution.py", "Sum mixture of in-context prompts configuration.")
    FLAGS(sys.argv)
    trainer = Trainer(FLAGS.config)
    trainer.run()

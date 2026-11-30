"""Searches config.task.name's responses toward a higher reward by moving a sum mixture of in-context distributions with
config.model.name inside SGLang, no training.

The base distribution starts as the task's prompt. Each of config.L steps samples config.M responses from it and
evaluates each once. The best batch is the batch of the highest max reward so far, kept with the base distribution
p_base that sampled it and a CombinationIter of its config.E-combinations, which a later batch replaces only by a higher
max reward. Each step takes the best batch's next config.N combinations, each making one candidate distribution p_i,
prompts_with_rewards of them. On the same dataset for every candidate distribution, the best batch's finite responses
x_j whose story is in none of the combinations taken from it so far and whose p_base(x_j) is positive, with rewards r_j
normalized to zero mean and unit variance over the dataset, guide.md's sum of distributions estimates each candidate
distribution's expected reward R_i by importance sampling under the best batch's p_base, by config.p_ratio_normalize:
    raw: R_i = mean_j p_i(x_j) / p_base(x_j) r_j
    snis: R_i = Σ_j φ_ij r_j, φ_ij = (p_i(x_j) / p_base(x_j)) / Σ_k p_i(x_k) / p_base(x_k)
    truncated: R_i = Σ_j φ̃_ij r_j, φ̃_ij = min(φ_ij, 1/√M) / Σ_k min(φ_ik, 1/√M), M the dataset's size (Ionides 2008)
and fits the weights of their sum mixture π(x; w) = Σ_i w_i p_i(x), maximizing Σ_i w_i R_i subject to Σ_i w_i² ≤ N and
Σ_i w_i = 1:
    w*_i = 1/N + √(1 - 1/N²) (R_i - R̄) / σ_R
At the end of the step π(x; w*) becomes the base distribution.

The base distribution is the sum mixture π(x; w) of its distributions p_k, so p_base(x_j) = Σ_k w_k p_k(x_j). It is
sampled by the pipeline's group_generate, each token from max(0, Σ_k w_k p_k(y_t | y_<t)) renormalized, under RAW_SAMPLING_PARAMS:
temperature 1, without top-k, top-p, min-p or penalties, as log_probs scores.

Every step logs every reward and response to wandb, -inf and "" included.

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
from trainer.mixins import CombinationIter

FLAGS = flags.FLAGS
RAW_SAMPLING_PARAMS = {"temperature": 1.0, "top_p": 1.0, "top_k": -1, "min_p": 0.0, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0}


class Trainer(BaseTrainer):

    def setup_pipeline(self, **kwargs):
        """BaseTrainer's pipeline, sampling under RAW_SAMPLING_PARAMS."""
        super().setup_pipeline(**kwargs)
        self.pipeline.sampling_params = RAW_SAMPLING_PARAMS

    @staticmethod
    def expected_rewards(log_p: np.ndarray, log_p_base: np.ndarray, rewards: np.ndarray, p_ratio_normalize: str) -> np.ndarray:
        """guide.md's importance sampling estimate R_i of each distribution i's expected reward, by p_ratio_normalize:
            raw: R_i = mean_j p_i(x_j) / p_base(x_j) r_j
            snis: R_i = Σ_j φ_ij r_j, φ_ij = (p_i(x_j) / p_base(x_j)) / Σ_k p_i(x_k) / p_base(x_k)
            truncated: R_i = Σ_j φ̃_ij r_j, φ̃_ij = min(φ_ij, 1/√M) / Σ_k min(φ_ik, 1/√M) (Ionides 2008)

        Args:
            log_p: (N, M) float, log p_i(x_j)
            log_p_base: (M,) float, log p_base(x_j)
            rewards: (M,) float, r_j
            p_ratio_normalize: str, "raw", "snis" or "truncated"

        Returns:
            (N,) float
        """
        log_ratio = log_p - log_p_base
        M = log_ratio.shape[1]
        if p_ratio_normalize == "raw":
            log_R, sign = logsumexp(log_ratio, axis=1, b=rewards, return_sign=True)
            return sign * np.exp(log_R) / M
        elif p_ratio_normalize == "snis":
            phi = softmax(log_ratio, axis=1)
            return phi @ rewards
        elif p_ratio_normalize == "truncated":
            phi = softmax(log_ratio, axis=1)
            phi = np.minimum(phi, 1 / np.sqrt(M))
            phi = phi / phi.sum(axis=1, keepdims=True)
            return phi @ rewards
        else:
            raise ValueError(f"unknown p_ratio_normalize {p_ratio_normalize!r}")

    @staticmethod
    def fit_weights(R: np.ndarray) -> np.ndarray:
        """guide.md's w* maximizing Σ_i w_i R_i subject to Σ_i w_i² ≤ N and Σ_i w_i = 1:
        w*_i = 1/N + √(1 - 1/N²) (R_i - R̄) / σ_R, uniform when σ_R is 0.

        Args:
            R: (N,) float, R_i

        Returns:
            (N,) float, w*
        """
        N = len(R)
        sigma_R = R.std()
        if sigma_R == 0:
            return np.full(N, 1 / N)
        return 1 / N + np.sqrt(1 - 1 / N**2) * (R - R.mean()) / sigma_R

    def run(self):
        """Runs config.L steps of sampling config.M responses from the base distribution, evaluating them, keeping the
        batch of the best max reward, estimating on it the expected reward of the candidate distributions of its next
        config.N config.E-combinations, and replacing the base distribution by their sum mixture of weights w*."""
        task, L, M, N, E = self.task, self.config.L, self.config.M, self.config.N, self.config.E
        base_distributions, w = [task.prompt()], np.ones(1)
        best_max_reward = None

        for l in range(L):
            responses = self.pipeline.group_generate([base_distributions] * M, [w.tolist()] * M, "sum")
            rewards = np.array(task.evaluate(responses), dtype=np.float64)

            if best_max_reward is None or rewards.max() > best_max_reward:
                best_max_reward = rewards.max()
                best_base_distributions, best_w, best_responses, best_rewards = base_distributions, w, responses, rewards
                combination_iter, excluded_stories = CombinationIter(rewards, E), set()

            all_in_context_indices = combination_iter.take(N)
            excluded_stories |= {best_responses[j].strip() for indices in all_in_context_indices for j in indices}
            dataset_indices = [j for j in np.flatnonzero(np.isfinite(best_rewards)) if best_responses[j].strip() not in excluded_stories]
            if dataset_indices:
                candidate_distributions = [task.prompts_with_rewards([best_responses[j] for j in indices], [best_rewards[j] for j in indices]) for indices in all_in_context_indices]
                log_p = self.pipeline.log_probs(candidate_distributions + best_base_distributions, [best_responses[j] for j in dataset_indices]).numpy()
                log_p_base, sign = logsumexp(log_p[N:], axis=0, b=best_w[:, None], return_sign=True)
                positive = sign > 0
                if positive.any():
                    dataset_rewards = best_rewards[dataset_indices][positive]
                    dataset_rewards = (dataset_rewards - dataset_rewards.mean()) / (dataset_rewards.std() or 1.0)
                    R = self.expected_rewards(log_p[:N, positive], log_p_base[positive], dataset_rewards, self.config.p_ratio_normalize)
                    base_distributions, w = candidate_distributions, self.fit_weights(R)

            objective_evaluations = (l + 1) * M
            rewards = torch.tensor(rewards, dtype=torch.float64)
            self.log_rewards(objective_evaluations=objective_evaluations, rewards=rewards)
            self.log_responses(objective_evaluations=objective_evaluations, rewards=rewards, responses=responses)

        wandb.finish()


if __name__ == "__main__":
    config_flags.DEFINE_config_file("config", "config/replay-sum-distribution.py", "Sum mixture of in-context distributions configuration.")
    FLAGS(sys.argv)
    trainer = Trainer(FLAGS.config)
    trainer.run()

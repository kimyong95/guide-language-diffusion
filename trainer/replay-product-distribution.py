"""Searches config.task.name's responses toward a higher reward by moving a product of in-context distributions with
config.model.name inside SGLang, no training.

The base distribution starts as the task's prompt. Each of config.L steps samples config.M responses from it and
evaluates each once. The best batch is the batch of the highest max reward so far, kept with the base distribution
p_base that sampled it and a CombinationIter of its config.E-combinations, which a later batch replaces only by a higher
max reward. Each step takes the best batch's next config.N combinations, each making one candidate distribution p_i,
prompts_with_rewards of them. On the same dataset for every candidate distribution, the best batch's finite responses
x_j whose story is in none of the combinations taken from it so far and whose log probabilities are all finite,
guide.md's product of distributions takes each candidate distribution's log probability ratio through the normalized
ratio φ_ij under the best batch's p_base:
    ψ_ij = log φ_ij, φ_ij = (p_i(x_j) / p_base(x_j)) / Σ_k p_i(x_k) / p_base(x_k)
its covariance with the reward, g_i = mean_j (ψ_ij - ψ̄_i)(r_j - r̄), and fits the weights of their product
π(x; w) = Π_i p_i(x)^w_i / Z(w), maximizing Σ_i w_i g_i subject to Σ_i w_i² ≤ N and Σ_i w_i = 1:
    w*_i = 1/N + √(1 - 1/N²) (g_i - ḡ) / σ_g
At the end of the step π(x; w*) becomes the base distribution.

The base distribution is the product π(x; w) of its distributions p_k, so log p_base(x_j) = Σ_k w_k log p_k(x_j) up to
log Z(w), which cancels in ψ_ij. It is sampled by the pipeline's group_generate, each token from Π_k p_k(y_t | y_<t)^w_k
renormalized, under RAW_SAMPLING_PARAMS: temperature 1, without top-k, top-p, min-p or penalties, as log_probs scores.

Every step logs every reward and response to wandb, -inf and "" included.

Usage: CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python trainer/replay-product-distribution.py --config config/replay-product-distribution.py
"""

import sys

import numpy as np
import torch
import wandb
from absl import flags
from ml_collections import config_flags
from scipy.special import log_softmax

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
    def log_ratio_covariances(log_p: np.ndarray, log_p_base: np.ndarray, rewards: np.ndarray) -> np.ndarray:
        """guide.md's covariance g_i = mean_j (ψ_ij - ψ̄_i)(r_j - r̄) of each distribution i's log probability ratio
        ψ_ij = log φ_ij with the reward.

        Args:
            log_p: (N, M) float, log p_i(x_j)
            log_p_base: (M,) float, log p_base(x_j)
            rewards: (M,) float, r_j

        Returns:
            (N,) float, g
        """
        psi = log_softmax(log_p - log_p_base, axis=1)
        return (psi - psi.mean(axis=1, keepdims=True)) @ (rewards - rewards.mean()) / len(rewards)

    @staticmethod
    def fit_weights(g: np.ndarray) -> np.ndarray:
        """guide.md's w* maximizing Σ_i w_i g_i subject to Σ_i w_i² ≤ N and Σ_i w_i = 1:
        w*_i = 1/N + √(1 - 1/N²) (g_i - ḡ) / σ_g, uniform when σ_g is 0.

        Args:
            g: (N,) float, g_i

        Returns:
            (N,) float, w*
        """
        N = len(g)
        sigma_g = g.std()
        if sigma_g == 0:
            return np.full(N, 1 / N)
        return 1 / N + np.sqrt(1 - 1 / N**2) * (g - g.mean()) / sigma_g

    def run(self):
        """Runs config.L steps of sampling config.M responses from the base distribution, evaluating them, keeping the
        batch of the best max reward, estimating on it the covariance g_i with the reward of the log probability ratio
        of the candidate distributions of its next config.N config.E-combinations, and replacing the base distribution
        by their product of weights w*."""
        task, L, M, N, E = self.task, self.config.L, self.config.M, self.config.N, self.config.E
        base_distributions, w = [task.prompt()], np.ones(1)
        best_max_reward = None

        for l in range(L):
            responses = self.pipeline.group_generate([base_distributions] * M, [w.tolist()] * M, "product")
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
                finite = np.isfinite(log_p).all(axis=0)
                if finite.any():
                    log_p_base = best_w @ log_p[N:, finite]
                    g = self.log_ratio_covariances(log_p[:N, finite], log_p_base, best_rewards[dataset_indices][finite])
                    base_distributions, w = candidate_distributions, self.fit_weights(g)

            objective_evaluations = (l + 1) * M
            rewards = torch.tensor(rewards, dtype=torch.float64)
            self.log_rewards(objective_evaluations=objective_evaluations, rewards=rewards)
            self.log_responses(objective_evaluations=objective_evaluations, rewards=rewards, responses=responses)

        wandb.finish()


if __name__ == "__main__":
    config_flags.DEFINE_config_file("config", "config/replay-product-distribution.py", "Product of in-context distributions configuration.")
    FLAGS(sys.argv)
    trainer = Trainer(FLAGS.config)
    trainer.run()

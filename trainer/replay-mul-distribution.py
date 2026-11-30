"""Searches config.task.name's responses toward a higher reward by moving a product of in-context distributions with
config.model.name inside SGLang, no training.

The base distribution p_base is the product of its distributions p_k, starting as the task's prompt alone. Each of
config.L steps samples config.M responses from it, evaluates each once, and stores each with its reward in all_data.
The step's new distribution is prompts_with_rewards of all_data's config.E stories of the highest finite rewards, their
rewards distinct, popped from all_data once the base distribution takes it. The candidate distributions p_i, N in all,
are the base distribution's distributions and the new one, less the one of the lowest weight w_k once the base
distribution holds config.N. On the same dataset for every candidate distribution, the step's finite responses x_j whose
story is none of the new distribution's and whose log probabilities are all finite, guide.md's product of distributions
takes each candidate distribution's log probability ratio through the normalized ratio φ_ij:
    ψ_ij = log φ_ij, φ_ij = (p_i(x_j) / p_base(x_j)) / Σ_k p_i(x_k) / p_base(x_k)
its covariance with the reward, g_i = mean_j (ψ_ij - ψ̄_i)(r_j - r̄), and fits the weights of their product
π(x; w) = Π_i p_i(x)^w_i / Z(w), maximizing Σ_i w_i g_i subject to Σ_i w_i² ≤ N and Σ_i w_i = 1:
    w*_i = 1/N + √(1 - 1/N²) (g_i - ḡ) / σ_g
At the end of the step π(x; w*) becomes the base distribution.

The base distribution is the product π(x; w) of its distributions p_k, so log p_base(x_j) = Σ_k w_k log p_k(x_j) up to
log Z(w), which cancels in ψ_ij. It is sampled by the pipeline's group_generate, each token from Π_k p_k(y_t | y_<t)^w_k
renormalized, under RAW_SAMPLING_PARAMS: temperature 1, without top-k, top-p, min-p or penalties, as log_probs scores.

Every step logs every reward and response to wandb, -inf and "" included.

Usage: CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python trainer/replay-mul-distribution.py --config config/replay-mul-distribution.py
"""

import sys

import numpy as np
import torch
import wandb
from absl import flags
from ml_collections import config_flags
from scipy.special import log_softmax

from trainer.base import BaseTrainer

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
        """Runs config.L steps of sampling config.M responses from the base distribution, evaluating them into
        all_data, replacing the base distribution's distribution of the lowest weight by the new distribution of
        all_data's config.E top stories, popped from all_data, and refitting the weights w* of their product."""
        task, L, M, N, E = self.task, self.config.L, self.config.M, self.config.N, self.config.E
        base_distributions, w = [task.prompt()], np.ones(1)
        all_data = {}

        for l in range(L):
            responses = self.pipeline.group_generate([base_distributions] * M, [w.tolist()] * M, "product")
            rewards = np.array(task.evaluate(responses), dtype=np.float64)
            finite_indices = np.flatnonzero(np.isfinite(rewards))
            for response, reward in zip(responses, rewards):
                all_data[response.strip()] = float(reward)

            top_data = {}
            for story, reward in sorted(all_data.items(), key=lambda data: -data[1]):
                if len(top_data) < E and np.isfinite(reward) and reward not in top_data.values():
                    top_data[story] = reward

            dataset_indices = [j for j in finite_indices if responses[j].strip() not in top_data]
            if len(top_data) == E and dataset_indices:
                B = len(base_distributions)
                union_distributions = base_distributions + [task.prompts_with_rewards(list(top_data), list(top_data.values()))]
                candidate_indices = list(range(B + 1))
                if B == N:
                    candidate_indices.remove(int(np.argmin(w)))
                log_p = self.pipeline.log_probs(union_distributions, [responses[j] for j in dataset_indices]).numpy()
                finite = np.isfinite(log_p).all(axis=0)
                if finite.any():
                    log_p_base = w @ log_p[:B, finite]
                    g = self.log_ratio_covariances(log_p[candidate_indices][:, finite], log_p_base, rewards[dataset_indices][finite])
                    base_distributions, w = [union_distributions[i] for i in candidate_indices], self.fit_weights(g)
                    for story in top_data:
                        del all_data[story]

            objective_evaluations = (l + 1) * M
            rewards = torch.tensor(rewards, dtype=torch.float64)
            self.log_rewards(objective_evaluations=objective_evaluations, rewards=rewards)
            self.log_responses(objective_evaluations=objective_evaluations, rewards=rewards, responses=responses)

        wandb.finish()


if __name__ == "__main__":
    config_flags.DEFINE_config_file("config", "config/replay-mul-distribution.py", "Product of in-context distributions configuration.")
    FLAGS(sys.argv)
    trainer = Trainer(FLAGS.config)
    trainer.run()

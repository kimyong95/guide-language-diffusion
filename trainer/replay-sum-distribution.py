"""Searches config.task.name's responses toward a higher reward by moving a sum mixture of in-context prompts with
config.model.name inside SGLang, no training.

A prompt is held as its in-context responses and their rewards, in_contexts, and built from them only where it is used,
by prompt: the task's prompt without in-context responses, prompts_with_rewards of them otherwise. A batch is config.M
responses sampled from the sum mixture of the prompts of all_in_contexts with weights w, by the pipeline's
group_generate, each token from max(0, Σ_k w_k p_k(y_t | y_<t)) renormalized, under RAW_SAMPLING_PARAMS: temperature 1,
without top-k, top-p, min-p or penalties; each response is evaluated once.

Batch 0 is sampled from the task's prompt. Each of the config.L - 1 later steps takes the step's batch's next config.N
config.E-sequences by Batch.next_sequence as all_in_contexts, each of one prompt of p_i. On the previous step's batch,
p_base its sum mixture, the dataset of its finite responses x_j whose p_base(x_j) = Σ_k w_k p_k(x_j) is positive, with
rewards r_j normalized to zero mean and unit variance, guide.md's importance sampling estimates each prompt's expected
reward
    R_i = Σ_j φ_ij r_j, φ_ij = (p_i(x_j) / p_base(x_j)) / Σ_k p_i(x_k) / p_base(x_k)
and the step samples its batch from the sum mixture of guide.md's weights
    w*_i = 1/N + √(1 - 1/N²) (R_i - R̄) / σ_R
uniform at the first step, without a previous batch, or without a dataset.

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
        """guide.md's w* of a sum mixture of N prompts maximizing Σ_i w_i R_i subject to Σ_i w_i² ≤ N and
        Σ_i w_i = 1: w*_i = 1/N + √(1 - 1/N²) (R_i - R̄) / σ_R, uniform when σ_R is 0.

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

    def expected_rewards(self, all_in_contexts: list[tuple[list[str], list[float]]], base_batch: Batch) -> np.ndarray:
        """guide.md's importance sampling estimate R_i of each prompt's expected reward, on base_batch's finite
        responses of positive p_base(x_j) under its sum mixture p_base, their rewards normalized to zero mean and unit
        variance.

        Args:
            all_in_contexts: list (N) of in_contexts
            base_batch: Batch, of p_base and the dataset

        Returns:
            (N,) float, R; 0 without a dataset
        """
        N = len(all_in_contexts)
        dataset_indices = np.flatnonzero(np.isfinite(base_batch.rewards))
        if len(dataset_indices) == 0:
            return np.zeros(N)
        base_all_in_contexts, base_w = base_batch.in_contexts
        log_p = self.pipeline.log_probs([self.prompt(in_contexts) for in_contexts in all_in_contexts + base_all_in_contexts], [base_batch.responses[j] for j in dataset_indices]).numpy()
        log_p_base, sign = logsumexp(log_p[N:], axis=0, b=base_w[:, None], return_sign=True)
        positive = sign > 0
        if not positive.any():
            return np.zeros(N)
        dataset_rewards = base_batch.rewards[dataset_indices][positive]
        dataset_rewards = (dataset_rewards - dataset_rewards.mean()) / (dataset_rewards.std() or 1.0)
        return softmax(log_p[:N, positive] - log_p_base[positive], axis=1) @ dataset_rewards

    def run(self):
        """Samples batch 0 from the task's prompt, then runs config.L - 1 steps of estimating on the previous step's
        batch the expected reward of the prompts of the step's batch's next config.N config.E-sequences, and sampling
        the next batch from their sum mixture of weights w*."""
        L, N = self.config.L, self.config.N
        batch, previous_batch = self.sample_batch([([], [])], np.ones(1), objective_evaluations=0), None
        objective_evaluations = len(batch.responses)

        for _ in range(L - 1):
            all_in_contexts = [batch.next_sequence() for _ in range(N)]
            w = np.full(N, 1 / N) if previous_batch is None else self.fit_weights(self.expected_rewards(all_in_contexts, previous_batch))
            previous_batch, batch = batch, self.sample_batch(all_in_contexts, w, objective_evaluations)
            objective_evaluations += len(batch.responses)

        wandb.finish()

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

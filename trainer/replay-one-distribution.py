"""Searches config.task.name's responses toward a higher reward by moving a single in-context prompt with
config.model.name inside SGLang, no mixture and no training.

A prompt is held as its in-context responses and their rewards, in_contexts, and built from them only where it is used,
by prompt: the task's prompt without in-context responses, prompts_with_rewards of them otherwise. A batch is config.M
responses sampled from the prompt of its in_contexts, each evaluated once. The base in_contexts start empty, and the
first step's batch is its batch. Each of the config.L - 1 later steps takes the step's batch's next config.N
config.E-combinations by Batch.next_combination as the candidate in_contexts, each of one candidate prompt of p_i. By
config.base_mode, the base batch is the step's batch ("current") or the previous step's batch ("previous"), p_base the
prompt that sampled it. On the same dataset for every candidate, the base batch's finite responses x_j in none of the
candidate in_contexts, with rewards r_j normalized to zero mean and unit variance over the dataset, guide.md's
importance sampling estimates each candidate's expected reward R_i with exact sequence likelihoods under p_i and
p_base, by config.p_ratio_normalize:
    raw: R_i = mean_j p_i(x_j) / p_base(x_j) r_j
    snis: R_i = Σ_j φ_ij r_j, φ_ij = (p_i(x_j) / p_base(x_j)) / Σ_k p_i(x_k) / p_base(x_k)
    truncated: R_i = Σ_j φ̃_ij r_j, φ̃_ij = min(φ_ij, 1/√M) / Σ_k min(φ_ik, 1/√M), M the dataset's size (Ionides 2008)
The candidate in_contexts of the highest R_i become the base in_contexts, and the step samples its batch. In
"previous" mode the first step, without a previous batch, takes the first candidate in_contexts.

Responses are sampled under RAW_SAMPLING_PARAMS: temperature 1, without top-k, top-p, min-p or penalties, so that
p_base(x_j) is the exact likelihood of sampling x_j.

Every step logs every evaluated reward and response, with its prompt, to wandb, -inf and "" included, at the run's
evaluations so far.

Usage: CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python trainer/replay-one-distribution.py --config config/replay-one-distribution.py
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
    def expected_rewards(log_p: np.ndarray, log_p_base: np.ndarray, rewards: np.ndarray, p_ratio_normalize: str) -> np.ndarray:
        """guide.md's importance sampling estimate R_i of each candidate i's expected reward, by p_ratio_normalize:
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
        """Samples a batch from the task's prompt, then runs config.L - 1 steps of estimating on the base batch of
        config.base_mode the expected reward of the candidate in_contexts of the step's batch's next config.N
        config.E-combinations, replacing the base in_contexts by the candidate in_contexts of the highest, and sampling
        from them the next batch.

        Raises:
            ValueError: config.base_mode is neither "current" nor "previous"
        """
        L, N, base_mode = self.config.L, self.config.N, self.config.base_mode
        base_in_contexts = ([], [])
        batch, previous_batch = self.sample_batch(base_in_contexts, objective_evaluations=0), None
        objective_evaluations = len(batch.responses)

        for _ in range(L - 1):
            candidate_in_contexts = [batch.next_combination() for _ in range(N)]
            if base_mode == "current":
                base_batch = batch
            elif base_mode == "previous":
                base_batch = previous_batch
            else:
                raise ValueError(f"unknown base_mode {base_mode!r}")

            if base_batch is None:
                base_in_contexts = candidate_in_contexts[0]
            else:
                excluded_responses = {response.strip() for responses, _ in candidate_in_contexts for response in responses}
                dataset_indices = [j for j in np.flatnonzero(np.isfinite(base_batch.rewards)) if base_batch.responses[j].strip() not in excluded_responses]
                if dataset_indices:
                    log_p = self.pipeline.log_probs([self.prompt(in_contexts) for in_contexts in candidate_in_contexts + [base_batch.in_contexts]], [base_batch.responses[j] for j in dataset_indices]).numpy()
                    dataset_rewards = base_batch.rewards[dataset_indices]
                    dataset_rewards = (dataset_rewards - dataset_rewards.mean()) / (dataset_rewards.std() or 1.0)
                    i = int(np.argmax(self.expected_rewards(log_p[:-1], log_p[-1], dataset_rewards, self.config.p_ratio_normalize)))
                    base_in_contexts = candidate_in_contexts[i]

            previous_batch, batch = batch, self.sample_batch(base_in_contexts, objective_evaluations)
            objective_evaluations += len(batch.responses)

        wandb.finish()

    def sample_batch(self, in_contexts: tuple[list[str], list[float]], objective_evaluations: int) -> Batch:
        """Samples config.M responses from the prompt of in_contexts, evaluates each once and logs them to wandb.

        Args:
            in_contexts: list (E) of str, the in-context responses, and list (E) of float, their rewards
            objective_evaluations: int, the run's evaluations before this batch

        Returns:
            Batch of the in_contexts, the responses and their rewards
        """
        prompt = self.prompt(in_contexts)
        responses = self.pipeline.generate([prompt] * self.config.M)
        rewards = np.array(self.task.evaluate(responses), dtype=np.float64)
        objective_evaluations += len(responses)
        self.log_rewards(objective_evaluations=objective_evaluations, rewards=torch.tensor(rewards, dtype=torch.float64))
        self.log_responses(objective_evaluations=objective_evaluations, rewards=torch.tensor(rewards, dtype=torch.float64), responses=responses, prompts=[prompt] * len(responses))
        return Batch(in_contexts, responses, rewards, self.config.E)


if __name__ == "__main__":
    config_flags.DEFINE_config_file("config", "config/replay-one-distribution.py", "Single in-context prompt configuration.")
    FLAGS(sys.argv)
    trainer = Trainer(FLAGS.config)
    trainer.run()

"""Searches config.task.name's responses toward a higher reward by moving a single in-context prompt with
config.model.name inside SGLang, no mixture and no training.

A batch is config.M responses sampled from a prompt, deduplicated by dedup against the prompt's in-context responses,
each remaining response evaluated once. The base prompt starts as the task's prompt, without in-context responses, and
the first step's batch as its batch. Each of the config.L - 1 later steps takes the step's batch's next config.N
config.E-combinations by Batch.next_combination, each making one candidate prompt of p_i, prompts_with_rewards of them.
On the same dataset for every candidate prompt, the step's batch's finite responses x_j in none of the step's
combinations, with rewards r_j normalized to zero mean and unit variance over the dataset, guide.md's importance sampling
estimates each candidate prompt's expected reward R_i with exact sequence likelihoods under p_i and p_base, of the
prompt that sampled the step's batch, by config.p_ratio_normalize:
    raw: R_i = mean_j p_i(x_j) / p_base(x_j) r_j
    snis: R_i = Σ_j φ_ij r_j, φ_ij = (p_i(x_j) / p_base(x_j)) / Σ_k p_i(x_k) / p_base(x_k)
    truncated: R_i = Σ_j φ̃_ij r_j, φ̃_ij = min(φ_ij, 1/√M) / Σ_k min(φ_ik, 1/√M), M the dataset's size (Ionides 2008)
The candidate prompt of the highest R_i becomes the base prompt, its combination's responses the base in-context
responses, and the step samples its batch.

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

    @staticmethod
    def dedup(parents: list[str], children: list[str]) -> list[str]:
        """The children without duplicates among them, each kept at its first, and without those equal to a parent,
        compared stripped.

        Args:
            parents: list of str, the in-context responses of the prompt that sampled the children
            children: list of str, the responses it sampled

        Returns:
            list of str, the subset of children, in their order
        """
        seen = {parent.strip() for parent in parents}
        unique_children = []
        for child in children:
            if child.strip() not in seen:
                seen.add(child.strip())
                unique_children.append(child)
        return unique_children

    def run(self):
        """Samples a batch from the task's prompt, then runs config.L - 1 steps of estimating on the step's batch the
        expected reward of the candidate prompts of its next config.N config.E-combinations, replacing the base prompt
        by the candidate prompt of the highest, and sampling from it the next batch."""
        task, L, N = self.task, self.config.L, self.config.N
        base_prompt, base_in_contexts = task.prompt(), []
        batch = self.sample_batch(base_prompt, base_in_contexts, objective_evaluations=0)
        objective_evaluations = len(batch.responses)

        for _ in range(L - 1):
            all_in_context = [batch.next_combination() for _ in range(N)]
            excluded_responses = {response.strip() for responses, _ in all_in_context for response in responses}
            dataset_indices = [j for j in np.flatnonzero(np.isfinite(batch.rewards)) if batch.responses[j].strip() not in excluded_responses]
            if dataset_indices:
                candidate_prompts = [task.prompts_with_rewards(responses, rewards) for responses, rewards in all_in_context]
                log_p = self.pipeline.log_probs(candidate_prompts + [batch.prompt], [batch.responses[j] for j in dataset_indices]).numpy()
                dataset_rewards = batch.rewards[dataset_indices]
                dataset_rewards = (dataset_rewards - dataset_rewards.mean()) / (dataset_rewards.std() or 1.0)
                i = int(np.argmax(self.expected_rewards(log_p[:-1], log_p[-1], dataset_rewards, self.config.p_ratio_normalize)))
                base_prompt, base_in_contexts = candidate_prompts[i], all_in_context[i][0]

            batch = self.sample_batch(base_prompt, base_in_contexts, objective_evaluations)
            objective_evaluations += len(batch.responses)

        wandb.finish()

    def sample_batch(self, prompt: str, in_contexts: list[str], objective_evaluations: int) -> Batch:
        """Samples config.M responses from the prompt, dedups them against its in-context responses, evaluates each
        remaining once and logs them to wandb.

        Args:
            prompt: str
            in_contexts: list of str, the prompt's in-context responses
            objective_evaluations: int, the run's evaluations before this batch

        Returns:
            Batch of the prompt, its deduplicated responses and their rewards
        """
        responses = self.dedup(in_contexts, self.pipeline.generate([prompt] * self.config.M))
        rewards = np.array(self.task.evaluate(responses), dtype=np.float64)
        objective_evaluations += len(responses)
        self.log_rewards(objective_evaluations=objective_evaluations, rewards=torch.tensor(rewards, dtype=torch.float64))
        self.log_responses(objective_evaluations=objective_evaluations, rewards=torch.tensor(rewards, dtype=torch.float64), responses=responses, prompts=[prompt] * len(responses))
        return Batch(prompt, responses, rewards, self.config.E)


if __name__ == "__main__":
    config_flags.DEFINE_config_file("config", "config/replay-one-distribution.py", "Single in-context prompt configuration.")
    FLAGS(sys.argv)
    trainer = Trainer(FLAGS.config)
    trainer.run()

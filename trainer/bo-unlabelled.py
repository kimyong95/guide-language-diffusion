"""Searches config.task.name's programs toward a higher reward across config.C independent chains of Bayesian
optimization over the weights w of the per-token product Π_i p_i^w_i of each chain's pool of N ≤ config.N unlabelled
prompts (task.prompt_with_response), with config.model.name inside SGLang, no training.

Each chain starts with prompts = [task.prompt()] (N = 1) and an empty pool. On each of config.L steps, every chain
proposes one weight w on the sphere {w : Σ_i w_i = 1, Σ_i w_i² = N} — initial_points(N)[0] when its BO history is
empty, else maximizing μ + κσ of a GP over w whose mean conditions on the current pool's valid observations
(standardized to zero mean and unit variance) and whose variance conditions on all observations for the current pool,
failed ones included. All config.C chains sample one response each in a single group_generate call — under
RAW_SAMPLING_PARAMS while filling the pool (len(pool) < config.N) and at config.temperature (0 greedy) once the pool
is full (len(pool) == config.N) — and evaluate each response once.

Whenever a chain's top-config.N distinct responses change, that chain rebuilds its pool and prompts and fresh-starts
its BO (clearing its GP history so rewards are re-normalized over the new pool's observations).

Usage: CUDA_VISIBLE_DEVICES=2,3 PYTHONPATH=. python trainer/bo-unlabelled.py --config config/bo-unlabelled.py
"""

import math
import sys

import torch
import wandb
from absl import flags
from ml_collections import config_flags

from trainer.base import BaseTrainer
from trainer.bo import RAW_SAMPLING_PARAMS, Posterior, initial_points, maximize_ucb

FLAGS = flags.FLAGS


class Chain:
    """One independent BO chain with its own ranked distinct responses, top-N pool (up to N_max), and GP history."""

    def __init__(self, N_max: int, task):
        """
        Args:
            N_max: int, maximum number of prompts in this chain's pool (config.N)
            task: task instance providing prompt() and prompt_with_response()
        """
        self.N_max = N_max
        self.ranked = {}
        self.pool = []
        self.prompts = [task.prompt()]
        self.W_history = torch.zeros(0, 1, dtype=torch.float64)
        self.y_history = torch.zeros(0, dtype=torch.float64)

    @property
    def N(self) -> int:
        """Current number of distributions in this chain."""
        return len(self.prompts)

    @property
    def is_full(self) -> bool:
        """Whether the pool has reached N_max distinct responses."""
        return len(self.pool) == self.N_max

    def update_ranked(self, responses: list[str], rewards: list[float]):
        """Records each response of finite reward in self.ranked under its stripped text, keeping the
        highest-rewarded copy."""
        for response, reward in zip(responses, rewards):
            if math.isfinite(reward) and reward > self.ranked.get(response.strip(), (None, -math.inf))[1]:
                self.ranked[response.strip()] = (response, reward)

    def refresh_pool(self, task) -> bool:
        """Rebuilds the top-N_max distinct pool; if it changed, updates prompts and fresh-starts the BO history.

        Returns:
            bool, whether the pool changed
        """
        new_pool = sorted(self.ranked.values(), key=lambda item: item[1], reverse=True)[:self.N_max]
        if [response.strip() for response, _ in new_pool] == [response.strip() for response, _ in self.pool]:
            return False
        self.pool = new_pool
        self.prompts = [task.prompt_with_response(response) for response, _ in new_pool]
        self.W_history = torch.zeros(0, self.N, dtype=torch.float64)
        self.y_history = torch.zeros(0, dtype=torch.float64)
        return True

    def propose(self, cfg) -> torch.Tensor:
        """Proposes one weight w on the sphere: initial_points(N)[0] on a fresh BO, else GP-UCB's maximizer.

        Args:
            cfg: config.bo

        Returns:
            (N) float64
        """
        if len(self.W_history) == 0:
            return initial_points(self.N)[0]
        valid = self.y_history.isfinite()
        posterior = Posterior(self.W_history[valid], self.y_history[valid], self.W_history, math.sqrt(self.N), cfg.noise_variance, cfg.kappa)
        return maximize_ucb(posterior, self.N, cfg.num_candidates, cfg.num_starts)

    def observe(self, w: torch.Tensor, response: str, reward: float, task) -> bool:
        """Records (w, reward) in the current BO history, updates ranked, and fresh-starts BO if the pool changes.

        Returns:
            bool, whether the pool changed
        """
        self.W_history = torch.cat([self.W_history, w[None]])
        self.y_history = torch.cat([self.y_history, torch.tensor([reward], dtype=torch.float64)])
        self.update_ranked([response], [reward])
        return self.refresh_pool(task)


class Trainer(BaseTrainer):

    def __init__(self, config):
        super().__init__(config)
        self.weight_table = wandb.Table(columns=["chain", "w", "pool", "reward", "pool-updated", "objective-evaluations", "step"], log_mode="INCREMENTAL")

    def setup_pipeline(self, **kwargs):
        """BaseTrainer's pipeline, sampling under RAW_SAMPLING_PARAMS at config.temperature, 0 greedy."""
        super().setup_pipeline(**kwargs)
        self.pipeline.sampling_params = {**RAW_SAMPLING_PARAMS, "temperature": self.config.temperature}

    def run(self):
        """Runs config.L steps across config.C independent chains, filling each chain's pool up to config.N under
        RAW_SAMPLING_PARAMS and switching to config.temperature once full."""
        task, L, C, N_max = self.task, self.config.L, self.config.C, self.config.N
        chains = [Chain(N_max, task) for _ in range(C)]
        objective_evaluations = 0

        for l in range(L):
            all_prompts = [chain.prompts for chain in chains]
            all_pool_rewards = [[reward for _, reward in chain.pool] for chain in chains]
            all_sampling_params = [None if chain.is_full else RAW_SAMPLING_PARAMS for chain in chains]
            W_step = [chain.propose(self.config.bo) for chain in chains]
            responses = self.pipeline.group_generate(all_prompts, [w.tolist() for w in W_step], mode="product", all_sampling_params=all_sampling_params)
            rewards = task.evaluate(responses)

            updated = [chain.observe(w, response, reward, task) for chain, w, response, reward in zip(chains, W_step, responses, rewards)]
            objective_evaluations += C
            for c, (w, pool_rewards, reward, did_update) in enumerate(zip(W_step, all_pool_rewards, rewards, updated)):
                self.weight_table.add_data(c, w.tolist(), pool_rewards, reward, did_update, objective_evaluations, l)
            pool_bests = [chain.pool[0][1] for chain in chains if chain.pool]
            pool_worsts = [chain.pool[-1][1] for chain in chains if chain.pool]
            extra = {
                "step": l,
                "pool-updates": sum(updated),
                "pool-reward-best": max(pool_bests) if pool_bests else -math.inf,
                "pool-reward-worst": min(pool_worsts) if pool_worsts else -math.inf,
            }
            self.log_rewards(objective_evaluations=objective_evaluations, rewards=torch.tensor(rewards, dtype=torch.float64), extra=extra)
            self.log_responses(objective_evaluations=objective_evaluations, rewards=torch.tensor(rewards, dtype=torch.float64), responses=responses, prompts=[None] * C, extra={"weights": self.weight_table})

        wandb.finish()


if __name__ == "__main__":
    config_flags.DEFINE_config_file("config", "config/bo-unlabelled.py", "Independent-chain Bayesian optimization over unlabelled reference prompt weights.")
    FLAGS(sys.argv)
    trainer = Trainer(FLAGS.config)
    trainer.run()

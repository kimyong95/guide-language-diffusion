"""Searches for higher rewards by mixing config.system_prompts with Bayesian optimization.

Every one of config.L outer steps samples config.M responses: before any finite response has been seen, it samples
task.prompt() without system prompts (and without recording those samples in the BO GP); once a finite response has
been seen, it builds prompt_with_rewards from the top 1 to config.E valid responses with distinct contexts and rewards
via trainer.scs.Trainer.select_best_in_contexts—either across all previous outer steps (config.in_contexts_selection =
"global-best") or from the latest outer step with any finite response ("batch-best")—and pairs it with the
N = len(config.system_prompts) strategy system prompts. Over config.K inner BO updates of batch size config.B, it
optimizes mixing weights w directly on the constraint ball B_N = {w : Σ w_i = 1, (1/N) Σ w_i² ≤ 1} using a single
exact BoTorch SingleTaskGP (fixed RBF lengthscale ell, fixed noise std sigma, frozen constant mean 0,
outcome_transform=None) fit on per-prompt Gaussian rank scores over all rewards (with non-finite rewards tied at the
bottom rank) and Thompson Sampling via draw_matheron_paths (or log NEI when config.B is 1). Raw observations (including
-inf) are indexed by user prompt and normalized just-in-time at proposal time; the outer loop tracks recent_prompts
and retains only prompts used in the most recent config.max_steps outer steps. Responses are decoded greedily
(temperature=0.0) when config.greedy is True or sampled under the client's default SAMPLING_PARAMS otherwise, from the
product of the N distributions weighted by w.

Run python trainer/bo.py --config config/bo.py with an SGLang server and a tasks server on Tailscale.
"""

import asyncio
import math
import sys

import torch
import wandb
from absl import flags
from botorch.acquisition.logei import qLogNoisyExpectedImprovement
from botorch.models import SingleTaskGP
from botorch.sampling.pathwise import draw_matheron_paths
from gpytorch.constraints import GreaterThan
from gpytorch.kernels import RBFKernel
from gpytorch.likelihoods import GaussianLikelihood
from ml_collections import config_flags
from scipy.stats import norm, rankdata

from trainer.base import BaseTrainer
from trainer.scs import Trainer as SCSTrainer

FLAGS = flags.FLAGS


def gaussian_rank_transform(rewards: list[float]) -> torch.Tensor:
    """Maps rewards to midpoint normal scores Φ⁻¹((rank - 0.5) / m) with non-finite values tied at the bottom."""
    values = [r if math.isfinite(r) else -math.inf for r in rewards]
    ranks = rankdata(values, method="average")
    return torch.as_tensor(norm.ppf((ranks - 0.5) / len(values)), dtype=torch.float64)


def project_weights(v: torch.Tensor) -> torch.Tensor:
    """Exact orthogonal projection Π_B(v) onto B = {w ∈ R^N : Σ w_i = 1, (1/N) Σ w_i² ≤ 1}."""
    N = v.shape[-1]
    radius = math.sqrt(N - 1.0 / N)
    centered = v - v.mean(-1, keepdim=True)
    scale = (radius / centered.norm(dim=-1, keepdim=True).clamp_min(1e-12)).clamp_max(1.0)
    return 1.0 / N + centered * scale


def sample_weights(num: int, N: int, dtype: torch.dtype) -> torch.Tensor:
    """Samples points in B with uniform direction on the sphere and uniform radius in [0, √(N - 1/N)]."""
    radius = math.sqrt(N - 1.0 / N)
    direction = torch.randn(num, N, dtype=dtype)
    direction = direction - direction.mean(-1, keepdim=True)
    direction = direction / direction.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    radii = radius * torch.rand(num, 1, dtype=dtype)
    return 1.0 / N + radii * direction


class BayesianOptimizer:
    """BoTorch-backed exact SingleTaskGP optimizer on per-prompt Gaussian rank scores using Thompson Sampling.

    Operates directly on R^N, storing raw (weights, rewards) observations keyed by user prompt (including non-finite
    rewards). At proposal time, build_gp computes per-prompt Gaussian rank scores just-in-time and fits a single exact
    SingleTaskGP with outcome_transform=None, fixed RBF lengthscale ell, fixed observation noise std sigma (likelihood
    variance sigma²), and frozen constant mean 0. Each batch draws posterior paths via draw_matheron_paths and
    maximizes f^(b); a batch of one maximizes log NEI(w) instead.
    """

    def __init__(self, N: int, *, ell: float, sigma: float, num_candidates: int):
        if N < 2:
            raise ValueError("N must be at least 2")
        if ell <= 0:
            raise ValueError("ell must be positive")
        if sigma <= 0:
            raise ValueError("sigma must be positive")
        if num_candidates < 1:
            raise ValueError("num_candidates must be at least 1")
        self.N = N
        self.radius = math.sqrt(N - 1.0 / N)
        self.ell = ell
        self.sigma = sigma
        self.num_candidates = num_candidates
        self.observations: dict[str, tuple[torch.Tensor, list[float]]] = {}

    @property
    def num_observations(self) -> int:
        """Total number of retained raw observations across all prompts."""
        return sum(len(rewards) for _, rewards in self.observations.values())

    def __str__(self) -> str:
        return f"hist={self.num_observations} prompts={len(self.observations)} ell={self.ell:.3f} sigma={self.sigma:.3f}"

    def make_covar_module(self) -> RBFKernel:
        """Isotropic RBF kernel with fixed lengthscale ell."""
        covar_module = RBFKernel(lengthscale_constraint=GreaterThan(1e-6))
        covar_module.lengthscale = self.ell
        covar_module.raw_lengthscale.requires_grad_(False)
        return covar_module

    def observe(self, prompt: str, weights: torch.Tensor, rewards: list[float]):
        """Appends raw measured (weights, rewards) under prompt without normalizing or fitting."""
        batch_w = weights.to(torch.float64)
        batch_r = [float(reward) for reward in rewards]
        if prompt in self.observations:
            prev_w, prev_r = self.observations[prompt]
            self.observations[prompt] = (torch.cat([prev_w, batch_w], dim=0), prev_r + batch_r)
        else:
            self.observations[prompt] = (batch_w, batch_r)

    def keep_prompts(self, prompts: set[str]):
        """Retains only observations whose prompt key is in prompts."""
        self.observations = {prompt: obs for prompt, obs in self.observations.items() if prompt in prompts}

    def build_gp(self) -> tuple[torch.Tensor, torch.Tensor, SingleTaskGP]:
        """Normalizes raw rewards per prompt just-in-time and builds the exact reward-GP (fixed ell, sigma, mean 0)."""
        all_weights = []
        all_advantages = []
        for prompt_weights, prompt_rewards in self.observations.values():
            all_weights.append(prompt_weights)
            all_advantages.append(gaussian_rank_transform(prompt_rewards))

        obs_weights = torch.cat(all_weights, dim=0)
        obs_advantages = torch.cat(all_advantages, dim=0)

        likelihood = GaussianLikelihood(noise_constraint=GreaterThan(1e-6))
        likelihood.noise = self.sigma ** 2
        likelihood.raw_noise.requires_grad_(False)
        reward_gp = SingleTaskGP(
            obs_weights,
            obs_advantages[:, None],
            likelihood=likelihood,
            covar_module=self.make_covar_module(),
            outcome_transform=None,
        )
        reward_gp.mean_module.raw_constant.requires_grad_(False)
        reward_gp.eval()
        reward_gp.likelihood.eval()
        return obs_weights, obs_advantages, reward_gp

    def propose(self, size: int) -> torch.Tensor:
        """Selects a batch by Thompson Sampling, or the maximizer of log NEI(w) if size is 1."""
        if not self.observations:
            return sample_weights(size, self.N, torch.float64)

        obs_weights, obs_advantages, reward_gp = self.build_gp()
        n = len(obs_weights)

        # Local perturbations around top/observed points (scaled by ell) + global draws in B_N.
        n_local = self.num_candidates // 2
        n_global = self.num_candidates - n_local
        n_top = n_local // 2
        n_obs = n_local - n_top
        top_pool = obs_advantages.topk(min(n, 20)).indices
        obs_pool = torch.arange(n)
        local_scale = min(self.ell, self.radius)
        idx = torch.cat([
            top_pool[torch.randint(len(top_pool), (n_top,))],
            obs_pool[torch.randint(len(obs_pool), (n_obs,))],
        ])
        base = project_weights(obs_weights[idx])
        std = local_scale * (0.05 + 0.45 * torch.rand(n_local, 1, dtype=torch.float64))
        W_local = project_weights(base + std * torch.randn(n_local, self.N, dtype=torch.float64))
        W_cand = torch.cat([W_local, sample_weights(n_global, self.N, torch.float64)], dim=0)

        if size == 1:
            return self.propose_ei(reward_gp, obs_weights, W_cand)
        else:
            return self.propose_ts(reward_gp, W_cand, size)

    @torch.no_grad()
    def propose_ei(self, reward_gp: SingleTaskGP, obs_weights: torch.Tensor, W_cand: torch.Tensor) -> torch.Tensor:
        """Selects one candidate maximizing log NEI(w)."""
        log_nei = qLogNoisyExpectedImprovement(reward_gp, X_baseline=obs_weights, prune_baseline=True)
        score = log_nei(W_cand[:, None])
        return W_cand[score.argmax(dim=-1, keepdim=True)].clone()

    @torch.no_grad()
    def propose_ts(self, reward_gp: SingleTaskGP, W_cand: torch.Tensor, size: int) -> torch.Tensor:
        """Selects a batch of size candidates by Thompson Sampling."""
        f_samp = draw_matheron_paths(reward_gp, sample_shape=torch.Size([size]))(W_cand)
        return W_cand[f_samp.argmax(dim=-1)].clone()


class Trainer(BaseTrainer):

    def __init__(self, config):
        if config.in_contexts_selection not in ("global-best", "batch-best"):
            raise ValueError(f"Unknown in_contexts_selection={config.in_contexts_selection!r}; expected 'global-best' or 'batch-best'")
        if len(config.system_prompts) < 2 or config.B < 1 or config.K < 1 or config.E < 1 or config.max_steps < 1:
            raise ValueError("system_prompts must have at least 2 entries, and B, K, E and max_steps must be positive")
        super().__init__(config)

    async def group_generate_and_evaluate(
        self, prompts: list[str], weights: list[float], system_prompts: list[str],
    ) -> tuple[str, float]:
        """Returns a response from the weighted mixture of (system_prompt, prompt) pairs (greedy or sampled per
        config.greedy) and its reward."""
        response = await self.client.group_generate(prompts, weights, system_prompts=system_prompts, greedy=self.config.greedy)
        reward = await self.tasks_client.evaluate(response)
        return response, reward

    async def run_bo_step(
        self, l: int, bo: BayesianOptimizer, prompt: str, system_prompts: list[str],
    ) -> tuple[list[str], list[float]]:
        """Runs K BO updates of batch size B over (system_prompts, prompt), returning all M responses and rewards."""
        prompts = [prompt] * len(system_prompts)
        responses = []
        step_rewards = []
        for k in range(self.config.K):
            weights = bo.propose(self.config.B)
            batch, rewards = zip(*await asyncio.gather(
                *(self.group_generate_and_evaluate(prompts, w, system_prompts) for w in weights.tolist()),
            ))
            bo.observe(prompt, weights, list(rewards))
            for i, (w, reward) in enumerate(zip(weights, rewards, strict=True), k * self.config.B + 1):
                print(f"[step {l + 1} sample {i}] weights={w.tolist()} reward={reward}", flush=True)
            responses.extend(batch)
            step_rewards.extend(rewards)
        return responses, step_rewards

    def log_step(self, l: int, responses, rewards, prompts: list[str], bo: BayesianOptimizer):
        """Logs one step's rewards and responses to W&B and prints a summary line."""
        L, M = self.config.L, self.config.M
        objective_evaluations = (l + 1) * M
        rewards_tensor = torch.tensor(rewards, dtype=torch.float64)
        rewards_finite = rewards_tensor[rewards_tensor.isfinite()]
        batch_best = rewards_finite.max().item() if len(rewards_finite) else -math.inf
        extra = {"step": l, "bo-history": bo.num_observations, "bo-prompts": len(bo.observations)}
        self.log_rewards(objective_evaluations=objective_evaluations, rewards=rewards_tensor, extra=extra)
        self.log_responses(objective_evaluations=objective_evaluations, rewards=rewards_tensor, responses=responses, prompts=prompts)
        print(
            f"[step {l + 1:3d}/{L} | eval {objective_evaluations:5d}/{L * M}] "
            f"batch_best={batch_best:8.4f} best={self.log_best_so_far_rewards:8.4f} "
            f"finite={len(rewards_finite):3d}/{M} {bo}",
            flush=True,
        )

    async def run(self):
        """Runs config.L outer steps: task.prompt() without system prompts while dataset is empty, then BO over
        config.system_prompts paired with prompt_with_rewards selected by config.in_contexts_selection."""
        task, L, M, E = self.task, self.config.L, self.config.M, self.config.E
        system_prompts = list(self.config.system_prompts)
        bo = BayesianOptimizer(len(system_prompts), **self.config.bo)
        dataset: list[tuple[str, float]] = []
        recent_prompts: list[str] = []
        for l in range(L):
            if dataset:
                [in_contexts] = SCSTrainer.select_best_in_contexts(dataset, task, 1, E)
                prompt = task.prompt_with_rewards(
                    responses=[response for response, _ in in_contexts],
                    rewards=[reward for _, reward in in_contexts],
                )
                responses, rewards = await self.run_bo_step(l, bo, prompt, system_prompts)
                recent_prompts.append(prompt)
                recent_prompts = recent_prompts[-self.config.max_steps:]
                bo.keep_prompts(set(recent_prompts))
            else:
                prompt = task.prompt()
                responses, rewards = zip(*await asyncio.gather(*map(self.generate_and_evaluate, [prompt] * M)))
            batch_dataset = [
                (response, reward)
                for response, reward in zip(responses, rewards, strict=True)
                if math.isfinite(reward)
            ]
            if self.config.in_contexts_selection == "global-best":
                dataset.extend(batch_dataset)
            elif self.config.in_contexts_selection == "batch-best":
                dataset = batch_dataset or dataset
            self.log_step(l, responses, rewards, [prompt] * M, bo)

        wandb.finish()


if __name__ == "__main__":
    config_flags.DEFINE_config_file(
        "config",
        "config/bo.py",
        "Bayesian optimization of mixing weights w over config.system_prompts.",
    )
    FLAGS(sys.argv)
    trainer = Trainer(FLAGS.config)
    asyncio.run(trainer.run())

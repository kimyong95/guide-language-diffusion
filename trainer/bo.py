"""Searches for higher rewards by mixing config.system_prompts with Bayesian optimization.

Every one of config.L outer steps samples config.M responses: before any finite response has been seen, it samples
task.prompt() without system prompts (and without recording those samples in the BO GP); once a finite response has
been seen, it builds prompt_with_rewards from the top 1 to config.E valid responses with distinct contexts and rewards
via trainer.scs.Trainer.select_best_in_contexts—either across all previous outer steps (config.in_contexts_selection =
"global-best") or from the latest outer step with any finite response ("batch-best")—and pairs it with the
N = len(config.system_prompts) strategy system prompts. Over config.K inner BO updates of batch size config.B, it
optimizes mixing weights w directly on the probability simplex Δ = {w : Σ w_i = 1, w_i ≥ 0} using a single exact
BoTorch SingleTaskGP (fixed RBF lengthscale ell = √(2(N-1)/(N(N+1))), observation noise variance
sigma² · 2^(age / H), frozen constant mean 0, outcome_transform=None) fit on per-prompt standardized finite rewards
((r - mean) / std, returning zeros on ties <= 3 ULPs and dropping non-finite samples) and UCB (μ(w) + κ_l σ(w), beta = κ_l², using
UpperConfidenceBound for B = 1 and qUpperConfidenceBound for B > 1) optimized continuously on Δ via optimize_acqf
(SLSQP with simplex equality constraint, raw_samples, num_restarts), with κ_l annealed linearly from
config.bo.kappa_start to config.bo.kappa_end across the config.L outer steps. Finite observations (with outer step
index) are indexed by user prompt and normalized just-in-time at proposal time; the outer loop tracks recent_prompts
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
from botorch.acquisition.analytic import UpperConfidenceBound
from botorch.acquisition.monte_carlo import qUpperConfidenceBound
from botorch.models import SingleTaskGP
from botorch.optim import optimize_acqf
from botorch.utils.sampling import sample_simplex
from gpytorch.constraints import GreaterThan
from gpytorch.kernels import RBFKernel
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


def standardize_rewards(rewards: list[float]) -> torch.Tensor:
    """Standardizes finite rewards to zero mean and unit std, returning zeros on ties (<= 3 ULPs)."""
    values = torch.tensor(rewards, dtype=torch.float64)
    if len(values) <= 1:
        return torch.zeros_like(values)
    std = values.std()
    if std <= 3.0 * torch.finfo(values.dtype).eps * values.abs().max():
        return torch.zeros_like(values)
    return (values - values.mean()) / std


class BayesianOptimizer:
    """BoTorch-backed exact SingleTaskGP optimizer on per-prompt standardized finite rewards using UCB and optimize_acqf.

    Operates directly on the probability simplex Δ ⊂ R^N, dropping non-finite rewards and storing finite
    (weights, rewards, steps) observations keyed by user prompt. At proposal time, build_gp standardizes each prompt's
    finite rewards to zero mean and unit std just-in-time and fits a single exact SingleTaskGP with
    outcome_transform=None, fixed RBF lengthscale ell = √(2(N-1)/(N(N+1))) (RMS random-pair distance under
    Dirichlet(1)), observation noise variance sigma² · 2^(age / H) (or constant sigma² when H is None), and frozen
    constant mean 0. Proposals maximize μ(w) + κ_l σ(w) (beta = κ_l², analytic UpperConfidenceBound for size=1 and
    qUpperConfidenceBound for size>1) continuously on Δ via optimize_acqf (SLSQP), with κ_l annealed linearly from
    kappa_start to kappa_end.
    """

    def __init__(
        self,
        N: int,
        *,
        sigma: float,
        raw_samples: int = 1000,
        num_restarts: int = 10,
        H: float | None = 10.0,
        kappa_start: float = 2.0,
        kappa_end: float = 0.0,
    ):
        if N < 2:
            raise ValueError("N must be at least 2")
        if sigma <= 0:
            raise ValueError("sigma must be positive")
        if raw_samples < 1:
            raise ValueError("raw_samples must be at least 1")
        if num_restarts < 1:
            raise ValueError("num_restarts must be at least 1")
        if H is not None and H <= 0:
            raise ValueError("H must be positive or None")
        if kappa_start < 0 or kappa_end < 0:
            raise ValueError("kappa_start and kappa_end must be non-negative")
        self.N = N
        self.ell = math.sqrt(2.0 * (N - 1) / (N * (N + 1)))
        self.sigma = sigma
        self.raw_samples = raw_samples
        self.num_restarts = num_restarts
        self.H = H
        self.kappa_start = kappa_start
        self.kappa_end = kappa_end
        self.observations: dict[str, tuple[torch.Tensor, list[float], list[int]]] = {}

    def kappa(self, step: int, total_steps: int) -> float:
        """Linearly annealed UCB exploration coefficient κ_l at outer step index step."""
        progress = step / max(total_steps - 1, 1)
        return self.kappa_start + (self.kappa_end - self.kappa_start) * progress

    @property
    def num_observations(self) -> int:
        """Total number of retained raw observations across all prompts."""
        return sum(len(rewards) for _, rewards, _ in self.observations.values())

    def __str__(self) -> str:
        hl = "inf" if self.H is None else f"{self.H:g}"
        return f"hist={self.num_observations} prompts={len(self.observations)} ell={self.ell:.3f} sigma={self.sigma:.3f} H={hl}"

    def make_covar_module(self) -> RBFKernel:
        """Isotropic RBF kernel with fixed lengthscale ell."""
        covar_module = RBFKernel(lengthscale_constraint=GreaterThan(1e-6))
        covar_module.lengthscale = self.ell
        covar_module.raw_lengthscale.requires_grad_(False)
        return covar_module

    def observe(self, prompt: str, weights: torch.Tensor, rewards: list[float], step: int):
        """Appends finite (weights, rewards, step) under prompt, dropping non-finite samples."""
        finite_idx = [i for i, r in enumerate(rewards) if math.isfinite(r)]
        if not finite_idx:
            return
        batch_w = weights[finite_idx].to(torch.float64)
        batch_r = [float(rewards[i]) for i in finite_idx]
        batch_steps = [int(step)] * len(batch_r)
        if prompt in self.observations:
            prev_w, prev_r, prev_steps = self.observations[prompt]
            self.observations[prompt] = (
                torch.cat([prev_w, batch_w], dim=0), prev_r + batch_r, prev_steps + batch_steps,
            )
        else:
            self.observations[prompt] = (batch_w, batch_r, batch_steps)

    def keep_prompts(self, prompts: set[str]):
        """Retains only observations whose prompt key is in prompts."""
        self.observations = {prompt: obs for prompt, obs in self.observations.items() if prompt in prompts}

    def build_gp(self, current_step: int) -> tuple[torch.Tensor, torch.Tensor, SingleTaskGP]:
        """Standardizes finite rewards per prompt just-in-time and builds the exact reward-GP with noise decay."""
        all_weights = []
        all_advantages = []
        all_steps = []
        for prompt_weights, prompt_rewards, prompt_steps in self.observations.values():
            all_weights.append(prompt_weights)
            all_advantages.append(standardize_rewards(prompt_rewards))
            all_steps.extend(prompt_steps)

        obs_weights = torch.cat(all_weights, dim=0)
        obs_advantages = torch.cat(all_advantages, dim=0)
        base_var = self.sigma ** 2
        if self.H is None:
            obs_noise_var = torch.full((len(obs_weights),), base_var, dtype=torch.float64)
        else:
            obs_steps = torch.tensor(all_steps, dtype=torch.float64)
            age = (float(current_step) - obs_steps).clamp_min(0.0)
            obs_noise_var = (base_var * (2.0 ** (age / self.H))).clamp_max(1e6)

        reward_gp = SingleTaskGP(
            obs_weights,
            obs_advantages[:, None],
            train_Yvar=obs_noise_var[:, None],
            covar_module=self.make_covar_module(),
            outcome_transform=None,
        )
        reward_gp.mean_module.raw_constant.requires_grad_(False)
        reward_gp.eval()
        reward_gp.likelihood.eval()
        return obs_weights, obs_advantages, reward_gp

    def propose(self, size: int, step: int, kappa: float) -> torch.Tensor:
        """Selects a batch of size candidates maximizing UCB (beta = kappa^2) on Δ via optimize_acqf."""
        if not self.observations:
            return sample_simplex(self.N, size, dtype=torch.float64)

        _, _, reward_gp = self.build_gp(step)
        beta = kappa ** 2
        ucb = UpperConfidenceBound(reward_gp, beta=beta) if size == 1 else qUpperConfidenceBound(reward_gp, beta=beta)
        bounds = torch.stack([torch.zeros(self.N), torch.ones(self.N)]).to(torch.float64)
        equality_constraints = [(torch.arange(self.N), torch.ones(self.N, dtype=torch.float64), 1.0)]
        candidates, _ = optimize_acqf(
            ucb,
            bounds=bounds,
            q=size,
            num_restarts=self.num_restarts,
            raw_samples=self.raw_samples,
            equality_constraints=equality_constraints,
            sequential=size > 1,
        )
        return candidates.detach().clone()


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
        kappa = bo.kappa(l, self.config.L)
        for k in range(self.config.K):
            weights = bo.propose(self.config.B, l, kappa)
            batch, rewards = zip(*await asyncio.gather(
                *(self.group_generate_and_evaluate(prompts, w, system_prompts) for w in weights.tolist()),
            ))
            bo.observe(prompt, weights, list(rewards), l)
            for i, (w, reward) in enumerate(zip(weights, rewards, strict=True), k * self.config.B + 1):
                print(f"[step {l + 1} sample {i}] weights={w.tolist()} reward={reward}", flush=True)
            responses.extend(batch)
            step_rewards.extend(rewards)
        return responses, step_rewards

    def log_step(self, l: int, responses, rewards, prompts: list[str], bo: BayesianOptimizer):
        """Logs one step's rewards and responses to W&B and prints a summary line."""
        L, M = self.config.L, self.config.M
        objective_evaluations = (l + 1) * M
        kappa = bo.kappa(l, L)
        rewards_tensor = torch.tensor(rewards, dtype=torch.float64)
        rewards_finite = rewards_tensor[rewards_tensor.isfinite()]
        batch_best = rewards_finite.max().item() if len(rewards_finite) else -math.inf
        extra = {"step": l, "bo-history": bo.num_observations, "bo-prompts": len(bo.observations), "bo-kappa": kappa}
        self.log_rewards(objective_evaluations=objective_evaluations, rewards=rewards_tensor, extra=extra)
        self.log_responses(objective_evaluations=objective_evaluations, rewards=rewards_tensor, responses=responses, prompts=prompts)
        print(
            f"[step {l + 1:3d}/{L} | eval {objective_evaluations:5d}/{L * M}] "
            f"batch_best={batch_best:8.4f} best={self.log_best_so_far_rewards:8.4f} "
            f"finite={len(rewards_finite):3d}/{M} kappa={kappa:.2f} {bo}",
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

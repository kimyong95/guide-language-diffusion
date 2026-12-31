"""Searches for higher rewards by mixing config.system_prompts with Bayesian optimization.

Every one of config.L outer steps samples config.M responses: before any finite response has been seen, it samples
task.prompt() without system prompts (and without recording those samples in the BO GPs); once a finite response has
been seen, it builds prompt_with_rewards from the top 1 to config.E valid responses with distinct contexts and rewards
via trainer.scs.Trainer.select_best_in_contexts—either across all previous outer steps (config.in_contexts_selection =
"global-best") or from the latest outer step with any finite response ("batch-best")—and pairs it with the
N = len(config.system_prompts) strategy system prompts. Over config.K inner BO updates of batch size config.B, it
optimizes mixing weights w directly on the constraint ball B_N = {w : Σ w_i = 1, (1/N) Σ w_i² ≤ 1} using BoTorch's
SingleTaskGP (reward-GP with fixed RBF lengthscale ell and fixed standardized noise std sigma, no MLL training) and
SingleTaskVariationalGP with BernoulliLikelihood (probit validity-GP with fixed RBF lengthscale ell, variational ELBO),
Standardize(m=1) outcome normalization (routing lower outliers to invalid via MAD with MeanAD fallback), and
Soft-weighted Thompson Sampling via draw_matheron_paths (or log NEI + log P(valid | w) when config.B is 1).
Observations persist across outer steps in a FIFO window capped at config.bo.max_observations. Responses are sampled
under the SGLang client's default sampling parameters from the product of the N distributions weighted by w.

Run python trainer/bo.py --config config/bo.py with an SGLang server and a tasks server on Tailscale.
"""

import asyncio
import math
import sys

import torch
import torch.nn.functional as F
import wandb
from absl import flags
from botorch.acquisition.logei import qLogNoisyExpectedImprovement
from botorch.exceptions import ModelFittingError
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP, SingleTaskVariationalGP
from botorch.models.transforms.outcome import Standardize
from botorch.sampling.pathwise import draw_matheron_paths
from gpytorch.constraints import GreaterThan
from gpytorch.kernels import RBFKernel
from gpytorch.likelihoods import BernoulliLikelihood, GaussianLikelihood
from gpytorch.mlls import VariationalELBO
from ml_collections import config_flags

from trainer.base import BaseTrainer
from trainer.scs import Trainer as SCSTrainer

FLAGS = flags.FLAGS


def filter_outlier(rewards: list[float], threshold: float = -3.5) -> torch.Tensor:
    """Returns indices of finite lower-tail outliers using Modified Z-score (MAD with MeanAD fallback)."""
    r = torch.tensor(rewards, dtype=torch.float64)
    is_finite = r.isfinite()
    r_fin = r[is_finite]
    if len(r_fin) < 3:
        return torch.empty(0, dtype=torch.long)
    med = torch.quantile(r_fin, 0.5)
    abs_dev = (r_fin - med).abs()
    tol = 1e-12 * max(1.0, med.abs().item())
    mad = torch.quantile(abs_dev, 0.5)
    if mad > tol:
        scale = mad / 0.6745
    else:
        mean_ad = abs_dev.mean()
        if mean_ad <= tol:
            return torch.empty(0, dtype=torch.long)
        scale = math.sqrt(math.pi / 2.0) * mean_ad
    z_score = (r - med) / scale
    return torch.where(is_finite & (z_score < threshold))[0]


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


def fit_mll(mll: VariationalELBO):
    """Fits mll's GP, accepting an abnormal L-BFGS-B stop once all of BoTorch's attempts have failed."""
    try:
        fit_gpytorch_mll(mll)
    except ModelFittingError:
        fit_gpytorch_mll(mll, warning_handler=lambda warning: True)


class BayesianOptimizer:
    """BoTorch-backed independent reward-GP + probit validity-GP optimizer using Soft-weighted Thompson Sampling.

    Operates directly on R^N with a FIFO observation window capped at max_observations. Reward f is a SingleTaskGP
    fit on valid non-outlier observations with Standardize(m=1), fixed RBF lengthscale ell, and fixed standardized
    observation noise std sigma (likelihood variance sigma²); validity g is a SingleTaskVariationalGP with
    BernoulliLikelihood (probit) and the same fixed RBF lengthscale ell, fit on all observations (treating non-finite
    rewards and lower outliers from filter_outlier as invalid). Each batch draws posterior paths via
    draw_matheron_paths and maximizes log softplus((f^(b) - y_best) / y_std) + log Φ(g^(b)); a batch of one maximizes
    log NEI(w) + log P(valid | w) instead.
    """

    def __init__(self, N: int, *, ell: float, sigma: float, max_observations: int, num_candidates: int):
        if N < 2:
            raise ValueError("N must be at least 2")
        if ell <= 0:
            raise ValueError("ell must be positive")
        if sigma <= 0:
            raise ValueError("sigma must be positive")
        if max_observations < 1:
            raise ValueError("max_observations must be at least 1")
        if num_candidates < 1:
            raise ValueError("num_candidates must be at least 1")
        self.N = N
        self.radius = math.sqrt(N - 1.0 / N)
        self.ell = ell
        self.sigma = sigma
        self.max_observations = max_observations
        self.num_candidates = num_candidates
        self.obs_weights = torch.empty(0, N, dtype=torch.float64)
        self.obs_rewards: list[float] = []
        self.fit()

    def __str__(self) -> str:
        return f"hist={len(self.obs_rewards)} ell={self.ell:.3f} sigma={self.sigma:.3f}"

    def make_covar_module(self) -> RBFKernel:
        """Isotropic RBF kernel with fixed lengthscale ell."""
        covar_module = RBFKernel(lengthscale_constraint=GreaterThan(1e-6))
        covar_module.lengthscale = self.ell
        covar_module.raw_lengthscale.requires_grad_(False)
        return covar_module

    def observe(self, batch_w: torch.Tensor, rewards: list[float]):
        """Records a batch of measured rewards in a FIFO window capped at max_observations and refits both GPs."""
        self.obs_weights = torch.cat([self.obs_weights, batch_w.to(torch.float64)], dim=0)[-self.max_observations:]
        self.obs_rewards.extend(float(reward) for reward in rewards)
        self.obs_rewards = self.obs_rewards[-self.max_observations:]
        self.fit()

    def fit(self):
        """Updates reward-GP (fixed ell, sigma) and fits validity-GP (fixed ell, variational ELBO)."""
        n = len(self.obs_rewards)
        if n == 0:
            self.valid_idx = torch.empty(0, dtype=torch.long)
            self.valid_rewards = torch.empty(0, dtype=torch.float64)
            self.reward_gp = None
            self.validity_gp = None
            return

        is_valid = torch.tensor([math.isfinite(r) for r in self.obs_rewards], dtype=torch.bool)
        is_valid[filter_outlier(self.obs_rewards)] = False
        self.valid_idx = torch.where(is_valid)[0]

        # Reward-GP on valid non-outlier observations only (hyperparameters fixed, no MLL fit needed).
        if len(self.valid_idx) > 0:
            self.valid_rewards = torch.tensor([self.obs_rewards[i] for i in self.valid_idx.tolist()], dtype=torch.float64)
            likelihood = GaussianLikelihood(noise_constraint=GreaterThan(1e-6))
            likelihood.noise = self.sigma ** 2
            likelihood.raw_noise.requires_grad_(False)
            reward_gp = SingleTaskGP(
                self.obs_weights[self.valid_idx],
                self.valid_rewards[:, None],
                likelihood=likelihood,
                covar_module=self.make_covar_module(),
                outcome_transform=Standardize(m=1),
            )
            reward_gp.mean_module.raw_constant.requires_grad_(False)
            reward_gp.eval()
            reward_gp.likelihood.eval()
            self.reward_gp = reward_gp
        else:
            self.valid_rewards = torch.empty(0, dtype=torch.float64)
            self.reward_gp = None

        # Validity-GP (probit Bernoulli likelihood) on all observations.
        validity_gp = SingleTaskVariationalGP(
            self.obs_weights,
            is_valid.to(torch.float64)[:, None],
            likelihood=BernoulliLikelihood(),
            covar_module=self.make_covar_module(),
            inducing_points=min(n, 128),
            learn_inducing_points=False,
        )
        fit_mll(VariationalELBO(validity_gp.likelihood, validity_gp.model, num_data=n))
        validity_gp.eval()
        self.validity_gp = validity_gp

    def propose(self, size: int) -> torch.Tensor:
        """Selects a batch by Soft-weighted Thompson Sampling, or the maximizer of log NEI + log P(valid | w) if size is 1."""
        n = len(self.obs_rewards)
        n_v = len(self.valid_idx)
        if n == 0:
            return sample_weights(size, self.N, torch.float64)

        # Local perturbations around top/observed points (scaled by ell) + global draws in B_N.
        n_local = self.num_candidates // 2
        n_global = self.num_candidates - n_local
        n_top = n_local // 2
        n_obs = n_local - n_top
        if n_v > 0:
            top_pool = self.valid_idx[self.valid_rewards.topk(min(n_v, 20)).indices]
            obs_pool = self.valid_idx
        else:
            top_pool = torch.arange(n)
            obs_pool = torch.arange(n)
        local_scale = min(self.ell, self.radius)
        idx = torch.cat([
            top_pool[torch.randint(len(top_pool), (n_top,))],
            obs_pool[torch.randint(len(obs_pool), (n_obs,))],
        ])
        base = project_weights(self.obs_weights[idx])
        std = local_scale * (0.05 + 0.45 * torch.rand(n_local, 1, dtype=torch.float64))
        W_local = project_weights(base + std * torch.randn(n_local, self.N, dtype=torch.float64))
        W_cand = torch.cat([W_local, sample_weights(n_global, self.N, torch.float64)], dim=0)

        if size == 1:
            return self.propose_ei(W_cand)
        else:
            return self.propose_ts(W_cand, size)

    @torch.no_grad()
    def propose_ei(self, W_cand: torch.Tensor) -> torch.Tensor:
        """Selects one candidate maximizing log NEI(w) + log P(valid | w).

        NEI(w) = E[max(f(w) - max_i f(w_i), 0)] over the reward-GP's posterior of f at w and the valid observations w_i,
        and P(valid | w) = Φ(μ_g / √(1 + σ_g²)).
        """
        g = self.validity_gp.posterior(W_cand)
        score = torch.special.log_ndtr(g.mean / (1.0 + g.variance).sqrt()).squeeze(-1)
        if self.reward_gp is not None:
            log_nei = qLogNoisyExpectedImprovement(self.reward_gp, X_baseline=self.obs_weights[self.valid_idx], prune_baseline=True)
            score = score + log_nei(W_cand[:, None])
        return W_cand[score.argmax(dim=-1, keepdim=True)].clone()

    @torch.no_grad()
    def propose_ts(self, W_cand: torch.Tensor, size: int) -> torch.Tensor:
        """Selects a batch of size candidates by Soft-weighted Thompson Sampling."""
        g_samp = draw_matheron_paths(self.validity_gp, sample_shape=torch.Size([size]))(W_cand)
        if self.reward_gp is None:
            return W_cand[g_samp.argmax(dim=-1)].clone()
        f_samp = draw_matheron_paths(self.reward_gp, sample_shape=torch.Size([size]))(W_cand)

        # Soft-weighted TS: maximize log softplus((f^(b) - y_best) / y_std) + log Φ(g^(b)).
        y_best = self.valid_rewards.max()
        y_std = self.reward_gp.outcome_transform.stdvs.item()
        delta = (f_samp - y_best) / y_std
        log_gain = torch.where(delta > -30.0, F.softplus(delta.clamp_min(-30.0)).log(), delta)
        score = log_gain + torch.special.log_ndtr(g_samp)
        return W_cand[score.argmax(dim=-1)].clone()


class Trainer(BaseTrainer):

    def __init__(self, config):
        if config.in_contexts_selection not in ("global-best", "batch-best"):
            raise ValueError(f"Unknown in_contexts_selection={config.in_contexts_selection!r}; expected 'global-best' or 'batch-best'")
        if len(config.system_prompts) < 2 or config.B < 1 or config.K < 1 or config.E < 1:
            raise ValueError("system_prompts must have at least 2 entries, and B, K and E must be positive")
        super().__init__(config)

    async def group_generate_and_evaluate(
        self, prompts: list[str], weights: list[float], system_prompts: list[str],
    ) -> tuple[str, float]:
        """Returns a response sampled from the weighted mixture of (system_prompt, prompt) pairs and its reward."""
        response = await self.client.group_generate(prompts, weights, system_prompts=system_prompts)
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
            bo.observe(weights, list(rewards))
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
        extra = {"step": l, "bo-history": len(bo.obs_rewards)}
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
        for l in range(L):
            if dataset:
                [in_contexts] = SCSTrainer.select_best_in_contexts(dataset, task, 1, E)
                prompt = task.prompt_with_rewards(
                    responses=[response for response, _ in in_contexts],
                    rewards=[reward for _, reward in in_contexts],
                )
                responses, rewards = await self.run_bo_step(l, bo, prompt, system_prompts)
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

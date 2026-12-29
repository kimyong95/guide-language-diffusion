"""Searches for higher rewards by mixing the prompts of the latest steps.

Runs two sequential stages:
1. Best-of-n stage: starting with an empty pool, each step samples config.M = config.B * config.K responses under the
   client's default sampling params—using the task's base prompt before any finite response has been seen, otherwise
   repeating the prompt built from the dataset's top 1 to config.E valid examples with distinct contexts and rewards,
   keeping the previous finite dataset when a step has no finite responses—or loads each step's logged responses and
   rewards from config.continue_from_run when set, and enrolls each new distinct prompt in recent_prompts until
   len(recent_prompts) == config.N (without recording those stochastic samples in the BO GPs), then sorts recent_prompts
   ascending by best reward.
2. BO stage: for the remaining steps up to config.L, each outer step implements bo.md over recent_prompts: it hot-swaps
   prompts while retaining overlapping observations in a union weight space, runs config.K BO updates of batch size
   config.B optimizing mixing weights w directly on the constraint ball B = {w : Σ w_i = 1, (1/N) Σ w_i² ≤ 1} using
   BoTorch's SingleTaskGP (reward-GP, exact MLL) and SingleTaskVariationalGP with BernoulliLikelihood (probit
   validity-GP, variational ELBO) sharing isotropic RBF kernels with BoTorch's dimension-scaled LogNormal lengthscale
   prior, Standardize(m=1) outcome normalization (routing lower outliers to invalid via MAD with MeanAD fallback), and
   Soft-weighted Thompson Sampling via draw_matheron_paths, or log NEI + log P(valid | w) maximization when config.B is
   1 (drawing random weights on B for the first BO batch), greedily decoding each batch (temperature = 0.0, no
   penalties) from the product of the prompts' distributions weighted by w, and enrolls a new distinct prompt (evicting
   the lowest-reward/oldest) only when its best example's reward strictly improves over the current pool's max.

Run python trainer/bo.py --config config/bo.py with an SGLang server and a tasks server on Tailscale.
"""

import asyncio
import json
import math
import sys
import tempfile

import torch
import torch.nn.functional as F
import wandb
from absl import flags
from botorch.acquisition.logei import qLogNoisyExpectedImprovement
from botorch.exceptions import ModelFittingError
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP, SingleTaskVariationalGP
from botorch.models.transforms.outcome import Standardize
from botorch.models.utils.gpytorch_modules import get_gaussian_likelihood_with_lognormal_prior
from botorch.sampling.pathwise import draw_matheron_paths
from gpytorch.constraints import GreaterThan
from gpytorch.kernels import RBFKernel
from gpytorch.likelihoods import BernoulliLikelihood
from gpytorch.mlls import ExactMarginalLogLikelihood, VariationalELBO
from gpytorch.priors import LogNormalPrior
from ml_collections import config_flags

from trainer.base import BaseTrainer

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


def fit_mll(mll: ExactMarginalLogLikelihood | VariationalELBO):
    """Fits mll's GP, accepting an abnormal L-BFGS-B stop once all of BoTorch's attempts have failed."""
    try:
        fit_gpytorch_mll(mll)
    except ModelFittingError:
        fit_gpytorch_mll(mll, warning_handler=lambda warning: True)


class BayesianOptimizer:
    """BoTorch-backed independent reward-GP + probit validity-GP optimizer using Soft-weighted Thompson Sampling.

    Retained observations are stored by prompt identity so overlapping prompts carry information forward across
    hot-swaps in a union weight space. Reward f is a SingleTaskGP fit on valid non-outlier observations with
    Standardize(m=1) and BoTorch's LogNormal(-4, 1) noise prior; validity g is a SingleTaskVariationalGP with
    BernoulliLikelihood (probit) fit on all observations (treating non-finite rewards and lower outliers from
    filter_outlier as invalid). Both share isotropic RBF kernels with BoTorch's dimension-scaled LogNormal lengthscale
    prior mapped to the ball B_N. Each batch draws posterior paths via draw_matheron_paths and maximizes
    log softplus((f^(b) - y_best) / y_std) + log Φ(g^(b)); a batch of one maximizes log NEI(w) + log P(valid | w), with
    BoTorch's qLogNoisyExpectedImprovement, instead.
    """

    def __init__(self, N: int, num_candidates: int):
        if N < 2:
            raise ValueError("N must be at least 2")
        if num_candidates < 1:
            raise ValueError("num_candidates must be at least 1")
        self.N = N
        self.radius = math.sqrt(N - 1.0 / N)
        self.num_candidates = num_candidates
        self.active_prompts: list[str] = []
        self.obs_weights: list[dict[str, float]] = []
        self.obs_rewards: list[float] = []
        self.fit()

    def __str__(self) -> str:
        stats = f"hist={len(self.obs_rewards)}"
        if self.reward_gp is not None:
            stats += f" ell={self.reward_gp.covar_module.lengthscale.item():.3f} noise={self.reward_gp.likelihood.noise.item():.4f}"
        return stats

    def make_covar_module(self) -> RBFKernel:
        """Isotropic RBF with BoTorch's dim-scaled LogNormal prior mapped from [0, 1]^(N-1) to B_N (diameter 2R)."""
        diameter = 2.0 * self.radius
        prior = LogNormalPrior(loc=math.sqrt(2.0) + math.log(diameter), scale=math.sqrt(3.0))
        min_lengthscale = 2.5e-2 * (diameter / math.sqrt(self.N - 1))
        return RBFKernel(
            ard_num_dims=None,
            lengthscale_prior=prior,
            lengthscale_constraint=GreaterThan(min_lengthscale, transform=None, initial_value=prior.mode),
        )

    def set_prompts(self, prompts: list[str]):
        """Hot-swaps the active prompt set (N distinct prompts), pruning zero-overlap observations and refitting both GPs."""
        if len(prompts) != self.N or len(set(prompts)) != self.N:
            raise ValueError(f"Expected {self.N} distinct prompts")
        if prompts == self.active_prompts:
            return
        self.active_prompts = list(prompts)
        active_set = set(self.active_prompts)
        kept = [
            (w_dict, reward)
            for w_dict, reward in zip(self.obs_weights, self.obs_rewards, strict=True)
            if any(prompt in active_set for prompt in w_dict)
        ]
        self.obs_weights = [w_dict for w_dict, _ in kept]
        self.obs_rewards = [reward for _, reward in kept]
        self.fit()

    def observe(self, batch_w: torch.Tensor, rewards: list[float]):
        """Records a batch of measured rewards for the active prompts and refits both GPs."""
        for w, reward in zip(batch_w, rewards, strict=True):
            self.obs_weights.append({prompt: float(val) for prompt, val in zip(self.active_prompts, w.tolist(), strict=True) if val != 0.0})
            self.obs_rewards.append(float(reward))
        self.fit()

    def fit(self):
        """Rebuilds union-space design matrix and fits BoTorch's reward-GP (MAP MLL) and validity-GP (ELBO)."""
        n = len(self.obs_rewards)
        if n == 0:
            self.W_union = torch.empty(0, self.N, dtype=torch.float64)
            self.valid_idx = torch.empty(0, dtype=torch.long)
            self.valid_rewards = torch.empty(0, dtype=torch.float64)
            self.reward_gp = None
            self.validity_gp = None
            return

        # Active prompts occupy the first N columns so active candidates embed by zero-padding.
        prompt_to_col = {prompt: idx for idx, prompt in enumerate(self.active_prompts)}
        for w_dict in self.obs_weights:
            for prompt in w_dict:
                prompt_to_col.setdefault(prompt, len(prompt_to_col))
        W_union = torch.zeros(n, len(prompt_to_col), dtype=torch.float64)
        for i, w_dict in enumerate(self.obs_weights):
            for prompt, val in w_dict.items():
                W_union[i, prompt_to_col[prompt]] = val
        self.W_union = W_union

        is_valid = torch.tensor([math.isfinite(r) for r in self.obs_rewards], dtype=torch.bool)
        is_valid[filter_outlier(self.obs_rewards)] = False
        self.valid_idx = torch.where(is_valid)[0]

        # Reward-GP on valid non-outlier observations only.
        if len(self.valid_idx) > 0:
            self.valid_rewards = torch.tensor([self.obs_rewards[i] for i in self.valid_idx.tolist()], dtype=torch.float64)
            reward_gp = SingleTaskGP(
                W_union[self.valid_idx],
                self.valid_rewards[:, None],
                likelihood=get_gaussian_likelihood_with_lognormal_prior(),
                covar_module=self.make_covar_module(),
                outcome_transform=Standardize(m=1),
            )
            fit_mll(ExactMarginalLogLikelihood(reward_gp.likelihood, reward_gp))
            self.reward_gp = reward_gp
        else:
            self.valid_rewards = torch.empty(0, dtype=torch.float64)
            self.reward_gp = None

        # Validity-GP (probit Bernoulli likelihood) on all observations.
        validity_gp = SingleTaskVariationalGP(
            W_union,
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

        # Local perturbations around top/observed points (scaled by learned lengthscale) + global draws in B_N.
        n_local = self.num_candidates // 2
        n_global = self.num_candidates - n_local
        n_top = n_local // 2
        n_obs = n_local - n_top
        if n_v > 0:
            top_pool = self.valid_idx[self.valid_rewards.topk(min(n_v, 20)).indices]
            obs_pool = self.valid_idx
            local_scale = min(self.reward_gp.covar_module.lengthscale.item(), self.radius)
        else:
            top_pool = torch.arange(n)
            obs_pool = torch.arange(n)
            local_scale = min(self.validity_gp.model.covar_module.lengthscale.item(), self.radius)
        idx = torch.cat([
            top_pool[torch.randint(len(top_pool), (n_top,))],
            obs_pool[torch.randint(len(obs_pool), (n_obs,))],
        ])
        base = project_weights(self.W_union[idx, :self.N])
        std = local_scale * (0.05 + 0.45 * torch.rand(n_local, 1, dtype=torch.float64))
        W_local = project_weights(base + std * torch.randn(n_local, self.N, dtype=torch.float64))
        W_cand = torch.cat([W_local, sample_weights(n_global, self.N, torch.float64)], dim=0)

        X_cand = torch.zeros(len(W_cand), self.W_union.shape[1], dtype=torch.float64)
        X_cand[:, :self.N] = W_cand

        if size == 1:
            return self.propose_ei(W_cand, X_cand)
        else:
            return self.propose_ts(W_cand, X_cand, size)

    @torch.no_grad()
    def propose_ei(self, W_cand: torch.Tensor, X_cand: torch.Tensor) -> torch.Tensor:
        """Selects one candidate maximizing log NEI(w) + log P(valid | w).

        NEI(w) = E[max(f(w) - max_i f(w_i), 0)] over the reward-GP's posterior of f at w and the valid observations w_i,
        and P(valid | w) = Φ(μ_g / √(1 + σ_g²)).
        """
        g = self.validity_gp.posterior(X_cand)
        score = torch.special.log_ndtr(g.mean / (1.0 + g.variance).sqrt()).squeeze(-1)
        if self.reward_gp is not None:
            log_nei = qLogNoisyExpectedImprovement(self.reward_gp, X_baseline=self.W_union[self.valid_idx], prune_baseline=True)
            score = score + log_nei(X_cand[:, None])
        return W_cand[score.argmax(dim=-1, keepdim=True)].clone()

    @torch.no_grad()
    def propose_ts(self, W_cand: torch.Tensor, X_cand: torch.Tensor, size: int) -> torch.Tensor:
        """Selects a batch of size candidates by Soft-weighted Thompson Sampling."""
        g_samp = draw_matheron_paths(self.validity_gp, sample_shape=torch.Size([size]))(X_cand)
        if self.reward_gp is None:
            return W_cand[g_samp.argmax(dim=-1)].clone()
        f_samp = draw_matheron_paths(self.reward_gp, sample_shape=torch.Size([size]))(X_cand)

        # Soft-weighted TS: maximize log softplus((f^(b) - y_best) / y_std) + log Φ(g^(b)).
        y_best = self.valid_rewards.max()
        y_std = self.reward_gp.outcome_transform.stdvs.item()
        delta = (f_samp - y_best) / y_std
        log_gain = torch.where(delta > -30.0, F.softplus(delta.clamp_min(-30.0)).log(), delta)
        score = log_gain + torch.special.log_ndtr(g_samp)
        return W_cand[score.argmax(dim=-1)].clone()


class Trainer(BaseTrainer):

    def __init__(self, config):
        if config.N < 2 or config.B < 1 or config.K < 1 or config.E < 1:
            raise ValueError("N must be at least 2, and B, K and E must be positive")
        super().__init__(config)

    def select_in_contexts(self, dataset: list[tuple[str, float]]) -> list[tuple[str, float]]:
        """Selects up to E responses with independently unique contexts and rewards."""
        selected = []
        contexts, rewards = set(), set()
        for response, reward in sorted(dataset, key=lambda item: item[1], reverse=True):
            if len(selected) >= self.config.E:
                break
            if reward in rewards:
                continue
            context = self.task.extract_in_context(response)
            if context is None or context in contexts:
                continue
            selected.append((response, reward))
            contexts.add(context)
            rewards.add(reward)
        return selected

    async def group_generate_and_evaluate(self, prompts: list[str], weights: list[float]) -> tuple[str, float]:
        """Returns the greedy response to the prompts mixed by the weights and its reward."""
        sampling_params = {"temperature": 0.0, "presence_penalty": 0.0, "repetition_penalty": 1.0}
        response = await self.client.group_generate(prompts, weights, sampling_params=sampling_params)
        reward = await self.tasks_client.evaluate(response)
        return response, reward

    async def run_best_of_n_step(self, dataset: list[tuple[str, float]]) -> tuple[list[str], tuple[str, ...], tuple[float, ...]]:
        """Runs one best-of-n warmup step using dataset's top <= E valid examples, or the base prompt if none."""
        task, M = self.task, self.config.M
        if dataset:
            examples = self.select_in_contexts(dataset)
            prompts = [task.prompt_with_rewards(responses=[r for r, _ in examples], rewards=[v for _, v in examples])] * M
        else:
            prompts = [task.prompt()] * M
        responses, rewards = zip(*await asyncio.gather(*map(self.generate_and_evaluate, prompts)))
        return prompts, responses, rewards

    def load_best_of_n_step(self, l: int) -> tuple[list[str], tuple[str, ...], tuple[float, ...]]:
        """Loads step l's logged prompts, responses, and rewards from config.continue_from_run."""
        run_id = self.config.continue_from_run
        artifact = wandb.Api().artifact(f"{wandb.run.entity}/{wandb.run.project}/run-{run_id}-incr-responses:v{l}")
        prefix = "None-" if l == 0 else f"{l}-"
        [entry] = [f for f in artifact.files() if f.name.startswith(prefix)]
        with tempfile.TemporaryDirectory() as tmp_dir, entry.download(root=tmp_dir) as fp:
            rows = sorted(json.load(fp)["data"], key=lambda row: row[0])
        _, prompts, responses, rewards, _ = zip(*rows)
        rewards = tuple(-math.inf if r is None else float(r) for r in rewards)
        return list(prompts), responses, rewards

    async def run_bo_step(self, l: int, bo: BayesianOptimizer, prompts: list[str]) -> tuple[list[str], list[float]]:
        """Hot-swaps prompts if changed, then runs K BO updates of batch size B before returning all M results.

        Args:
            l: int, the outer step
            bo: persistent BayesianOptimizer carrying overlapping observations forward
            prompts: the N active prompts

        Returns:
            the M responses and their rewards for this step
        """
        bo.set_prompts(prompts)
        responses = []
        step_rewards = []
        for k in range(self.config.K):
            weights = bo.propose(self.config.B)
            batch, rewards = zip(*await asyncio.gather(*(self.group_generate_and_evaluate(prompts, w) for w in weights.tolist())))
            bo.observe(weights, rewards)
            for i, (w, reward) in enumerate(zip(weights, rewards, strict=True), k * self.config.B + 1):
                print(f"[step {l + 1} sample {i}] weights={w.tolist()} reward={reward}", flush=True)
            responses.extend(batch)
            step_rewards.extend(rewards)
        return responses, step_rewards

    def log_step(self, l: int, responses, rewards, prompts: list[str | None], bo: BayesianOptimizer):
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
        """Runs a best-of-n stage (loaded from config.continue_from_run when set) until N distinct prompts are collected
        in recent_prompts, followed by the BO stage mixing recent_prompts across the remaining steps."""
        task, L, M, N = self.task, self.config.L, self.config.M, self.config.N
        bo = BayesianOptimizer(N, **self.config.bo)

        # 1. Best-of-N stage: collect N distinct prompts into recent_prompts.
        recent_prompts: dict[str, float] = {}
        dataset: list[tuple[str, float]] = []
        l = 0
        while len(recent_prompts) < N and l < L:
            if self.config.continue_from_run:
                prompts, responses, rewards = self.load_best_of_n_step(l)
            else:
                prompts, responses, rewards = await self.run_best_of_n_step(dataset)
            step_dataset = [(response, reward) for response, reward in zip(responses, rewards) if math.isfinite(reward)]
            dataset = step_dataset or dataset
            examples = self.select_in_contexts(step_dataset)
            if examples:
                prompt = task.prompt_with_rewards(responses=[response for response, _ in examples],rewards=[reward for _, reward in examples],)
                if prompt not in recent_prompts:
                    recent_prompts[prompt] = examples[0][1]
            self.log_step(l, responses, rewards, prompts, bo)
            l += 1
        recent_prompts = dict(sorted(recent_prompts.items(), key=lambda item: item[1]))

        # 2. BO stage: optimize mixing weights over recent_prompts, hot-swapping on strict improvements.
        for l in range(l, L):
            responses, rewards = await self.run_bo_step(l, bo, list(recent_prompts))
            step_dataset = [(response, reward) for response, reward in zip(responses, rewards) if math.isfinite(reward)]
            examples = self.select_in_contexts(step_dataset)
            if examples and examples[0][1] > max(recent_prompts.values()):
                prompt = task.prompt_with_rewards(
                    responses=[response for response, _ in examples],
                    rewards=[reward for _, reward in examples],
                )
                if prompt not in recent_prompts:
                    recent_prompts[prompt] = examples[0][1]
                    recent_prompts = dict(sorted(recent_prompts.items(), key=lambda item: item[1])[-N:])
            self.log_step(l, responses, rewards, [None] * M, bo)

        wandb.finish()


if __name__ == "__main__":
    config_flags.DEFINE_config_file(
        "config",
        "config/bo.py",
        "Bayesian optimization of mixing weights w over the most recent prompts with distinct best rewards.",
    )
    FLAGS(sys.argv)
    trainer = Trainer(FLAGS.config)
    asyncio.run(trainer.run())

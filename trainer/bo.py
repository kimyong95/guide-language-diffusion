"""Searches config.task.name's responses toward a higher reward with a best-of-n outer structure whose sampling step
switches from i.i.d. conditioned sampling to sequential Bayesian optimization after config.L_init steps.

The dataset holds the responses of finite reward from the latest step that produced any, empty at first.
- For l < config.L_init (spending config.L_init * config.M evaluations): identical to best-of-n, sampling config.M
  responses in one generate call under RAW_SAMPLING_PARAMS from task.prompt() when dataset is empty, or from
  task.prompt_with_rewards of the top config.E distinct responses in dataset.
- For l >= config.L_init: builds n = min(config.N, num_distinct // config.E) fixed prompt distributions from dataset
  sorted descending by reward (prompt i takes ranks i*E .. (i+1)*E - 1), and runs config.M sequential BO steps
  generating one greedy candidate (config.temperature = 0) per step from the product Π_i p_i^{w_i}.
  The GP models the reward over normalized weights w(β) on {Σ w_i = 1, (1/n) Σ w_i^2 = 1} with prior mean aligned to
  the n prompt-best rewards r_prior; unconstrained β ∈ R^n is optimized via β ↦ w(β) to maximize numerically stable
  LogEI (ξ = 0). At every BO step, both r_prior and valid observations are re-normalized jointly using the mean and std
  of (r_prior ∪ y_valid). No echo filter is applied; non-finite rewards condition GP variance only.

Usage: CUDA_VISIBLE_DEVICES=2,3 PYTHONPATH=. python trainer/bo.py --config config/bo.py
"""

import math
import sys
import time

import scipy.optimize
import torch
import wandb
from absl import flags
from ml_collections import config_flags

from trainer.base import BaseTrainer

FLAGS = flags.FLAGS
RAW_SAMPLING_PARAMS = {
    "temperature": 1.0,
    "top_p": 1.0,
    "top_k": -1,
    "min_p": 0.0,
    "presence_penalty": 0.0,
    "frequency_penalty": 0.0,
    "repetition_penalty": 1.0,
}


def kernel(X1: torch.Tensor, X2: torch.Tensor, length_scale: float) -> torch.Tensor:
    """Unit-variance RBF kernel between rows of X1 and X2."""
    return torch.exp(-torch.cdist(X1, X2).square() / (2.0 * length_scale ** 2))


def cholesky(A: torch.Tensor) -> torch.Tensor:
    """Lower Cholesky factor of symmetric PSD matrix A with minimal diagonal jitter."""
    eye = torch.eye(len(A), dtype=A.dtype)
    for jitter in [0.0, 1e-8, 1e-6, 1e-4, 1e-2, 1e-1]:
        L, info = torch.linalg.cholesky_ex(A + jitter * eye)
        if info == 0:
            return L
    raise torch.linalg.LinAlgError("matrix is not positive semi-definite")


def beta_to_weights(B: torch.Tensor) -> torch.Tensor:
    """Maps unconstrained β ∈ R^n (or (B_size, n)) to constrained product weights w* ∈ {Σ w_i = 1, (1/n) Σ w_i^2 = 1}:
        w*_i = 1/n + sqrt(n - 1/n) * (β_i - mean(β)) / ||β - mean(β)||_2.
    """
    n = B.shape[-1]
    U = B - B.mean(dim=-1, keepdim=True)
    norm = U.norm(dim=-1, keepdim=True)
    scale = math.sqrt(n - 1.0 / n)
    w = 1.0 / n + scale * U / norm.clamp(min=1e-12)
    uniform = torch.full_like(B, 1.0 / n)
    return torch.where(norm > 1e-12, w, uniform)


def log_ei_from_z(z: torch.Tensor) -> torch.Tensor:
    """Computes log(z Φ(z) + φ(z)) stably and differentiably for all z ∈ (-∞, ∞)."""
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    log_sqrt2pi = 0.5 * math.log(2.0 * math.pi)

    z_hi = z.clamp(min=-11.0)
    phi = torch.exp(-0.5 * z_hi.square() - log_sqrt2pi)
    Phi = 0.5 * torch.special.erfc(-z_hi * inv_sqrt2)
    log_h_hi = torch.log((z_hi * Phi + phi).clamp(min=1e-300))

    t = (-z).clamp(min=9.0)
    t2 = t.square()
    asym = (1.0 - 3.0 / t2 + 15.0 / (t2 * t2)).clamp(min=1e-12)
    log_h_lo = -0.5 * t2 - log_sqrt2pi - 2.0 * torch.log(t) + torch.log(asym)
    return torch.where(z > -10.0, log_h_hi, log_h_lo)


def normalize_union_rewards(
    r_prior: torch.Tensor,
    y_valid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Standardizes r_prior and y_valid jointly using the mean and std of (r_prior ∪ y_valid)."""
    all_rewards = torch.cat([r_prior, y_valid]) if len(y_valid) else r_prior
    mean = all_rewards.mean()
    std = all_rewards.std(unbiased=False)
    if float(std.item()) <= 1e-12:
        fallback = torch.linspace(1.0, -1.0, len(r_prior), dtype=torch.float64)
        r_prior_tilde = (fallback - fallback.mean()) / fallback.std(unbiased=False)
        return r_prior_tilde, torch.zeros_like(y_valid)
    return (r_prior - mean) / std, (y_valid - mean) / std


class Posterior:
    """GP posterior over normalized product weights w ∈ R^n on {Σ w_i = 1, (1/n) Σ w_i^2 = 1}.

    Prior mean aligns linearly with the union-normalized prompt-best rewards r_prior_tilde:
        m_0(w) = mean(r_prior_tilde) + prior_scale * ((w - 1/n) · (r_prior_tilde - mean(r_prior_tilde))) / sqrt(n^2 - 1)
               = mean(r_prior_tilde) + prior_scale * std(r_prior_tilde) * cos(w - 1/n, r_prior_tilde - mean(r_prior_tilde)).
    Mean conditions on valid (finite) observations; variance conditions on all observations (valid and failed).
    """

    def __init__(
        self,
        r_prior_tilde: torch.Tensor,
        W_valid: torch.Tensor,
        y_valid_tilde: torch.Tensor,
        W_all: torch.Tensor,
        length_scale: float,
        noise_variance: float,
        prior_scale: float,
    ):
        self.n = len(r_prior_tilde)
        self.r_prior_tilde = r_prior_tilde
        self.r_prior_mean = r_prior_tilde.mean()
        self.r_prior_centered = r_prior_tilde - self.r_prior_mean
        self.W_valid = W_valid
        self.W_all = W_all
        self.length_scale = length_scale
        self.prior_scale = prior_scale
        self.H_all = len(W_all)
        self.H_valid = len(W_valid)

        if self.H_all > 0:
            K_all = kernel(W_all, W_all, length_scale) + noise_variance * torch.eye(self.H_all, dtype=torch.float64)
            self.L_all = cholesky(K_all)

        if self.H_valid > 0:
            residual = y_valid_tilde - self.prior_mean(W_valid)
            K_valid = kernel(W_valid, W_valid, length_scale) + noise_variance * torch.eye(self.H_valid, dtype=torch.float64)
            L_valid = cholesky(K_valid)
            self.alpha = torch.cholesky_solve(residual[:, None], L_valid)[:, 0]
            self.y_best_tilde = float(y_valid_tilde.max().item())
        else:
            self.y_best_tilde = float(r_prior_tilde.max().item())

    def prior_mean(self, W: torch.Tensor) -> torch.Tensor:
        """Prior mean m_0(w) at each row of W (B_size, n)."""
        if self.prior_scale == 0.0:
            return torch.full((len(W),), float(self.r_prior_mean.item()), dtype=torch.float64)
        U_w = W - 1.0 / self.n
        return self.r_prior_mean + self.prior_scale * (U_w @ self.r_prior_centered) / math.sqrt(self.n ** 2 - 1.0)

    def predict(self, W: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Posterior (mean, std) at each row of W (B_size, n)."""
        m0 = self.prior_mean(W)
        if self.H_all == 0:
            return m0, torch.ones(len(W), dtype=torch.float64)
        mean = m0 + kernel(W, self.W_valid, self.length_scale) @ self.alpha if self.H_valid > 0 else m0
        V = torch.linalg.solve_triangular(self.L_all, kernel(self.W_all, W, self.length_scale), upper=False)
        std = (1.0 - V.square().sum(0)).clamp(min=1e-12).sqrt()
        return mean, std

    def log_ei(self, W: torch.Tensor) -> torch.Tensor:
        """Numerically stable LogEI (ξ = 0) at each row of W (B_size, n)."""
        mean, std = self.predict(W)
        z = (mean - self.y_best_tilde) / std
        return torch.log(std) + log_ei_from_z(z)


def maximize_log_ei(
    posterior: Posterior,
    r_prior_tilde: torch.Tensor,
    num_candidates: int,
    num_starts: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Maximizes LogEI (ξ = 0) over unconstrained β ∈ R^n mapped through w(β) = beta_to_weights(β).

    Returns:
        beta_best: (n) float64
        w_best: (n) float64
    """
    n = len(r_prior_tilde)
    eye = torch.eye(n, dtype=torch.float64)
    B_cand = torch.cat([
        torch.randn(num_candidates, n, dtype=torch.float64),
        r_prior_tilde[None],
        -r_prior_tilde[None],
        eye,
        -eye,
    ])
    W_cand = beta_to_weights(B_cand)

    with torch.no_grad():
        top_idx = posterior.log_ei(W_cand).topk(min(num_starts, len(B_cand))).indices
        # Start L-BFGS-B from zero-mean unit-scale coordinates for clean conditioning.
        starts = W_cand[top_idx] - 1.0 / n

    def objective(beta_np):
        beta = torch.tensor(beta_np, dtype=torch.float64, requires_grad=True)
        w = beta_to_weights(beta[None])
        neg_acq = -posterior.log_ei(w)[0]
        (grad,) = torch.autograd.grad(neg_acq, beta)
        return neg_acq.item(), grad.numpy()

    refined_betas = [starts[0]]
    for b0 in starts:
        res = scipy.optimize.minimize(objective, b0.numpy(), method="L-BFGS-B", jac=True, options={"maxiter": 30})
        refined_betas.append(torch.tensor(res.x, dtype=torch.float64))

    B_refined = torch.stack(refined_betas)
    W_refined = beta_to_weights(B_refined)
    with torch.no_grad():
        best_idx = int(posterior.log_ei(W_refined).argmax().item())
    return B_refined[best_idx], W_refined[best_idx]


class Trainer(BaseTrainer):

    def __init__(self, config):
        super().__init__(config)
        self.weight_table = wandb.Table(
            columns=["l", "m", "beta", "w", "prior-rewards", "reward", "objective-evaluations"],
            log_mode="INCREMENTAL",
        )

    def setup_pipeline(self, **kwargs):
        """BaseTrainer's pipeline, sampling under RAW_SAMPLING_PARAMS by default (overridden to config.temperature in BO)."""
        super().setup_pipeline(**kwargs)
        self.pipeline.sampling_params = RAW_SAMPLING_PARAMS

    def ranked_distinct(self, dataset: list[tuple[str, float]]) -> list[tuple[str, float]]:
        """Distinct stripped responses in dataset sorted highest-reward first, keeping each response's highest reward."""
        ranked: dict[str, tuple[str, float]] = {}
        for response, reward in sorted(dataset, key=lambda item: item[1], reverse=True):
            key = response.strip()
            if key:
                ranked.setdefault(key, (response, reward))
        return list(ranked.values())

    def select_in_contexts(self, dataset: list[tuple[str, float]]) -> list[tuple[str, float]]:
        """Best-of-n in-context examples: top config.E distinct responses from dataset, highest reward first."""
        return self.ranked_distinct(dataset)[:self.config.E]

    def build_pool(self, dataset: list[tuple[str, float]]) -> list[list[tuple[str, float]]]:
        """Builds n = min(config.N, num_distinct // config.E) disjoint prompt groups of config.E examples from dataset."""
        ranked_items = self.ranked_distinct(dataset)
        E = self.config.E
        n_dist = min(self.config.N, len(ranked_items) // E)
        return [ranked_items[i * E : (i + 1) * E] for i in range(n_dist)]

    def run_best_of_n_step(
        self,
        l: int,
        dataset: list[tuple[str, float]],
    ) -> tuple[list[tuple[str, float]], list[str], torch.Tensor]:
        """Executes one best-of-n step: M i.i.d. samples under RAW_SAMPLING_PARAMS."""
        task, M = self.task, self.config.M
        if dataset:
            in_contexts = self.select_in_contexts(dataset)
            prompt = task.prompt_with_rewards([r for r, _ in in_contexts], [y for _, y in in_contexts])
            prompts = [prompt] * M
        else:
            prompts = [task.prompt()] * M

        responses = self.pipeline.generate(prompts, sampling_params=RAW_SAMPLING_PARAMS)
        rewards = torch.tensor(task.evaluate(responses), dtype=torch.float64)
        next_dataset = [(r, y) for r, y in zip(responses, rewards.tolist()) if math.isfinite(y)] or dataset

        objective_evaluations = (l + 1) * M
        self.log_rewards(
            objective_evaluations=objective_evaluations,
            rewards=rewards,
            extra={"step": l, "mode": "best-of-n"},
        )
        self.log_responses(
            objective_evaluations=objective_evaluations,
            rewards=rewards,
            responses=responses,
            prompts=prompts,
        )
        return next_dataset, responses, rewards

    def run_bo_step(
        self,
        l: int,
        pool: list[list[tuple[str, float]]],
        dataset: list[tuple[str, float]],
    ) -> tuple[list[tuple[str, float]], list[str], torch.Tensor]:
        """Executes one BO step over a fixed pool of n prompt distributions: M sequential greedy candidates."""
        task, M, cfg = self.task, self.config.M, self.config.bo
        n_dist = len(pool)
        length_scale = cfg.length_scale if cfg.length_scale > 0 else math.sqrt(n_dist)
        prompts = [
            task.prompt_with_rewards([r for r, _ in group], [y for _, y in group])
            for group in pool
        ]
        prior_rewards = [group[0][1] for group in pool]
        r_prior = torch.tensor(prior_rewards, dtype=torch.float64)

        W_history = torch.zeros(0, n_dist, dtype=torch.float64)
        y_history = torch.zeros(0, dtype=torch.float64)
        step_responses: list[str] = []
        step_rewards: list[float] = []
        bo_sampling_params = {"temperature": self.config.temperature}

        for m in range(M):
            valid = y_history.isfinite()
            W_valid = W_history[valid]
            y_valid = y_history[valid]
            r_prior_tilde, y_valid_tilde = normalize_union_rewards(r_prior, y_valid)

            if m == 0:
                beta_next = r_prior_tilde.clone()
                w_next = beta_to_weights(beta_next[None])[0]
            else:
                posterior = Posterior(
                    r_prior_tilde=r_prior_tilde,
                    W_valid=W_valid,
                    y_valid_tilde=y_valid_tilde,
                    W_all=W_history,
                    length_scale=length_scale,
                    noise_variance=cfg.noise_variance,
                    prior_scale=cfg.prior_scale,
                )
                beta_next, w_next = maximize_log_ei(posterior, r_prior_tilde, cfg.num_candidates, cfg.num_starts)

            response = self.pipeline.group_generate(
                [prompts],
                [w_next.tolist()],
                mode="product",
                all_sampling_params=[bo_sampling_params],
            )[0]
            reward = float(task.evaluate([response])[0])

            W_history = torch.cat([W_history, w_next[None]], dim=0)
            y_history = torch.cat([y_history, torch.tensor([reward], dtype=torch.float64)], dim=0)
            step_responses.append(response)
            step_rewards.append(reward)

            objective_evaluations_m = l * M + m + 1
            self.weight_table.add_data(
                l, m, beta_next.tolist(), w_next.tolist(), prior_rewards, reward, objective_evaluations_m
            )

        rewards = torch.tensor(step_rewards, dtype=torch.float64)
        next_dataset = [(r, y) for r, y in zip(step_responses, step_rewards) if math.isfinite(y)] or dataset

        objective_evaluations = (l + 1) * M
        extra = {
            "step": l,
            "mode": "bo",
            "n-distributions": n_dist,
            "pool-reward-best": prior_rewards[0],
            "pool-reward-worst": prior_rewards[-1],
        }
        self.log_rewards(objective_evaluations=objective_evaluations, rewards=rewards, extra=extra)
        self.log_responses(
            objective_evaluations=objective_evaluations,
            rewards=rewards,
            responses=step_responses,
            prompts=[None] * M,
            extra={"weights": self.weight_table},
        )
        return next_dataset, step_responses, rewards

    def run(self):
        """Runs config.L steps: best-of-n for l < config.L_init, then sequential greedy BO over fixed pools."""
        L, L_init, M = self.config.L, self.config.L_init, self.config.M
        dataset: list[tuple[str, float]] = []
        t_start = time.time()

        for l in range(L):
            if l < L_init:
                dataset, _, rewards = self.run_best_of_n_step(l, dataset)
                mode = "best-of-n"
                n_dist = 1 if dataset else 0
            else:
                pool = self.build_pool(dataset)
                if len(pool) < 2:
                    # Fewer than 2 prompts available from latest dataset; fall back to a best-of-n step.
                    dataset, _, rewards = self.run_best_of_n_step(l, dataset)
                    mode = "best-of-n(fallback)"
                    n_dist = len(pool)
                else:
                    dataset, _, rewards = self.run_bo_step(l, pool, dataset)
                    mode = "bo"
                    n_dist = len(pool)

            objective_evaluations = (l + 1) * M
            finite = rewards[rewards.isfinite()]
            batch_best = float(finite.max().item()) if len(finite) else -math.inf
            elapsed = time.time() - t_start
            print(
                f"[step {l + 1:3d}/{L} | eval {objective_evaluations:5d}/{L * M} | {mode:10s} | n={n_dist}] "
                f"batch_best={batch_best:8.4f} best={self.log_best_so_far_rewards:8.4f} "
                f"finite={len(finite):3d}/{M} ({elapsed:.1f}s, {elapsed / objective_evaluations:.2f}s/eval)",
                flush=True,
            )

        wandb.finish()


if __name__ == "__main__":
    config_flags.DEFINE_config_file(
        "config",
        "config/bo.py",
        "Best-of-n warmup followed by sequential greedy Bayesian optimization over fixed prompt distributions.",
    )
    FLAGS(sys.argv)
    trainer = Trainer(FLAGS.config)
    trainer.run()

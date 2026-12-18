"""Searches config.task.name's responses toward a higher reward with a best-of-n outer structure whose sampling step
switches from i.i.d. conditioned sampling to sequential greedy Bayesian optimization after config.L_init steps.

- For l < config.L_init (or whenever fewer than 2 prompts can be built from dataset): identical to best-of-n, sampling
  config.M responses in one generate call under RAW_SAMPLING_PARAMS.
- Otherwise: builds n = min(config.N, num_distinct // config.E) fixed ranked prompts of config.E examples from dataset,
  and runs config.M sequential greedy BO steps (1 candidate per step) over prompt-level β ∈ R^n mapped to product
  weights w*(β). Rewards are normalized using the prompt-best prior's (mean, std), clipping worst outliers and invalid
  (-inf) responses to z = -3.0 without clipping positive breakthroughs.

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


class BayesianOptimizer:
    """GP Bayesian optimizer maximizing LogEI (ξ = 0) over the sphere {x ∈ R^d : Σ x_i = 0, ||x||_2 = sqrt(d)}.

    Prior mean is linear in x: m_0(x) = prior_scale * (x · prior) / d.
    """

    @staticmethod
    def rbf_kernel(X1: torch.Tensor, X2: torch.Tensor, length_scale: float) -> torch.Tensor:
        return torch.exp(-torch.cdist(X1, X2).square() / (2.0 * length_scale ** 2))

    @staticmethod
    def cholesky(A: torch.Tensor) -> torch.Tensor:
        eye = torch.eye(len(A), dtype=A.dtype)
        for jitter in (0.0, 1e-8, 1e-6, 1e-4, 1e-2, 1e-1):
            L, info = torch.linalg.cholesky_ex(A + jitter * eye)
            if info == 0:
                return L
        raise torch.linalg.LinAlgError("matrix is not positive semi-definite")

    @classmethod
    def cholesky_append(cls, L: torch.Tensor, K_old_new: torch.Tensor, K_new_new: torch.Tensor) -> torch.Tensor:
        if len(L) == 0:
            return cls.cholesky(K_new_new)
        L_21 = torch.linalg.solve_triangular(L, K_old_new, upper=False).T
        S = K_new_new - L_21 @ L_21.T
        L_22 = cls.cholesky(0.5 * (S + S.T))
        zeros = torch.zeros(len(L), len(L_22), dtype=L.dtype)
        return torch.cat([torch.cat([L, zeros], dim=1), torch.cat([L_21, L_22], dim=1)], dim=0)

    @staticmethod
    def project_sphere(X: torch.Tensor) -> torch.Tensor:
        """Projects rows of X onto {x ∈ R^d : Σ x_i = 0, ||x||_2 = sqrt(d)}."""
        U = X - X.mean(dim=-1, keepdim=True)
        return math.sqrt(X.shape[-1]) * U / U.norm(dim=-1, keepdim=True).clamp(min=1e-12)

    @staticmethod
    def log_ei_from_z(z: torch.Tensor) -> torch.Tensor:
        """Numerically stable, differentiable log(z Φ(z) + φ(z)) for all z ∈ (-∞, ∞)."""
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

    def __init__(
        self,
        dim: int,
        length_scale: float | None = None,
        noise_variance: float = 0.0,
        prior_scale: float = 1.0,
        num_candidates: int = 2000,
        num_starts: int = 10,
    ):
        self.d = dim
        self.length_scale = length_scale if (length_scale and length_scale > 0) else math.sqrt(dim)
        self.noise_variance = noise_variance
        self.prior_scale = prior_scale
        self.num_candidates = num_candidates
        self.num_starts = num_starts
        self.reset()

    def reset(self, prior: torch.Tensor | None = None):
        """Clears all observations (X, Y) and sets the linear prior vector."""
        self.prior = torch.zeros(self.d, dtype=torch.float64) if prior is None else prior.to(dtype=torch.float64)
        self.X = torch.zeros(0, self.d, dtype=torch.float64)
        self.Y = torch.zeros(0, dtype=torch.float64)
        self.L = torch.zeros(0, 0, dtype=torch.float64)

    def observe(self, x: torch.Tensor, y: float):
        """Records one finite observation (x, y)."""
        x_row = x.to(dtype=torch.float64)[None]
        K_old_new = self.rbf_kernel(self.X, x_row, self.length_scale) if len(self.X) else torch.zeros(0, 1, dtype=torch.float64)
        K_new_new = torch.tensor([[1.0 + self.noise_variance]], dtype=torch.float64)
        self.L = self.cholesky_append(self.L, K_old_new, K_new_new)
        self.X = torch.cat([self.X, x_row], dim=0)
        self.Y = torch.cat([self.Y, torch.tensor([y], dtype=torch.float64)], dim=0)

    def prior_mean(self, X: torch.Tensor) -> torch.Tensor:
        if self.prior_scale == 0.0:
            return torch.zeros(len(X), dtype=torch.float64)
        return self.prior_scale * (X @ self.prior) / self.d

    def predict(self, X: torch.Tensor, alpha: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        K_x = self.rbf_kernel(self.X, X, self.length_scale)
        mean = self.prior_mean(X) + K_x.T @ alpha
        V = torch.linalg.solve_triangular(self.L, K_x, upper=False)
        std = (1.0 - V.square().sum(0)).clamp(min=1e-12).sqrt()
        return mean, std

    def log_ei(self, X: torch.Tensor, alpha: torch.Tensor, y_best: float) -> torch.Tensor:
        mean, std = self.predict(X, alpha)
        return torch.log(std) + self.log_ei_from_z((mean - y_best) / std)

    def propose(self) -> torch.Tensor:
        """Returns the single candidate x* ∈ R^d maximizing LogEI (ξ = 0)."""
        if len(self.X) == 0:
            if self.prior.norm().item() > 1e-12:
                return self.project_sphere(self.prior[None])[0]
            return self.project_sphere(torch.randn(1, self.d, dtype=torch.float64))[0]

        residual = self.Y - self.prior_mean(self.X)
        alpha = torch.cholesky_solve(residual[:, None], self.L)[:, 0]
        y_best = float(self.Y.max().item())

        eye = torch.eye(self.d, dtype=torch.float64)
        X_cand = self.project_sphere(torch.cat([
            torch.randn(self.num_candidates, self.d, dtype=torch.float64),
            self.prior[None], -self.prior[None], eye, -eye,
        ]))

        with torch.no_grad():
            starts = X_cand[self.log_ei(X_cand, alpha, y_best).topk(min(self.num_starts, len(X_cand))).indices]

        def objective(u_np):
            u = torch.tensor(u_np, dtype=torch.float64, requires_grad=True)
            neg_acq = -self.log_ei(self.project_sphere(u[None]), alpha, y_best)[0]
            (grad,) = torch.autograd.grad(neg_acq, u)
            return neg_acq.item(), grad.numpy()

        refined = [starts[0]]
        for x0 in starts:
            res = scipy.optimize.minimize(objective, x0.numpy(), method="L-BFGS-B", jac=True, options={"maxiter": 30})
            refined.append(torch.tensor(res.x, dtype=torch.float64))

        X_refined = self.project_sphere(torch.stack(refined))
        with torch.no_grad():
            return X_refined[self.log_ei(X_refined, alpha, y_best).argmax()]


def normalize_prior(rewards: list[float]) -> tuple[torch.Tensor, float, float]:
    """Returns (r_tilde, mean, std) for the n prompt-best rewards, with ||r_tilde||_2 = sqrt(n)."""
    r = torch.tensor(rewards, dtype=torch.float64)
    mean, std = float(r.mean().item()), float(r.std(unbiased=False).item())
    if std <= 1e-12:
        fallback = torch.linspace(1.0, -1.0, len(rewards), dtype=torch.float64)
        return (fallback - fallback.mean()) / fallback.std(unbiased=False), mean, 1.0
    return (r - mean) / std, mean, std


def beta_to_weights(beta: torch.Tensor) -> torch.Tensor:
    """Closed-form product weights w* ∈ R^n on {Σ w_i = 1, (1/n) Σ w_i^2 = 1}."""
    n = len(beta)
    U = beta - beta.mean()
    norm = U.norm()
    if norm <= 1e-12:
        return torch.full((n,), 1.0 / n, dtype=torch.float64)
    return 1.0 / n + math.sqrt(n - 1.0 / n) * U / norm


class Trainer(BaseTrainer):

    def __init__(self, config):
        super().__init__(config)
        self.weight_table = wandb.Table(
            columns=["l", "m", "beta", "w", "prior-rewards", "reward", "objective-evaluations"],
            log_mode="INCREMENTAL",
        )

    def setup_pipeline(self, **kwargs):
        super().setup_pipeline(**kwargs)
        self.pipeline.sampling_params = RAW_SAMPLING_PARAMS

    def ranked_distinct(self, dataset: list[tuple[str, float]]) -> list[tuple[str, float]]:
        ranked: dict[str, tuple[str, float]] = {}
        for response, reward in sorted(dataset, key=lambda item: item[1], reverse=True):
            key = response.strip()
            if key:
                ranked.setdefault(key, (response, reward))
        return list(ranked.values())

    def build_pool(self, dataset: list[tuple[str, float]]) -> list[list[tuple[str, float]]]:
        """Builds n = min(config.N, num_distinct // config.E) ranked prompt groups of config.E examples."""
        ranked_items = self.ranked_distinct(dataset)
        E = self.config.E
        n_dist = min(self.config.N, len(ranked_items) // E)
        return [ranked_items[i * E : (i + 1) * E] for i in range(n_dist)]

    def run_best_of_n_step(self, l: int, dataset: list[tuple[str, float]]) -> tuple[list[tuple[str, float]], torch.Tensor]:
        """Executes one best-of-n step: M i.i.d. samples under RAW_SAMPLING_PARAMS."""
        task, M = self.task, self.config.M
        if dataset:
            in_contexts = self.ranked_distinct(dataset)[: self.config.E]
            prompt = task.prompt_with_rewards([r for r, _ in in_contexts], [y for _, y in in_contexts])
            prompts = [prompt] * M
        else:
            prompts = [task.prompt()] * M

        responses = self.pipeline.generate(prompts, sampling_params=RAW_SAMPLING_PARAMS)
        rewards = torch.tensor(task.evaluate(responses), dtype=torch.float64)
        next_dataset = [(r, y) for r, y in zip(responses, rewards.tolist()) if math.isfinite(y)] or dataset

        objective_evaluations = (l + 1) * M
        self.log_rewards(objective_evaluations=objective_evaluations, rewards=rewards, extra={"step": l, "mode": "best-of-n"})
        self.log_responses(objective_evaluations=objective_evaluations, rewards=rewards, responses=responses, prompts=prompts)
        return next_dataset, rewards

    def run_bo_step(
        self,
        l: int,
        pool: list[list[tuple[str, float]]],
        dataset: list[tuple[str, float]],
    ) -> tuple[list[tuple[str, float]], torch.Tensor]:
        """Executes one BO step over a fixed pool of n prompt distributions: M sequential greedy candidates."""
        task, M, cfg = self.task, self.config.M, self.config.bo
        prompts = [task.prompt_with_rewards([r for r, _ in g], [y for _, y in g]) for g in pool]
        prior_rewards = [g[0][1] for g in pool]
        r_tilde, prior_mean, prior_std = normalize_prior(prior_rewards)

        bo = BayesianOptimizer(
            dim=len(pool),
            length_scale=cfg.length_scale,
            noise_variance=cfg.noise_variance,
            prior_scale=cfg.prior_scale,
            num_candidates=cfg.num_candidates,
            num_starts=cfg.num_starts,
        )
        bo.reset(prior=r_tilde)

        step_responses: list[str] = []
        step_rewards: list[float] = []
        bo_sp = {"temperature": self.config.temperature}

        for m in range(M):
            beta = bo.propose()
            w = beta_to_weights(beta)
            response = self.pipeline.group_generate([prompts], [w.tolist()], mode="product", all_sampling_params=[bo_sp])[0]
            reward = float(task.evaluate([response])[0])
            y = max(-3.0, (reward - prior_mean) / prior_std) if math.isfinite(reward) else -3.0

            bo.observe(beta, y)
            step_responses.append(response)
            step_rewards.append(reward)
            self.weight_table.add_data(l, m, beta.tolist(), w.tolist(), prior_rewards, reward, l * M + m + 1)

        rewards = torch.tensor(step_rewards, dtype=torch.float64)
        next_dataset = [(r, y) for r, y in zip(step_responses, step_rewards) if math.isfinite(y)] or dataset

        objective_evaluations = (l + 1) * M
        extra = {
            "step": l,
            "mode": "bo",
            "n-distributions": len(pool),
            "pool-reward-best": prior_rewards[0],
            "pool-reward-worst": prior_rewards[-1],
        }
        self.log_rewards(objective_evaluations=objective_evaluations, rewards=rewards, extra=extra)
        self.log_responses(objective_evaluations=objective_evaluations, rewards=rewards, responses=step_responses, prompts=[None] * M, extra={"weights": self.weight_table})
        return next_dataset, rewards

    def run(self):
        L, L_init, M = self.config.L, self.config.L_init, self.config.M
        dataset: list[tuple[str, float]] = []
        t_start = time.time()

        for l in range(L):
            pool = self.build_pool(dataset)
            if l < L_init or len(pool) < 2:
                dataset, rewards = self.run_best_of_n_step(l, dataset)
                mode = "best-of-n"
            else:
                dataset, rewards = self.run_bo_step(l, pool, dataset)
                mode = "bo"

            objective_evaluations = (l + 1) * M
            finite = rewards[rewards.isfinite()]
            batch_best = float(finite.max().item()) if len(finite) else -math.inf
            elapsed = time.time() - t_start
            print(
                f"[step {l + 1:3d}/{L} | eval {objective_evaluations:5d}/{L * M} | {mode:9s} | n={len(pool)}] "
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

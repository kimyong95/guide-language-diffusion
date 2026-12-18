"""Single-loop sequential Bayesian optimization over prompt-level tilting parameters β ∈ R^N (guide.md).

First seeds N * E distinct finite responses via task.prompt() (counted in init_objective_evaluations), then runs L
steps of 1 evaluation each. Whenever a better sample changes the top-(N * E) pool, the optimizer resets with the new
standardized prompt-best prior. Observed rewards are normalized by the prior's (mean, std) with lower outlier clipping
at z >= -3.0 (no upper clip).

Usage: python trainer/bo-sequential-beta.py --config config/bo-sequential-beta.py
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
    """Returns (r_tilde, mean, std) for the N prompt-best rewards, with ||r_tilde||_2 = sqrt(N)."""
    r = torch.tensor(rewards, dtype=torch.float64)
    mean, std = float(r.mean().item()), float(r.std(unbiased=False).item())
    if std <= 1e-12:
        fallback = torch.linspace(1.0, -1.0, len(rewards), dtype=torch.float64)
        return (fallback - fallback.mean()) / fallback.std(unbiased=False), mean, 1.0
    return (r - mean) / std, mean, std


def beta_to_weights(beta: torch.Tensor) -> torch.Tensor:
    """Closed-form product weights w* ∈ R^N on {Σ w_i = 1, (1/N) Σ w_i^2 = 1}."""
    N = len(beta)
    U = beta - beta.mean()
    norm = U.norm()
    if norm <= 1e-12:
        return torch.full((N,), 1.0 / N, dtype=torch.float64)
    return 1.0 / N + math.sqrt(N - 1.0 / N) * U / norm


class Trainer(BaseTrainer):

    def __init__(self, config):
        if config.N < 2:
            raise ValueError(f"config.N ({config.N}) must be >= 2.")
        super().__init__(config)
        self.weight_table = wandb.Table(
            columns=["step", "beta", "w", "raw-reward", "bo-reward", "is-echo", "objective-evaluations"],
            log_mode="INCREMENTAL",
        )

    def setup_pipeline(self, **kwargs):
        super().setup_pipeline(**kwargs)
        if not self.config.use_default_sampling_params:
            self.pipeline.sampling_params = {**RAW_SAMPLING_PARAMS, "temperature": self.config.temperature}

    def update_ranked(self, responses: list[str], rewards: list[float]):
        for response, reward in zip(responses, rewards):
            key = response.strip()
            if key and math.isfinite(reward) and reward > self.ranked.get(key, (None, -math.inf))[1]:
                self.ranked[key] = (response, reward)

    def build_prompts(self) -> tuple[list[str], list[float], set[str], tuple]:
        """Builds N ranked prompts of E examples each from the top-(N * E) archive responses."""
        N, E = self.config.N, self.config.E
        top_items = sorted(self.ranked.values(), key=lambda item: item[1], reverse=True)[: N * E]
        groups = [top_items[i * E : (i + 1) * E] for i in range(N)]
        prompts = [self.task.prompt_with_rewards([r for r, _ in g], [y for _, y in g]) for g in groups]
        prior_rewards = [g[0][1] for g in groups]
        parents = {r.strip() for r, _ in top_items}
        signature = tuple((r.strip(), y) for r, y in top_items)
        return prompts, prior_rewards, parents, signature

    def run(self):
        task, N, E, cfg = self.task, self.config.N, self.config.E, self.config.bo
        bo = BayesianOptimizer(
            dim=N,
            length_scale=cfg.length_scale,
            noise_variance=cfg.noise_variance,
            prior_scale=cfg.prior_scale,
            num_candidates=cfg.num_candidates,
            num_starts=cfg.num_starts,
        )

        self.ranked: dict[str, tuple[str, float]] = {}
        init_objective_evaluations = 0
        seed_sp = None if self.config.use_default_sampling_params else RAW_SAMPLING_PARAMS
        t_start = time.time()

        # Seed N * E distinct finite responses before entering the BO loop.
        while len(self.ranked) < N * E:
            need = N * E - len(self.ranked)
            seed_prompts = [task.prompt()] * need
            responses = self.pipeline.generate(seed_prompts, sampling_params=seed_sp)
            raw_rewards = [float(r) for r in task.evaluate(responses)]
            self.update_ranked(responses, raw_rewards)
            init_objective_evaluations += need

            for idx, (resp, rew, p) in enumerate(zip(responses, raw_rewards, seed_prompts)):
                self.response_table.add_data(idx, p, resp, rew, init_objective_evaluations)
            self.log_rewards(
                objective_evaluations=init_objective_evaluations,
                rewards=torch.tensor(raw_rewards, dtype=torch.float64),
                extra={"unique-responses": len(self.ranked)},
            )
            print(
                f"[init | eval {init_objective_evaluations:4d}] uniq={len(self.ranked)}/{N * E} "
                f"best={self.log_best_so_far_rewards:8.4f} ({time.time() - t_start:.1f}s)",
                flush=True,
            )

        active_signature = None
        echo_count = 0

        for step in range(self.config.L):
            objective_evaluations = init_objective_evaluations + step + 1
            prompts, prior_rewards, parents, signature = self.build_prompts()
            if signature != active_signature:
                active_signature = signature
                r_tilde, prior_mean, prior_std = normalize_prior(prior_rewards)
                bo.reset(prior=r_tilde)

            beta = bo.propose()
            w = beta_to_weights(beta)
            response = self.pipeline.group_generate([prompts], [w.tolist()], mode="product")[0]
            raw_reward = float(task.evaluate([response])[0])

            key = response.strip()
            is_echo = (not key) or (key in parents)
            echo_count += int(is_echo)
            bo_reward = -math.inf if is_echo else raw_reward
            y = max(-3.0, (bo_reward - prior_mean) / prior_std) if math.isfinite(bo_reward) else -3.0

            bo.observe(beta, y)
            self.update_ranked([response], [raw_reward])

            self.response_table.add_data(0, None, response, raw_reward, objective_evaluations)
            self.weight_table.add_data(step, beta.tolist(), w.tolist(), raw_reward, bo_reward, is_echo, objective_evaluations)
            self.log_rewards(
                objective_evaluations=objective_evaluations,
                rewards=torch.tensor([raw_reward], dtype=torch.float64),
                extra={
                    "step": step,
                    "unique-responses": len(self.ranked),
                    "echo-ratio": echo_count / (step + 1),
                    "pool-reward-best": prior_rewards[0],
                    "pool-reward-worst": prior_rewards[-1],
                    "gp-size": len(bo.X),
                },
            )
            if (step + 1) % self.config.log_table_every == 0 or (step + 1) == self.config.L:
                wandb.log({"objective-evaluations": objective_evaluations, "responses": self.response_table, "weights": self.weight_table})

            elapsed = time.time() - t_start
            print(
                f"[step {step + 1:4d}/{self.config.L} | eval {objective_evaluations:5d}] "
                f"rew={raw_reward:8.4f} best={self.log_best_so_far_rewards:8.4f} "
                f"gp={len(bo.X):3d} uniq={len(self.ranked):4d} echoes={echo_count:3d} "
                f"({elapsed:.1f}s, {elapsed / objective_evaluations:.2f}s/eval)",
                flush=True,
            )

        wandb.finish()


if __name__ == "__main__":
    config_flags.DEFINE_config_file(
        "config",
        "config/bo-sequential-beta.py",
        "Single-loop sequential Bayesian optimization over prompt-level beta.",
    )
    FLAGS(sys.argv)
    trainer = Trainer(FLAGS.config)
    trainer.run()

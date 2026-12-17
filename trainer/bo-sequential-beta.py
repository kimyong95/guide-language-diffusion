"""Searches config.task.name's responses toward a higher reward by single-loop Bayesian optimization over the
response-level tilting parameters β ∈ R^N (guide.md), with greedy decoding (config.temperature = 0).

Each of config.L iterations operates on the current top-N distinct finite responses (seeding via task.prompt() under
RAW_SAMPLING_PARAMS while fewer than N distinct responses exist):
1. Proposes config.M vectors β^{(1)}, ..., β^{(M)} on the zero-mean unit-variance sphere {Σ β_i = 0, ||β||_2^2 = N}
   by sequential batch maximization of numerically stable LogEI (ξ = 0), with GP prior aligned to standardized rewards
   r_tilde and observation noise variance config.bo.noise_variance.
2. For each β^{(m)}, draws an i.i.d. random partition of the N responses into n = N / E disjoint prompts of E examples
   (each prompt internally sorted highest-reward first), aggregates member betas into prompt-level β_tilde ∈ R^n, and
   computes closed-form product weights w* ∈ R^n:
       w*_j = 1/n + sqrt(n - 1/n) * (β_tilde_j - mean(β_tilde)) / ||β_tilde - mean(β_tilde)||_2.
3. Samples all M product distributions in one group_generate(..., mode="product") call at config.temperature, evaluates
   rewards, filters exact string echoes of current top-N parent responses as invalid (-inf) for the GP, and updates the
   top-N distinct archive with all novel finite responses.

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


def cholesky_append(L: torch.Tensor, K_old_new: torch.Tensor, K_new_new: torch.Tensor) -> torch.Tensor:
    """Extends lower Cholesky factor L of A to [[A, K_old_new], [K_old_new.T, K_new_new]] exactly."""
    if len(L) == 0:
        return cholesky(K_new_new)
    L_21 = torch.linalg.solve_triangular(L, K_old_new, upper=False).T
    S = K_new_new - L_21 @ L_21.T
    L_22 = cholesky(0.5 * (S + S.T))
    zeros = torch.zeros(len(L), len(L_22), dtype=L.dtype)
    return torch.cat([torch.cat([L, zeros], dim=1), torch.cat([L_21, L_22], dim=1)], dim=0)


def pool_reward_stats(rewards: list[float]) -> tuple[torch.Tensor, float, float]:
    """Returns (r_tilde, mean, std) for the current top-N pool rewards, with ||r_tilde||_2 = sqrt(N)."""
    r = torch.tensor(rewards, dtype=torch.float64)
    mean = float(r.mean().item())
    std = float(r.std(unbiased=False).item())
    if std <= 1e-12:
        r_fallback = torch.linspace(1.0, -1.0, len(rewards), dtype=torch.float64)
        r_tilde = (r_fallback - r_fallback.mean()) / r_fallback.std(unbiased=False)
        return r_tilde, mean, 1.0
    return (r - mean) / std, mean, std


def project_beta(B: torch.Tensor) -> torch.Tensor:
    """Projects each row of B onto the zero-mean unit-variance sphere {β ∈ R^N : Σ β_i = 0, ||β||_2 = sqrt(N)}."""
    N = B.shape[-1]
    U = B - B.mean(dim=-1, keepdim=True)
    return math.sqrt(N) * U / U.norm(dim=-1, keepdim=True).clamp(min=1e-12)


def beta_to_weights(beta_tilde: torch.Tensor) -> torch.Tensor:
    """Closed-form optimal product weights w* ∈ R^n on {Σ w_j = 1, (1/n) Σ w_j^2 = 1} given prompt betas β_tilde."""
    n = len(beta_tilde)
    U = beta_tilde - beta_tilde.mean()
    norm = U.norm()
    if norm <= 1e-12:
        return torch.full((n,), 1.0 / n, dtype=torch.float64)
    return 1.0 / n + math.sqrt(n - 1.0 / n) * U / norm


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


class Posterior:
    """GP posterior over β ∈ R^N with reward-aligned linear prior m_0(β) = prior_scale * (β · r_tilde) / N.

    Mean conditions on valid (finite, non-echoed) observations; variance conditions on all observations (valid, failed,
    and pending batch points).
    """

    def __init__(
        self,
        N: int,
        r_tilde: torch.Tensor,
        B_valid: torch.Tensor,
        y_valid: torch.Tensor,
        m0_valid: torch.Tensor,
        B_all: torch.Tensor,
        length_scale: float,
        noise_variance: float,
        prior_scale: float,
        y_best_floor: float = -math.inf,
        L_valid: torch.Tensor | None = None,
        L_all: torch.Tensor | None = None,
    ):
        self.N = N
        self.r_tilde = r_tilde
        self.B_valid = B_valid
        self.B_all = B_all
        self.length_scale = length_scale
        self.prior_scale = prior_scale

        self.H_all = len(B_all)
        self.H_valid = len(B_valid)

        if self.H_all > 0:
            if L_all is not None:
                self.L_all = L_all
            else:
                eye_all = torch.eye(self.H_all, dtype=torch.float64)
                self.L_all = cholesky(kernel(B_all, B_all, length_scale) + noise_variance * eye_all)

        if self.H_valid > 0:
            # y_valid is already normalized per-step by its active pool's (mean, std).
            residual = y_valid - m0_valid
            if L_valid is None:
                eye_valid = torch.eye(self.H_valid, dtype=torch.float64)
                L_valid = cholesky(kernel(B_valid, B_valid, length_scale) + noise_variance * eye_valid)
            self.alpha = torch.cholesky_solve(residual[:, None], L_valid)[:, 0]
            self.y_best_tilde = max(float(y_valid.max().item()), y_best_floor)
        else:
            self.y_best_tilde = max(float(prior_scale), y_best_floor)

    def prior_mean(self, B: torch.Tensor) -> torch.Tensor:
        """Linear prior mean m_0(β) = prior_scale * (β · r_tilde) / N ∈ [-prior_scale, +prior_scale]."""
        if self.prior_scale == 0.0:
            return torch.zeros(len(B), dtype=torch.float64)
        return self.prior_scale * (B @ self.r_tilde) / self.N

    def predict(self, B: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Posterior (mean, std) at each row of B (B_size, N)."""
        m0 = self.prior_mean(B)
        if self.H_all == 0:
            return m0, torch.ones(len(B), dtype=torch.float64)
        mean = m0 + kernel(B, self.B_valid, self.length_scale) @ self.alpha if self.H_valid > 0 else m0
        V = torch.linalg.solve_triangular(self.L_all, kernel(self.B_all, B, self.length_scale), upper=False)
        std = (1.0 - V.square().sum(0)).clamp(min=1e-12).sqrt()
        return mean, std

    def log_ei(self, B: torch.Tensor) -> torch.Tensor:
        """Numerically stable LogEI (ξ = 0) at each row of B (B_size, N)."""
        mean, std = self.predict(B)
        z = (mean - self.y_best_tilde) / std
        return torch.log(std) + log_ei_from_z(z)


def maximize_log_ei(
    posterior: Posterior,
    N: int,
    r_tilde: torch.Tensor,
    num_candidates: int,
    num_starts: int,
) -> torch.Tensor:
    """Maximizes LogEI (ξ = 0) over the zero-mean unit-variance sphere {Σ β_i = 0, ||β||_2 = sqrt(N)}."""
    eye = torch.eye(N, dtype=torch.float64)
    B_cand = project_beta(torch.cat([
        torch.randn(num_candidates, N, dtype=torch.float64),
        r_tilde[None],
        -r_tilde[None],
        eye,
        -eye,
    ]))

    with torch.no_grad():
        starts = B_cand[posterior.log_ei(B_cand).topk(min(num_starts, len(B_cand))).indices]

    def objective(u_np):
        u = torch.tensor(u_np, dtype=torch.float64, requires_grad=True)
        beta = project_beta(u[None])
        neg_acq = -posterior.log_ei(beta)[0]
        (grad,) = torch.autograd.grad(neg_acq, u)
        return neg_acq.item(), grad.numpy()

    refined = [starts[0]]
    for b0 in starts:
        res = scipy.optimize.minimize(objective, b0.numpy(), method="L-BFGS-B", jac=True, options={"maxiter": 30})
        refined.append(torch.tensor(res.x, dtype=torch.float64))

    B_refined = project_beta(torch.stack(refined))
    with torch.no_grad():
        return B_refined[posterior.log_ei(B_refined).argmax()]


class Trainer(BaseTrainer):

    def __init__(self, config):
        if config.N % config.E != 0 or config.N // config.E < 2:
            raise ValueError(f"config.N ({config.N}) must be divisible by config.E ({config.E}) with n = N // E >= 2.")
        super().__init__(config)
        self.weight_table = wandb.Table(
            columns=["step", "idx", "beta", "w", "raw-reward", "bo-reward", "is-echo", "objective-evaluations"],
            log_mode="INCREMENTAL",
        )

    def setup_pipeline(self, **kwargs):
        """BaseTrainer's pipeline, sampling under RAW_SAMPLING_PARAMS at config.temperature (0 greedy)."""
        super().setup_pipeline(**kwargs)
        self.pipeline.sampling_params = {**RAW_SAMPLING_PARAMS, "temperature": self.config.temperature}

    def update_ranked(self, responses: list[str], rewards: list[float]):
        """Records all distinct finite responses under their stripped text, keeping the highest-rewarded copy."""
        for response, reward in zip(responses, rewards):
            key = response.strip()
            if key and math.isfinite(reward) and reward > self.ranked.get(key, (None, -math.inf))[1]:
                self.ranked[key] = (response, reward)

    def top_responses(self) -> list[tuple[str, float]]:
        """Returns the current top-N distinct finite responses sorted highest-reward first."""
        items = sorted(self.ranked.values(), key=lambda item: item[1], reverse=True)
        return items[:self.config.N]

    def random_grouping(
        self,
        top_items: list[tuple[str, float]],
        beta: torch.Tensor,
    ) -> tuple[list[str], torch.Tensor]:
        """Randomly partitions the N top responses into n = N / E disjoint prompts (internally sorted descending by
        reward), aggregates member betas by mean into β_tilde ∈ R^n, and computes optimal weights w* ∈ R^n."""
        N, E = self.config.N, self.config.E
        n = N // E
        perm = torch.randperm(N).tolist()
        prompts = []
        beta_tilde = torch.empty(n, dtype=torch.float64)
        for j in range(n):
            # Sorting indices in ascending order preserves descending reward order inside each prompt.
            group_idx = sorted(perm[j * E : (j + 1) * E])
            group_items = [top_items[i] for i in group_idx]
            prompts.append(self.task.prompt_with_rewards([r for r, _ in group_items], [y for _, y in group_items]))
            beta_tilde[j] = beta[group_idx].mean()
        return prompts, beta_to_weights(beta_tilde)

    def propose_betas(
        self,
        B_hist: torch.Tensor,
        L_all_hist: torch.Tensor,
        B_valid: torch.Tensor,
        y_valid: torch.Tensor,
        m0_valid: torch.Tensor,
        L_valid: torch.Tensor,
        r_tilde: torch.Tensor,
        length_scale: float,
    ) -> list[torch.Tensor]:
        """Proposes a batch of config.M vectors β^{(1)}, ..., β^{(M)} via sequential LogEI (ξ = 0) with exact
        incremental Cholesky variance reduction for pending batch points."""
        N, M, cfg = self.config.N, self.config.M, self.config.bo
        B_all = B_hist
        L_all = L_all_hist

        B_batch: list[torch.Tensor] = []
        y_best_floor = -math.inf
        for _ in range(M):
            posterior = Posterior(
                N=N,
                r_tilde=r_tilde,
                B_valid=B_valid,
                y_valid=y_valid,
                m0_valid=m0_valid,
                B_all=B_all,
                length_scale=length_scale,
                noise_variance=cfg.noise_variance,
                prior_scale=cfg.prior_scale,
                y_best_floor=y_best_floor,
                L_valid=L_valid if len(B_valid) > 0 else None,
                L_all=L_all if len(B_all) > 0 else None,
            )
            if posterior.H_all == 0:
                # First proposal starts directly at the reward-standardized prior β = r_tilde (guide.md).
                beta_next = project_beta(r_tilde[None])[0]
            else:
                beta_next = maximize_log_ei(posterior, N, r_tilde, cfg.num_candidates, cfg.num_starts)
            with torch.no_grad():
                pred_mean = float(posterior.predict(beta_next[None])[0].item())
            y_best_floor = max(y_best_floor, pred_mean)
            B_batch.append(beta_next)

            b_row = beta_next[None]
            K_old_new = kernel(B_all, b_row, length_scale) if len(B_all) > 0 else torch.zeros(0, 1, dtype=torch.float64)
            K_new_new = torch.tensor([[1.0 + cfg.noise_variance]], dtype=torch.float64)
            L_all = cholesky_append(L_all, K_old_new, K_new_new)
            B_all = torch.cat([B_all, b_row], dim=0)
        return B_batch

    def flush_tables(self, objective_evaluations: int):
        wandb.log({
            "objective-evaluations": objective_evaluations,
            "responses": self.response_table,
            "weights": self.weight_table,
        })

    def run(self):
        """Runs config.L iterations of config.M evaluations in a single loop."""
        task, N, M, cfg = self.task, self.config.N, self.config.M, self.config.bo
        length_scale = cfg.length_scale if cfg.length_scale > 0 else math.sqrt(N)

        self.ranked: dict[str, tuple[str, float]] = {}
        B_hist = torch.zeros(0, N, dtype=torch.float64)
        L_all_hist = torch.zeros(0, 0, dtype=torch.float64)
        B_valid = torch.zeros(0, N, dtype=torch.float64)
        y_valid = torch.zeros(0, dtype=torch.float64)
        m0_valid = torch.zeros(0, dtype=torch.float64)
        L_valid = torch.zeros(0, 0, dtype=torch.float64)
        echo_count = 0
        t_start = time.time()

        for step in range(self.config.L):
            objective_evaluations = (step + 1) * M

            if len(self.ranked) < N:
                # Seed distinct responses from the unconditioned task prompt until N distinct responses exist.
                seed_prompts = [task.prompt()] * M
                responses = self.pipeline.generate(seed_prompts, sampling_params=RAW_SAMPLING_PARAMS)
                raw_rewards = [float(r) for r in task.evaluate(responses)]
                self.update_ranked(responses, raw_rewards)

                for idx, (resp, rew, p) in enumerate(zip(responses, raw_rewards, seed_prompts)):
                    self.response_table.add_data(idx, p, resp, rew, objective_evaluations)

                extra = {
                    "step": step,
                    "unique-responses": len(self.ranked),
                    "echo-ratio": echo_count / objective_evaluations,
                }
                self.log_rewards(
                    objective_evaluations=objective_evaluations,
                    rewards=torch.tensor(raw_rewards, dtype=torch.float64),
                    extra=extra,
                )
            else:
                top_items = self.top_responses()
                top_rewards = [y for _, y in top_items]
                parents = {r.strip() for r, _ in top_items}
                r_tilde, pool_mean, pool_std = pool_reward_stats(top_rewards)

                betas = self.propose_betas(B_hist, L_all_hist, B_valid, y_valid, m0_valid, L_valid, r_tilde, length_scale)
                all_prompts, all_weights = [], []
                for beta in betas:
                    prompts_m, w_m = self.random_grouping(top_items, beta)
                    all_prompts.append(prompts_m)
                    all_weights.append(w_m.tolist())

                responses = self.pipeline.group_generate(all_prompts, all_weights, mode="product")
                raw_rewards = [float(r) for r in task.evaluate(responses)]

                # Engineering echo filter (decoupled from BO math): echoes of current top-N parents are invalid (-inf).
                B_new = torch.stack(betas)
                valid_betas, valid_y_tildes, valid_m0s = [], [], []
                for idx, (beta, w_list, resp, raw_rew) in enumerate(zip(betas, all_weights, responses, raw_rewards)):
                    key = resp.strip()
                    is_echo = (not key) or (key in parents)
                    if is_echo:
                        echo_count += 1
                    bo_rew = -math.inf if is_echo else raw_rew
                    y_tilde = max(-5.0, (bo_rew - pool_mean) / pool_std) if math.isfinite(bo_rew) else -math.inf
                    m0 = float(cfg.prior_scale * (beta @ r_tilde) / N)
                    if math.isfinite(y_tilde):
                        valid_betas.append(beta)
                        valid_y_tildes.append(y_tilde)
                        valid_m0s.append(m0)
                    self.response_table.add_data(idx, None, resp, raw_rew, objective_evaluations)
                    self.weight_table.add_data(
                        step, idx, beta.tolist(), w_list, raw_rew, bo_rew, is_echo, objective_evaluations
                    )

                # Exact incremental Cholesky updates for full-history GP.
                K_all_old_new = kernel(B_hist, B_new, length_scale) if len(B_hist) > 0 else torch.zeros(0, len(B_new), dtype=torch.float64)
                K_all_new_new = kernel(B_new, B_new, length_scale) + cfg.noise_variance * torch.eye(len(B_new), dtype=torch.float64)
                L_all_hist = cholesky_append(L_all_hist, K_all_old_new, K_all_new_new)
                B_hist = torch.cat([B_hist, B_new], dim=0)

                if valid_betas:
                    B_v_new = torch.stack(valid_betas)
                    K_v_old_new = kernel(B_valid, B_v_new, length_scale) if len(B_valid) > 0 else torch.zeros(0, len(B_v_new), dtype=torch.float64)
                    K_v_new_new = kernel(B_v_new, B_v_new, length_scale) + cfg.noise_variance * torch.eye(len(B_v_new), dtype=torch.float64)
                    L_valid = cholesky_append(L_valid, K_v_old_new, K_v_new_new)
                    B_valid = torch.cat([B_valid, B_v_new], dim=0)
                    y_valid = torch.cat([y_valid, torch.tensor(valid_y_tildes, dtype=torch.float64)], dim=0)
                    m0_valid = torch.cat([m0_valid, torch.tensor(valid_m0s, dtype=torch.float64)], dim=0)

                # Always update archive with all novel finite responses so next step takes the new top-N.
                self.update_ranked(responses, raw_rewards)

                new_top_rewards = [y for _, y in self.top_responses()]
                extra = {
                    "step": step,
                    "unique-responses": len(self.ranked),
                    "echo-ratio": echo_count / objective_evaluations,
                    "pool-reward-best": new_top_rewards[0],
                    "pool-reward-worst": new_top_rewards[-1],
                }
                self.log_rewards(
                    objective_evaluations=objective_evaluations,
                    rewards=torch.tensor(raw_rewards, dtype=torch.float64),
                    extra=extra,
                )

            if (step + 1) % self.config.log_table_every == 0 or (step + 1) == self.config.L:
                self.flush_tables(objective_evaluations)

            elapsed = time.time() - t_start
            finite_batch = [r for r in raw_rewards if math.isfinite(r)]
            batch_best = max(finite_batch) if finite_batch else -math.inf
            print(
                f"[step {step + 1:3d}/{self.config.L} | eval {objective_evaluations:4d}/{self.config.L * M}] "
                f"batch_best={batch_best:7.4f} best={self.log_best_so_far_rewards:7.4f} "
                f"uniq={len(self.ranked):4d} echoes={echo_count:3d} "
                f"({elapsed:.1f}s, {elapsed / objective_evaluations:.2f}s/eval)",
                flush=True,
            )

        wandb.finish()


if __name__ == "__main__":
    config_flags.DEFINE_config_file(
        "config",
        "config/bo-sequential-beta.py",
        "Single-loop Bayesian optimization over response-level beta with i.i.d. random prompt groupings.",
    )
    FLAGS(sys.argv)
    trainer = Trainer(FLAGS.config)
    trainer.run()

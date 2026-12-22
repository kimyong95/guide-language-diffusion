"""Searches for higher rewards by mixing prompts built from one batch's best distinct examples.

The first step samples IID responses. BO uses the 5 hardcoded subsets ((0,), (1,), (2,), (0, 1), (0, 1, 2)) of the
latest batch's top 3 examples with distinct contexts and rewards.

Each BO step optimizes positive simplex weights for the product of the prompts' distributions (rho = 0.0) across
config.M sequential greedy responses.

Run python trainer/bo.py --config config/bo.py with a tag:server worker available.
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
PROMPT_GROUPS = ((0,), (1,), (2,), (0, 1), (0, 1, 2))


def normalize_rewards(rewards: list[float], z_min: float = -3.0) -> torch.Tensor:
    """Returns the rewards' z-scores, z_min for nonfinite rewards and lower outliers, without an upper limit.

    Args:
        rewards: list (M) of float
        z_min: float, the lowest z-score, also the threshold of a lower outlier in robust z-scores

    Returns:
        (M) float64, of zero mean and unit variance over the inliers
    """
    r = torch.tensor(rewards, dtype=torch.float64)
    finite = r.isfinite()
    if not finite.any():
        return torch.full_like(r, z_min)
    median = r[finite].median()
    robust_std = 1.4826 * (r[finite] - median).abs().median()
    min_std = 1e-12 * median.abs().clamp(min=1.0)
    inliers = r[finite & (r >= median + z_min * robust_std)]
    while True:  # Dropping an outlier shrinks the std, which can reveal further ones.
        mean, std = inliers.mean(), inliers.std(unbiased=False).clamp(min=min_std)
        kept = inliers[(inliers - mean) / std >= z_min]
        if len(kept) == len(inliers):
            break
        inliers = kept
    return torch.where(finite, (r - mean) / std, z_min).clamp(min=z_min)


class BayesianOptimizer:
    """A GP optimizer maximizing LogEI over simplex weights w ∈ Δ^{n-1} = {w ∈ R^n : w_i > 0, Σ w_i = 1}.

    The GP has zero mean, unit variance and an RBF kernel of length scale 1 / sqrt(2) (half the simplex diameter
    sqrt(2)) directly in simplex weight space, maximizing LogEI via clamped softmax parameterization. Its targets Y are
    normalize_rewards of all rewards so far.
    """

    def __init__(self, n: int, noise_variance: float, num_candidates: int, num_starts: int):
        self.n = n
        self.length_scale = 1.0 / math.sqrt(2.0)
        self.noise_variance = noise_variance
        self.num_candidates = num_candidates
        self.num_starts = num_starts
        self.rewards = []
        self.W = torch.zeros(0, n, dtype=torch.float64)
        self.Y = torch.zeros(0, dtype=torch.float64)
        self.L = torch.zeros(0, 0, dtype=torch.float64)

    @staticmethod
    def to_weights(u: torch.Tensor) -> torch.Tensor:
        """Maps unconstrained logits u to strictly positive simplex weights via clamped softmax."""
        return torch.softmax(u.clamp(-10.0, 10.0), dim=-1)

    @staticmethod
    def cholesky(A: torch.Tensor) -> torch.Tensor:
        eye = torch.eye(len(A), dtype=A.dtype)
        for jitter in (0.0, 1e-8, 1e-6, 1e-4, 1e-2, 1e-1):
            L, info = torch.linalg.cholesky_ex(A + jitter * eye)
            if info == 0:
                return L
        raise torch.linalg.LinAlgError("matrix is not positive semi-definite")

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

    def rbf_kernel(self, W1: torch.Tensor, W2: torch.Tensor) -> torch.Tensor:
        return torch.exp(-torch.cdist(W1, W2).square() / (2.0 * self.length_scale ** 2))

    def observe(self, weights: torch.Tensor, reward: float):
        """Records the reward of simplex weights, possibly nonfinite, and normalizes all rewards again."""
        # Appends one row to the Cholesky factor of the kernel matrix.
        L_21 = torch.linalg.solve_triangular(self.L, self.rbf_kernel(self.W, weights[None]), upper=False).T
        L_22 = self.cholesky(1.0 + self.noise_variance - L_21 @ L_21.T)
        self.L = torch.cat([torch.nn.functional.pad(self.L, (0, 1)), torch.cat([L_21, L_22], dim=1)])
        self.W = torch.cat([self.W, weights[None]])
        self.rewards.append(reward)
        self.Y = normalize_rewards(self.rewards)

    def log_ei(self, W: torch.Tensor) -> torch.Tensor:
        """Returns the (B) LogEI of (B, n) w."""
        alpha = torch.cholesky_solve(self.Y[:, None], self.L)[:, 0]
        K = self.rbf_kernel(self.W, W)
        mean = K.T @ alpha
        std = (1.0 - torch.linalg.solve_triangular(self.L, K, upper=False).square().sum(0)).clamp(min=1e-12).sqrt()
        return torch.log(std) + self.log_ei_from_z((mean - self.Y.max()) / std)

    def propose(self) -> torch.Tensor:
        """Returns the (n) simplex weights maximizing LogEI, or uniform 1/n before any observation."""
        if not self.rewards:
            return torch.full((self.n,), 1.0 / self.n, dtype=torch.float64)

        n_half = self.num_candidates // 2
        U = torch.cat([
            torch.randn(n_half, self.n, dtype=torch.float64),
            3.0 * torch.randn(self.num_candidates - n_half, self.n, dtype=torch.float64),
            torch.zeros(1, self.n, dtype=torch.float64),
            6.0 * torch.eye(self.n, dtype=torch.float64),
        ])
        with torch.no_grad():
            U_starts = U[self.log_ei(self.to_weights(U)).topk(min(self.num_starts, len(U))).indices]

        def objective(u_np):
            u = torch.tensor(u_np, dtype=torch.float64, requires_grad=True)
            loss = -self.log_ei(self.to_weights(u[None]))[0]
            (grad,) = torch.autograd.grad(loss, u)
            return loss.item(), grad.numpy()

        refined = [self.to_weights(U_starts[0:1])[0]]
        for u0 in U_starts:
            result = scipy.optimize.minimize(objective, u0.numpy(), method="L-BFGS-B", jac=True, options={"maxiter": 30})
            refined.append(self.to_weights(torch.tensor(result.x, dtype=torch.float64)[None])[0])

        W_refined = torch.stack(refined)
        with torch.no_grad():
            return W_refined[self.log_ei(W_refined).argmax()]


class Trainer(BaseTrainer):

    def __init__(self, config):
        self.K = 3
        self.prompt_groups = PROMPT_GROUPS
        super().__init__(config)

    def select_in_contexts(self, dataset: list[tuple[str, float]]) -> list[tuple[str, float]]:
        """Selects up to K responses with independently unique contexts and rewards."""
        selected = []
        contexts, rewards = set(), set()
        for response, reward in sorted(dataset, key=lambda item: item[1], reverse=True):
            if len(selected) >= self.K:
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

    def run_bo_step(self, l: int, prompts: list[str]) -> tuple[list[str], list[float]]:
        """Returns config.M sequential greedy responses and their rewards, each from the product of the prompts'
        distributions (rho = 0.0) under the simplex weights proposed from the rewards before it."""
        bo = BayesianOptimizer(len(prompts), **self.config.bo)
        responses = []
        for m in range(self.config.M):
            weights = bo.propose()
            (response,) = self.client.group_generate([prompts], [weights.tolist()], [0.0])
            (reward,) = self.task.evaluate([response])
            bo.observe(weights, reward)
            responses.append(response)
            print(f"[step {l + 1} sample {m + 1}] weights={weights.tolist()} reward={reward}", flush=True)
        return responses, bo.rewards

    def build_bo_prompts(self, examples: list[tuple[str, float]]) -> list[str]:
        """Builds prompts for the hardcoded subsets available from examples."""
        return [
            self.task.prompt_with_rewards([examples[i][0] for i in group], [examples[i][1] for i in group])
            for group in self.prompt_groups
            if max(group) < len(examples)
        ]

    def run(self):
        """Samples one IID batch followed by BO over the 5 hardcoded ranked example subsets."""
        L, M = self.config.L, self.config.M
        prompts = [self.task.prompt()] * M
        bo_prompts: list[str] | None = None

        for l in range(L):
            if bo_prompts is None:
                responses = self.client.generate(prompts)
                rewards = self.task.evaluate(responses)
            else:
                responses, rewards = self.run_bo_step(l, bo_prompts)

            dataset = [(response, reward) for response, reward in zip(responses, rewards) if math.isfinite(reward)]

            objective_evaluations = (l + 1) * M
            rewards = torch.tensor(rewards, dtype=torch.float64)
            self.log_rewards(objective_evaluations=objective_evaluations, rewards=rewards, extra={"step": l})
            self.log_responses(objective_evaluations=objective_evaluations, rewards=rewards, responses=responses, prompts=prompts if bo_prompts is None else [None] * M)
            bo_prompts = self.build_bo_prompts(self.select_in_contexts(dataset))

            print(
                f"[step {l + 1:3d}/{L} | eval {objective_evaluations:5d}/{L * M}] "
                f"batch_best={max((reward for _, reward in dataset), default=-math.inf):8.4f} best={self.log_best_so_far_rewards:8.4f} "
                f"finite={len(dataset):3d}/{M}",
                flush=True,
            )

        wandb.finish()


if __name__ == "__main__":
    config_flags.DEFINE_config_file(
        "config",
        "config/bo.py",
        "One IID batch followed by Bayesian optimization over the 5 hardcoded ranked example subsets.",
    )
    FLAGS(sys.argv)
    trainer = Trainer(FLAGS.config)
    trainer.run()

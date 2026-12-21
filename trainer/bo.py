"""Searches config.task.name's responses toward a higher reward by sampling from a power mean of the config.N most recent
prompts' distributions, with Bayesian optimization of w ∈ R^N, whose softmax is the weights and whose shift sets ρ.

Each of config.L steps evaluates config.M responses and selects up to config.E examples with distinct contexts
and distinct rewards for the next prompt. The pool holds the config.N most recent prompts.

- The first config.N steps, which fill the pool, are best-of-n: config.M iid responses to the most recent prompt, or to
  the task's prompt at first, in one generate call.
- Every later step fixes the pool and runs a new Bayesian optimization of config.M sequential greedy responses, each
  from the power mean (Σ_i weights_i p_i^ρ)^(1/ρ) of the pool's distributions, the sum at ρ = 1 and the product at
  ρ = 0, under the w that maximizes LogEI.

Run python trainer/bo.py --config config/bo.py with a tag:server worker available.
"""

import collections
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
    """A GP optimizer maximizing LogEI over w ∈ R^n.

    The GP has zero mean, unit variance and an RBF kernel of length scale sqrt(n). Its targets Y are normalize_rewards
    of all rewards so far.
    """

    def __init__(self, n: int, noise_variance: float, num_candidates: int, num_starts: int):
        self.n = n
        self.length_scale = math.sqrt(n)
        self.noise_variance = noise_variance
        self.num_candidates = num_candidates
        self.num_starts = num_starts
        self.rewards = []
        self.W = torch.zeros(0, n, dtype=torch.float64)
        self.Y = torch.zeros(0, dtype=torch.float64)
        self.L = torch.zeros(0, 0, dtype=torch.float64)

    @staticmethod
    def to_weights_and_rho(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns the (n) weights softmax(w) and ρ = shift / 4 + 1/2, the shift being w's mean, which softmax ignores."""
        return torch.softmax(w, dim=-1), w.mean() / 4.0 + 0.5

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

    def observe(self, w: torch.Tensor, reward: float):
        """Records the reward of w, possibly nonfinite, and normalizes all rewards again."""
        # Appends one row to the Cholesky factor of the kernel matrix.
        L_21 = torch.linalg.solve_triangular(self.L, self.rbf_kernel(self.W, w[None]), upper=False).T
        L_22 = self.cholesky(1.0 + self.noise_variance - L_21 @ L_21.T)
        self.L = torch.cat([torch.nn.functional.pad(self.L, (0, 1)), torch.cat([L_21, L_22], dim=1)])
        self.W = torch.cat([self.W, w[None]])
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
        """Returns the (n) w maximizing LogEI, or zeros, the uniform weights and ρ = 1/2, before any observation."""
        if not self.rewards:
            return torch.zeros(self.n, dtype=torch.float64)

        # The wider half and the last rows reach weights near 0 and 1.
        W = torch.randn(self.num_candidates, self.n, dtype=torch.float64)
        W[::2] *= 3.0
        W = torch.cat([W, 6.0 * torch.eye(self.n, dtype=torch.float64)])
        # Drawn on its own, the shift has standard deviation 1 for every n, so ρ is in [0, 1] with probability 95%.
        shift = torch.randn(len(W), 1, dtype=torch.float64)
        W += shift - W.mean(-1, keepdim=True)
        W_starts = W[self.log_ei(W).topk(self.num_starts).indices]

        def objective(w):
            w = torch.tensor(w, requires_grad=True)
            loss = -self.log_ei(w[None])[0]
            (grad,) = torch.autograd.grad(loss, w)
            return loss.item(), grad.numpy()

        refined = [
            torch.from_numpy(scipy.optimize.minimize(objective, w.numpy(), method="L-BFGS-B", jac=True, options={"maxiter": 30}).x)
            for w in W_starts
        ]
        W = torch.stack([W_starts[0], *refined])
        return W[self.log_ei(W).argmax()]


class Trainer(BaseTrainer):

    def __init__(self, config):
        super().__init__(config)
        self.weight_table = wandb.Table(
            columns=["l", "m", "weights", "rho", "reward", "objective-evaluations"],
            log_mode="INCREMENTAL",
        )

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

    def run_best_of_n_step(self, prompt: str) -> tuple[list[str], list[float]]:
        """Returns config.M iid responses to the prompt and their rewards."""
        responses = self.client.generate([prompt] * self.config.M)
        return responses, self.task.evaluate(responses)

    def run_bo_step(self, l: int, prompts: list[str]) -> tuple[list[str], list[float]]:
        """Returns config.M sequential greedy responses and their rewards, each from the power mean of the prompts'
        distributions under the w proposed from the rewards before it."""
        bo = BayesianOptimizer(len(prompts), **self.config.bo)
        responses = []
        for m in range(self.config.M):
            w = bo.propose()
            weights, rho = bo.to_weights_and_rho(w)
            (response,) = self.client.group_generate([prompts], [weights.tolist()], [rho.item()])
            (reward,) = self.task.evaluate([response])
            bo.observe(w, reward)
            responses.append(response)
            self.weight_table.add_data(l, m, weights.tolist(), rho.item(), reward, l * self.config.M + m + 1)
        return responses, bo.rewards

    def run(self):
        """Runs config.L steps, each adding the prompt of its best responses to the pool. A step without a response of
        finite reward adds none."""
        task, L, M, N = self.task, self.config.L, self.config.M, self.config.N
        pool = collections.deque(maxlen=N)
        t_start = time.time()

        for l in range(L):
            if len(pool) < N:
                mode, extra = "best-of-n", {}
                prompt = pool[-1] if pool else task.prompt()
                prompts = [prompt] * M
                responses, rewards = self.run_best_of_n_step(prompt)
            else:
                mode, extra = "bo", {"weights": self.weight_table}
                prompts = [None] * M
                responses, rewards = self.run_bo_step(l, list(pool))

            dataset = [(response, reward) for response, reward in zip(responses, rewards) if math.isfinite(reward)]
            if dataset:
                in_contexts = self.select_in_contexts(dataset)
                pool.append(task.prompt_with_rewards([response for response, _ in in_contexts], [reward for _, reward in in_contexts]))

            objective_evaluations = (l + 1) * M
            rewards = torch.tensor(rewards, dtype=torch.float64)
            self.log_rewards(objective_evaluations=objective_evaluations, rewards=rewards, extra={"step": l, "mode": mode})
            self.log_responses(objective_evaluations=objective_evaluations, rewards=rewards, responses=responses, prompts=prompts, extra=extra)

            elapsed = time.time() - t_start
            print(
                f"[step {l + 1:3d}/{L} | eval {objective_evaluations:5d}/{L * M} | {mode:9s}] "
                f"batch_best={max((reward for _, reward in dataset), default=-math.inf):8.4f} best={self.log_best_so_far_rewards:8.4f} "
                f"finite={len(dataset):3d}/{M} ({elapsed:.1f}s, {elapsed / objective_evaluations:.2f}s/eval)",
                flush=True,
            )

        wandb.finish()


if __name__ == "__main__":
    config_flags.DEFINE_config_file(
        "config",
        "config/bo.py",
        "Best-of-n steps followed by Bayesian optimization of the power mean of the most recent prompts.",
    )
    FLAGS(sys.argv)
    trainer = Trainer(FLAGS.config)
    trainer.run()

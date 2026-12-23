"""Searches for higher rewards by mixing the prompts of the latest steps.

Every step builds one prompt from its batch's top config.E examples with distinct contexts and rewards, and keeps the
config.N most recent prompts whose best example's reward r_i is distinct from the kept prompts. Until there are
config.N, a step samples config.M IID responses from the most recent prompt, the task's prompt at first, like
best-of-n. Afterwards, each BO step implements bo.md: it optimizes the unconstrained tangent variable z ∈ R^(N - 2)
around r̂ by UCB with prior z ~ N(0, I) and an RBF kernel on w*(z) with length scale √(N - 1/N), and greedily decodes
each batch from the product of the prompts' distributions weighted by w*(z).

Run python trainer/bo.py --config config/bo.py with a tag:server worker available.
"""

import math
import sys

import torch
import wandb
from absl import flags
from ml_collections import config_flags

from trainer.base import BaseTrainer

FLAGS = flags.FLAGS


def normalize_rewards(rewards: list[float], z_min: float = -3.0) -> torch.Tensor:
    """Returns rewards standardized over all observations, after clamping nonfinite rewards and lower outliers to z_min.

    Args:
        rewards: list (M) of float
        z_min: float, the lowest z-score before recentering, also the threshold of a lower outlier in robust z-scores

    Returns:
        (M) float64, zero mean and unit variance over all observations (zeros if constant)
    """
    r = torch.tensor(rewards, dtype=torch.float64)
    finite = r.isfinite()
    if not finite.any():
        return torch.zeros_like(r)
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
    y = torch.where(finite, (r - mean) / std, z_min).clamp(min=z_min)
    y = y - y.mean()
    y_std = y.std(unbiased=False)
    return y / y_std if y_std > 0 else y


def tangent_basis(r: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns the zero-mean unit vector r̂ and an (N, N - 2) orthonormal basis Q orthogonal to 1 and r̂."""
    centered = r - r.mean()
    norm = centered.norm()
    if norm == 0:
        raise ValueError("Expected distinct r_i values")
    r_hat = centered / norm
    ones = torch.full((len(r), 1), 1.0 / math.sqrt(len(r)), dtype=r.dtype)
    Q_full, _ = torch.linalg.qr(torch.cat([ones, r_hat[:, None]], dim=1), mode="complete")
    return r_hat, Q_full[:, 2:]


class BayesianOptimizer:
    """A GP optimizer maximizing UCB over bo.md's tangent variable z ∈ R^(N - 2).

    The GP has zero mean, unit variance and an RBF kernel on w*(z) with length scale √(N - 1/N). Its targets Y are
    normalize_rewards of all rewards so far. UCB is maximized by Adam from the num_starts best of the points so far and
    num_candidates draws from N(0, I).
    """

    def __init__(self, r: torch.Tensor, noise_variance: float, kappa: float, num_candidates: int, num_starts: int):
        if len(r) < 3:
            raise ValueError("N must be at least 3")
        self.N = len(r)
        self.dim = self.N - 2
        self.alpha = 1.0 / math.sqrt(self.dim)
        self.r_hat, self.Q = tangent_basis(r)
        self.length_scale = math.sqrt(self.N - 1.0 / self.N)
        self.noise_variance = noise_variance
        self.kappa = kappa
        self.num_candidates = num_candidates
        self.num_starts = num_starts
        self.rewards = []
        self.Z = torch.empty(0, self.dim, dtype=torch.float64)
        self.W = torch.empty(0, self.N, dtype=torch.float64)
        self.Y = torch.empty(0, dtype=torch.float64)

    def weights(self, z: torch.Tensor) -> torch.Tensor:
        """Maps z ∈ R^(..., N - 2) -> β(z) = r̂ + α Q z -> w*(z)."""
        beta = self.r_hat + self.alpha * (z @ self.Q.T)
        denom = (1.0 + (self.alpha ** 2) * z.square().sum(dim=-1, keepdim=True)).sqrt()
        return 1.0 / self.N + math.sqrt(self.N - 1.0 / self.N) * beta / denom

    def rbf_kernel(self, W1: torch.Tensor, W2: torch.Tensor) -> torch.Tensor:
        return torch.exp(-(W1[:, None] - W2).square().sum(-1) / (2.0 * self.length_scale ** 2))

    def observe(self, batch_z: torch.Tensor, rewards: list[float]):
        """Records a batch of measured rewards and renormalizes all observations."""
        if len(batch_z) != len(rewards):
            raise ValueError("Expected one reward per z")
        self.rewards.extend(float(reward) for reward in rewards)
        self.Y = normalize_rewards(self.rewards)
        self.Z = torch.cat([self.Z, batch_z])
        self.W = torch.cat([self.W, self.weights(batch_z)])

    def maximize_ucb(self, Z: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
        """Maximizes UCB with pending points included only in the posterior variance."""
        n = len(self.rewards)
        kernel = self.rbf_kernel(W, W)
        kernel.diagonal().add_(self.noise_variance)
        L = torch.linalg.cholesky(kernel)
        alpha = torch.cholesky_solve(self.Y[:, None], L[:n, :n]).flatten() if n else self.Y

        def ucb(z):
            k = self.rbf_kernel(W, self.weights(z))
            mean = k[:n].T @ alpha
            v = torch.linalg.solve_triangular(L, k, upper=False)
            return mean + self.kappa * (1 - v.square().sum(0)).clamp_min(1e-12).sqrt()

        candidates = torch.cat([Z, torch.randn(self.num_candidates, self.dim, dtype=Z.dtype)])
        with torch.no_grad():
            starts = candidates[ucb(candidates).topk(min(self.num_starts, len(candidates))).indices]
        z = starts.clone().requires_grad_()
        optimizer = torch.optim.Adam([z], lr=0.1, maximize=True)
        best = -math.inf
        for _ in range(30):
            optimizer.zero_grad()
            values = ucb(z)
            value, index = values.detach().max(0)
            if value.item() > best:
                best = value.item()
                z_best = z[index].detach().clone()
            values.sum().backward()
            optimizer.step()
        return z_best

    def propose(self, size: int) -> torch.Tensor:
        """Selects a batch by Kriging Believer, starting with the prior mean 0."""
        n = len(self.Z)
        Z = self.Z.new_empty(n + size, self.dim)
        W = self.W.new_empty(n + size, self.N)
        Z[:n] = self.Z
        W[:n] = self.W
        for i in range(n, n + size):
            Z[i] = self.maximize_ucb(Z[:i], W[:i]) if i else 0.0
            W[i] = self.weights(Z[i])
        return Z[n:].clone()


class Trainer(BaseTrainer):

    def __init__(self, config):
        if config.N < 3 or config.B < 1 or config.K < 1 or config.E < 1:
            raise ValueError("N must be at least 3, and B, K and E must be positive")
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

    def run_bo_step(self, l: int, recent_prompts: dict[float, str]) -> tuple[list[str], list[float]]:
        """Generates and scores each batch before proposing the next one.

        Args:
            l: int, the step
            recent_prompts: the N prompts keyed by their distinct best example rewards r_i

        Returns:
            the M responses and their rewards
        """
        r = torch.tensor(list(recent_prompts.keys()), dtype=torch.float64)
        prompts = list(recent_prompts.values())
        bo = BayesianOptimizer(r, **self.config.bo)
        responses = []
        for k in range(self.config.K):
            z = bo.propose(self.config.B)
            weights = bo.weights(z)
            batch = self.client.group_generate([prompts] * self.config.B, weights.tolist(), sampling_params={"temperature": 0.0})
            rewards = self.task.evaluate(batch)
            bo.observe(z, rewards)
            for i, (z_i, w, reward) in enumerate(zip(z, weights, rewards, strict=True), k * self.config.B + 1):
                print(f"[step {l + 1} sample {i}] z={z_i.tolist()} weights={w.tolist()} reward={reward}", flush=True)
            responses.extend(batch)
        return responses, bo.rewards

    def run(self):
        """Runs BO over the N most recent prompts with distinct best rewards r_i once there are N, before that IID
        sampling from the most recent prompt."""
        L, M, N = self.config.L, self.config.M, self.config.N
        recent_prompts: dict[float, str] = {}

        for l in range(L):
            if len(recent_prompts) == N:
                responses, rewards = self.run_bo_step(l, recent_prompts)
                prompts = [None] * M
            else:
                prompts = [list(recent_prompts.values())[-1] if recent_prompts else self.task.prompt()] * M
                responses = self.client.generate(prompts)
                rewards = self.task.evaluate(responses)

            dataset = [(response, reward) for response, reward in zip(responses, rewards) if math.isfinite(reward)]
            examples = self.select_in_contexts(dataset)
            if examples:
                r_i = examples[0][1]
                if r_i not in recent_prompts:
                    prompt = self.task.prompt_with_rewards([response for response, _ in examples], [reward for _, reward in examples])
                    recent_prompts[r_i] = prompt
                    recent_prompts = dict(list(recent_prompts.items())[-N:])

            objective_evaluations = (l + 1) * M
            rewards_tensor = torch.tensor(rewards, dtype=torch.float64)
            self.log_rewards(objective_evaluations=objective_evaluations, rewards=rewards_tensor, extra={"step": l})
            self.log_responses(objective_evaluations=objective_evaluations, rewards=rewards_tensor, responses=responses, prompts=prompts)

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
        "Bayesian optimization of tangent variable z over the most recent prompts with distinct best rewards.",
    )
    FLAGS(sys.argv)
    trainer = Trainer(FLAGS.config)
    trainer.run()

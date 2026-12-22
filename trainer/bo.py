"""Searches for higher rewards by mixing the prompts of the latest steps.

Every step builds one prompt from its batch's top config.E examples with distinct contexts and rewards, and keeps the
config.N most recent distinct prompts with their examples' mean rewards r_i. Until there are config.N, a step samples
config.M IID responses from the most recent prompt, the task's prompt at first, like best-of-n. Afterwards, each BO step
optimizes guide.md's β by UCB from the prior β_i = r̃_i across config.K batches of config.B responses, each sampled
from the product of the config.N prompts' distributions with the weights w* of β.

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


def mixing_weights(beta: torch.Tensor) -> torch.Tensor:
    """Returns guide.md's w*, maximizing β_W = Σ w_i β_i subject to Σ w_i = 1 and (1/N) Σ w_i² = 1.

    Uniform weights for a constant β.

    Args:
        beta: (B, N) float64, each prompt's β_i

    Returns:
        (B, N) float64
    """
    N = beta.shape[-1]
    centered = beta - beta.mean(-1, keepdim=True)
    return 1 / N + math.sqrt(N - 1 / N) * centered / centered.norm(dim=-1, keepdim=True).clamp_min(1e-12)


class BayesianOptimizer:
    """A GP optimizer maximizing UCB over unconstrained β ∈ R^N.

    The GP has zero mean, unit variance and an RBF kernel of length scale 1, the scale of the prior β_i = r̃_i. Its
    targets Y are normalize_rewards of all rewards so far. UCB is maximized by Adam from the num_starts best of the
    points so far and num_candidates draws from N(prior, I).
    """

    def __init__(self, prior: torch.Tensor, noise_variance: float, kappa: float, num_candidates: int, num_starts: int):
        self.prior = prior
        self.length_scale = 1.0
        self.noise_variance = noise_variance
        self.kappa = kappa
        self.num_candidates = num_candidates
        self.num_starts = num_starts
        self.rewards = []
        self.X = prior.new_empty(0, len(prior))
        self.Y = torch.empty(0, dtype=torch.float64)

    def rbf_kernel(self, X1: torch.Tensor, X2: torch.Tensor) -> torch.Tensor:
        return torch.exp(-(X1[:, None] - X2).square().sum(-1) / (2.0 * self.length_scale ** 2))

    def observe(self, batch: torch.Tensor, rewards: list[float]):
        """Records a batch of measured rewards and renormalizes all observations."""
        if len(batch) != len(rewards):
            raise ValueError("Expected one reward per β")
        for reward in rewards:
            self.rewards.append(float(reward))
            self.Y = normalize_rewards(self.rewards)
        self.X = torch.cat([self.X, batch])

    def maximize_ucb(self, X: torch.Tensor) -> torch.Tensor:
        """Maximizes UCB with pending points included only in the posterior variance."""
        n = len(self.rewards)
        kernel = self.rbf_kernel(X, X)
        kernel.diagonal().add_(self.noise_variance)
        L = torch.linalg.cholesky(kernel)
        alpha = torch.cholesky_solve(self.Y[:, None], L[:n, :n]).flatten() if n else self.Y

        def ucb(beta):
            k = self.rbf_kernel(X, beta)
            mean = k[:n].T @ alpha
            v = torch.linalg.solve_triangular(L, k, upper=False)
            return mean + self.kappa * (1 - v.square().sum(0)).clamp_min(1e-12).sqrt()

        candidates = torch.cat([X, self.prior + torch.randn(self.num_candidates, len(self.prior), dtype=X.dtype)])
        with torch.no_grad():
            starts = candidates[ucb(candidates).topk(min(self.num_starts, len(candidates))).indices]
        beta = starts.clone().requires_grad_()
        optimizer = torch.optim.Adam([beta], lr=0.1, maximize=True)
        best = -math.inf
        for _ in range(30):
            optimizer.zero_grad()
            values = ucb(beta)
            value, index = values.detach().max(0)
            if value.item() > best:
                best = value.item()
                beta_best = beta[index].detach().clone()
            values.sum().backward()
            optimizer.step()
        return beta_best

    def propose(self, size: int) -> torch.Tensor:
        """Selects a batch by Kriging Believer, starting with the prior."""
        n = len(self.X)
        X = self.X.new_empty(n + size, len(self.prior))
        X[:n] = self.X
        for i in range(n, n + size):
            X[i] = self.maximize_ucb(X[:i]) if i else self.prior
        return X[n:].clone()


class Trainer(BaseTrainer):

    def __init__(self, config):
        if config.N < 1 or config.B < 1 or config.K < 1 or config.E < 1:
            raise ValueError("N, B, K and E must be positive")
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

    def run_bo_step(self, l: int, recent_prompts: dict[str, float]) -> tuple[list[str], list[float]]:
        """Generates and scores each batch before proposing the next one.

        Args:
            l: int, the step
            recent_prompts: the N prompts, each mapped to its r_i

        Returns:
            the M responses and their rewards
        """
        prompts = list(recent_prompts)
        r = torch.tensor(list(recent_prompts.values()), dtype=torch.float64)
        std = r.std(unbiased=False)
        bo = BayesianOptimizer((r - r.mean()) / std if std > 0 else torch.zeros_like(r), **self.config.bo)
        responses = []
        for k in range(self.config.K):
            beta = bo.propose(self.config.B)
            weights = mixing_weights(beta)
            batch = self.client.group_generate([prompts] * self.config.B, weights.tolist())
            rewards = self.task.evaluate(batch)
            bo.observe(beta, rewards)
            for i, (b, w, reward) in enumerate(zip(beta, weights, rewards, strict=True), k * self.config.B + 1):
                print(f"[step {l + 1} sample {i}] beta={b.tolist()} weights={w.tolist()} reward={reward}", flush=True)
            responses.extend(batch)
        return responses, bo.rewards

    def run(self):
        """Runs BO over the N most recent distinct prompts once there are N, before that IID sampling from the most
        recent prompt."""
        L, M, N = self.config.L, self.config.M, self.config.N
        recent_prompts: dict[str, float] = {}

        for l in range(L):
            if len(recent_prompts) == N:
                responses, rewards = self.run_bo_step(l, recent_prompts)
                prompts = [None] * M
            else:
                prompts = [list(recent_prompts)[-1] if recent_prompts else self.task.prompt()] * M
                responses = self.client.generate(prompts)
                rewards = self.task.evaluate(responses)

            dataset = [(response, reward) for response, reward in zip(responses, rewards) if math.isfinite(reward)]
            examples = self.select_in_contexts(dataset)
            if examples:
                prompt = self.task.prompt_with_rewards([response for response, _ in examples], [reward for _, reward in examples])
                recent_prompts.pop(prompt, None)
                recent_prompts[prompt] = sum(reward for _, reward in examples) / len(examples)
                recent_prompts = dict(list(recent_prompts.items())[-N:])

            objective_evaluations = (l + 1) * M
            rewards = torch.tensor(rewards, dtype=torch.float64)
            self.log_rewards(objective_evaluations=objective_evaluations, rewards=rewards, extra={"step": l})
            self.log_responses(objective_evaluations=objective_evaluations, rewards=rewards, responses=responses, prompts=prompts)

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
        "Bayesian optimization of β over the most recent distinct prompts.",
    )
    FLAGS(sys.argv)
    trainer = Trainer(FLAGS.config)
    trainer.run()

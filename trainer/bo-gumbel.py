"""Run python trainer/bo-gumbel.py --config config/bo-gumbel.py for batch UCB over fixed Gumbel noise."""

import math
import sys

import torch
import wandb
from absl import flags
from ml_collections import config_flags

from trainer.base import BaseTrainer
from trainer.bo import normalize_rewards

FLAGS = flags.FLAGS


class BayesianOptimizer:
    """Full-space GP on Gaussian vectors of radius sqrt(d), stored divided by sqrt(d)."""

    def __init__(self, d: int, noise_variance: float, kappa: float, num_starts: int):
        self.d = d
        self.noise_variance = noise_variance
        self.kappa = kappa
        self.num_starts = num_starts
        self.X = torch.empty(0, d, dtype=torch.float64)
        self.rewards = []
        self.Y = torch.empty(0, dtype=torch.float64)

    def observe(self, batch, rewards):
        """Records actual rewards and restandardizes all observations in this prompt."""
        if len(batch) != len(rewards):
            raise ValueError("Expected one reward per noise vector")
        for reward in rewards:
            self.rewards.append(float(reward))
            self.Y = normalize_rewards(self.rewards)
        self.X = torch.cat([self.X, batch])

    def maximize_ucb(self, X, gram):
        """Optimizes UCB with pending points included only in the posterior variance."""
        n = len(self.rewards)
        kernel = (gram - 1).exp()  # RBF on unit vectors, since -||x-y||²/2 = x·y - 1.
        kernel.diagonal().add_(self.noise_variance)
        L = torch.linalg.cholesky(kernel)
        alpha = torch.cholesky_solve(self.Y[:, None], L[:n, :n]).flatten()

        # UCB depends only on projections onto X. One orthogonal direction suffices
        # for the remaining norm, so optimize in the span of X and one random vector.
        direction = torch.nn.functional.normalize(torch.randn(self.d, dtype=X.dtype), dim=0)
        cross = X @ direction
        G = torch.nn.functional.pad(gram, (0, 1, 0, 1), value=1.)
        G[-1, :-1] = G[:-1, -1] = cross
        weights = torch.randn(self.num_starts, len(G), dtype=X.dtype, requires_grad=True)
        optimizer = torch.optim.Adam([weights], lr=0.1, maximize=True)
        best = -math.inf
        for _ in range(30):
            optimizer.zero_grad()
            dots = weights @ G
            norm = (dots * weights).sum(1, keepdim=True).clamp_min(1e-16).sqrt()
            k = (dots[:, :-1] / norm - 1).exp()
            mean = k[:, :n] @ alpha
            v = torch.linalg.solve_triangular(L, k.T, upper=False)
            ucb = mean + self.kappa * (1 - v.square().sum(0)).clamp_min(1e-12).sqrt()
            value, index = ucb.detach().max(0)
            if value.item() > best:
                best = value.item()
                w = weights[index].detach().clone()
            ucb.sum().backward()
            optimizer.step()
        return torch.nn.functional.normalize(w[:-1] @ X + w[-1] * direction, dim=0)

    def propose(self, size: int) -> torch.Tensor:
        """Selects a batch by Kriging Believer, starting with a random prior maximizer."""
        n = len(self.X)
        X = self.X.new_empty(n + size, self.d)
        X[:n] = self.X
        gram = torch.eye(n + size, dtype=X.dtype)
        gram[:n, :n] = self.X @ self.X.T
        for i in range(n, n + size):
            if i:
                X[i] = self.maximize_ucb(X[:i], gram[:i, :i])
            else:
                X[i] = torch.nn.functional.normalize(torch.randn(self.d, dtype=X.dtype), dim=0)
            gram[i, :i] = gram[:i, i] = X[:i] @ X[i]
        return X[n:].clone()


class Trainer(BaseTrainer):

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

    def run_bo_step(self, prompt, d):
        """Fits a fresh GP for one prompt over K batches of B completions."""
        bo = BayesianOptimizer(d, **self.config.bo)
        responses = []
        for _ in range(self.config.K):
            batch = bo.propose(self.config.B)
            noise = -torch.log(-torch.special.log_ndtr(batch * math.sqrt(d)))
            outputs = self.client.gumbel_generate(prompt, noise.tolist())
            bo.observe(batch, self.task.evaluate(outputs))
            responses.extend(outputs)
        return responses, bo.rewards

    def run(self):
        """Conditions each outer step on the last successful step's best distinct examples."""
        d = self.client.gumbel_vocab_size()
        prompt = self.task.prompt()
        for l in range(self.config.L):
            responses, rewards = self.run_bo_step(prompt, d)
            dataset = [(r, v) for r, v in zip(responses, rewards, strict=True) if math.isfinite(v)]
            rewards = torch.tensor(rewards, dtype=torch.float64)
            count = (l + 1) * self.config.M
            self.log_rewards(count, rewards, extra={"step": l})
            self.log_responses(count, rewards, responses, [prompt] * len(responses))
            examples = self.select_in_contexts(dataset)
            if examples:
                prompt = self.task.prompt_with_rewards([r for r, _ in examples], [v for _, v in examples])
        wandb.finish()


if __name__ == "__main__":
    config_flags.DEFINE_config_file("config", "config/bo-gumbel.py", "Batch UCB over fixed Gumbel noise.")
    FLAGS(sys.argv)
    Trainer(FLAGS.config).run()

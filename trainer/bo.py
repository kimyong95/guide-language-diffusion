"""Searches config.task.name's programs toward a higher reward by batch Bayesian optimization of the weights w of the
per-token product Π_i p_i^w_i of a pool of config.N prompts, with config.model.name inside SGLang, no training.

The search starts from config.M · config.L_inner samples of the task's prompt under RAW_SAMPLING_PARAMS, sampled again
until there are config.N · config.E distinct responses of finite reward. Each of config.L_outer outer steps rebuilds
the pool from the N·E best distinct responses so far: prompt i conditions on those of ranks E(i-1)+1, ..., Ei. Then
config.L_inner inner steps each propose config.M weights w on the sphere {w : Σ_i w_i = 1, Σ_i w_i² = N}, sample the
product of each at config.temperature, 0 decoding greedily, in one group_generate call, and evaluate each response once.

The first inner step takes the initial_points; the rest maximize μ + κσ of a GP over w in turn, its mean conditioned
on the outer step's valid evaluations and its variance on all of them and on the inner step's weights proposed so far
(GP-BUCB, Desautels et al., 2014), so a failed or pending w lowers the variance at its w without changing the mean.

Each inner step logs every reward and response to wandb, -inf and "" included, and each w with its pool and reward.

Usage: CUDA_VISIBLE_DEVICES=2,3 PYTHONPATH=. python trainer/bo.py --config config/bo.py
"""

import math
import sys

import scipy.optimize
import torch
import wandb
from absl import flags
from ml_collections import config_flags

from trainer.base import BaseTrainer

FLAGS = flags.FLAGS
RAW_SAMPLING_PARAMS = {"temperature": 1.0, "top_p": 1.0, "top_k": -1, "min_p": 0.0, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0}


def kernel(X1, X2, length_scale):
    """RBF kernel of unit variance.

    Args:
        X1: (A, N) float64
        X2: (B, N) float64
        length_scale: float

    Returns:
        (A, B) float64
    """
    return torch.exp(-torch.cdist(X1, X2).square() / (2 * length_scale ** 2))


def cholesky(A):
    """The lower Cholesky factor of A, with the least jitter of 0, 1e-8, 1e-6, ... on the diagonal that succeeds.

    Args:
        A: (B, B) float64, symmetric positive semi-definite up to rounding

    Returns:
        (B, B) float64
    """
    eye = torch.eye(len(A), dtype=A.dtype)
    for jitter in [0.0, 1e-8, 1e-6, 1e-4, 1e-2]:
        L, info = torch.linalg.cholesky_ex(A + jitter * eye)
        if info == 0:
            return L
    raise torch.linalg.LinAlgError("matrix is not positive semi-definite")


def project_sphere(W):
    """Each row's Euclidean projection onto {w : Σ_i w_i = 1, Σ_i w_i² = N}, the sphere of radius √(N - 1/N) about 1/N
    in the plane Σ_i w_i = 1.

    Args:
        W: (B, N) float64, rows not all equal

    Returns:
        (B, N) float64
    """
    N = W.shape[-1]
    U = W - W.mean(-1, keepdim=True)
    return 1 / N + math.sqrt(N - 1 / N) * U / U.norm(dim=-1, keepdim=True).clamp(min=1e-12)


def initial_points(N):
    """An outer step's first weights: project_sphere of ±e_i, toward and away from each prompt alone.

    Returns:
        (2N, N) float64
    """
    eye = torch.eye(N, dtype=torch.float64)
    return project_sphere(torch.cat([eye, -eye]))


def sphere_candidates(N, num_candidates):
    """num_candidates uniform points on the sphere and its initial_points.

    Returns:
        (num_candidates + 2N, N) float64
    """
    W = project_sphere(torch.randn(num_candidates, N, dtype=torch.float64))
    return torch.cat([W, initial_points(N)])


class Posterior:
    """GP posterior under a standard Gaussian prior, its mean conditioned on the valid observations and its variance on
    all observations, valid, failed and pending.

    The valid rewards are standardized to zero mean and unit variance over the valid observations.
    """

    def __init__(self, W_valid, y_valid, W_all, length_scale, noise_variance, kappa):
        """
        Args:
            W_valid: (S, N) float64, the valid observations' weights
            y_valid: (S) float64, their rewards
            W_all: (S + F, N) float64, every observation's weights, failed and pending ones included, nonempty
            length_scale: float, the kernel's
            noise_variance: float, added to the kernel's diagonal
            kappa: float, the UCB's multiple of the standard deviation
        """
        self.W_valid, self.W_all, self.length_scale, self.kappa = W_valid, W_all, length_scale, kappa
        if len(y_valid):
            std = y_valid.std(unbiased=False)
            y_tilde = (y_valid - y_valid.mean()) / (std if std > 0 else 1.0)
            L_valid = cholesky(kernel(W_valid, W_valid, length_scale) + noise_variance * torch.eye(len(W_valid), dtype=torch.float64))
            self.alpha = torch.cholesky_solve(y_tilde[:, None], L_valid)[:, 0]
        self.L_all = cholesky(kernel(W_all, W_all, length_scale) + noise_variance * torch.eye(len(W_all), dtype=torch.float64))

    def mean(self, W):
        """The posterior mean μ_S at each row of W.

        Args:
            W: (B, N) float64

        Returns:
            (B) float64
        """
        return kernel(W, self.W_valid, self.length_scale) @ self.alpha if len(self.W_valid) else torch.zeros(len(W), dtype=torch.float64)

    def ucb(self, W):
        """μ_S + kappa σ_{S∪F} at each row of W.

        Args:
            W: (B, N) float64

        Returns:
            (B) float64
        """
        V = torch.linalg.solve_triangular(self.L_all, kernel(self.W_all, W, self.length_scale), upper=False)
        var = (1 - V.square().sum(0)).clamp(min=1e-12)
        return self.mean(W) + self.kappa * var.sqrt()


def maximize_ucb(posterior, N, num_candidates, num_starts):
    """The sphere's point of the highest UCB: the best num_starts of sphere_candidates, each refined by L-BFGS-B
    over the unconstrained reparameterization u ↦ UCB(project_sphere(u)).

    Args:
        posterior: Posterior
        N: int, the number of prompts

    Returns:
        (N) float64
    """
    W = sphere_candidates(N, num_candidates)
    starts = W[posterior.ucb(W).topk(num_starts).indices]

    def objective(u):
        u = torch.tensor(u, dtype=torch.float64, requires_grad=True)
        neg_ucb = -posterior.ucb(project_sphere(u[None]))[0]
        grad, = torch.autograd.grad(neg_ucb, u)
        return neg_ucb.item(), grad.numpy()

    candidates = []
    for w0 in starts:
        result = scipy.optimize.minimize(objective, w0.numpy(), method="L-BFGS-B", jac=True)
        candidates.append(torch.tensor(result.x, dtype=torch.float64))
    W = project_sphere(torch.stack(candidates))
    return W[posterior.ucb(W).argmax()]


class Trainer(BaseTrainer):

    def __init__(self, config):
        super().__init__(config)
        self.weight_table = wandb.Table(columns=["idx", "w", "pool", "reward", "objective-evaluations", "l_outer", "l_inner"], log_mode="INCREMENTAL")

    def setup_pipeline(self, **kwargs):
        """BaseTrainer's pipeline, sampling under RAW_SAMPLING_PARAMS at config.temperature, 0 greedy."""
        super().setup_pipeline(**kwargs)
        self.pipeline.sampling_params = {**RAW_SAMPLING_PARAMS, "temperature": self.config.temperature}

    def update_ranked(self, responses: list[str], rewards: list[float]):
        """Records each response of finite reward in self.ranked under its stripped response, keeping the
        highest-rewarded copy.

        Args:
            responses: list (B) of str
            rewards: list (B) of float
        """
        for response, reward in zip(responses, rewards):
            if math.isfinite(reward) and reward > self.ranked.get(response.strip(), (None, -math.inf))[1]:
                self.ranked[response.strip()] = (response, reward)

    def ranked_pool(self) -> list:
        """The pool of N prompts' in-context responses: prompt i's are the distinct responses so far of ranks
        E(i-1)+1, ..., Ei, best first.

        Returns:
            list (N) of list (E) of (str, float)
        """
        N, E = self.config.N, self.config.E
        items = sorted(self.ranked.values(), key=lambda item: item[1], reverse=True)
        return [items[i * E:(i + 1) * E] for i in range(N)]

    def propose(self, l_inner: int, W_history: torch.Tensor, y_history: torch.Tensor) -> list:
        """The inner step's config.M weights: the initial_points on the first inner step, else GP-BUCB's.

        Args:
            l_inner: int, the inner step
            W_history: (S, N) float64, the outer step's evaluated weights
            y_history: (S) float64, their rewards, -inf for a failed response

        Returns:
            list (config.M) of (N) float64
        """
        N, M, cfg = self.config.N, self.config.M, self.config.bo
        if l_inner == 0:
            W_init = initial_points(N)
            return list(W_init[torch.arange(M) % len(W_init)])
        valid = y_history.isfinite()
        W_batch = []
        while len(W_batch) < M:
            W_all = torch.cat([W_history, torch.stack(W_batch)]) if W_batch else W_history
            posterior = Posterior(W_history[valid], y_history[valid], W_all, math.sqrt(N), cfg.noise_variance, cfg.kappa)
            W_batch.append(maximize_ucb(posterior, N, cfg.num_candidates, cfg.num_starts))
        return W_batch

    def run(self):
        """Samples the initial responses, then runs config.L_outer outer steps, each rebuilding the pool from the best
        responses so far and running config.L_inner inner steps of batch Bayesian optimization over w."""
        task, N, E, M = self.task, self.config.N, self.config.E, self.config.M
        self.ranked = {}
        objective_evaluations = 0
        while len(self.ranked) < N * E:
            prompts = [task.prompt()] * (M * self.config.L_inner)
            responses = self.pipeline.generate(prompts, sampling_params=RAW_SAMPLING_PARAMS)
            rewards = task.evaluate(responses)
            self.update_ranked(responses, rewards)
            objective_evaluations += len(prompts)
            self.log_rewards(objective_evaluations=objective_evaluations, rewards=torch.tensor(rewards, dtype=torch.float64), extra={"l_outer": -1})
            self.log_responses(objective_evaluations=objective_evaluations, rewards=torch.tensor(rewards, dtype=torch.float64), responses=responses, prompts=prompts)

        for l_outer in range(self.config.L_outer):
            pool = self.ranked_pool()
            prompts = [task.prompt_with_rewards([response for response, _ in in_contexts], [reward for _, reward in in_contexts]) for in_contexts in pool]
            pool_rewards = [[reward for _, reward in in_contexts] for in_contexts in pool]
            W_history = torch.zeros(0, N, dtype=torch.float64)
            y_history = torch.zeros(0, dtype=torch.float64)
            for l_inner in range(self.config.L_inner):
                W_batch = self.propose(l_inner, W_history, y_history)
                responses = self.pipeline.group_generate([prompts] * M, [w.tolist() for w in W_batch], mode="product")
                rewards = task.evaluate(responses)
                self.update_ranked(responses, rewards)
                W_history = torch.cat([W_history, torch.stack(W_batch)])
                y_history = torch.cat([y_history, torch.tensor(rewards, dtype=torch.float64)])

                objective_evaluations += M
                for idx, (w, reward) in enumerate(zip(W_batch, rewards)):
                    self.weight_table.add_data(idx, w.tolist(), pool_rewards, reward, objective_evaluations, l_outer, l_inner)
                extra = {"l_outer": l_outer, "l_inner": l_inner, "pool-reward-best": pool_rewards[0][0], "pool-reward-worst": pool_rewards[-1][-1]}
                self.log_rewards(objective_evaluations=objective_evaluations, rewards=torch.tensor(rewards, dtype=torch.float64), extra=extra)
                self.log_responses(objective_evaluations=objective_evaluations, rewards=torch.tensor(rewards, dtype=torch.float64), responses=responses, prompts=[None] * M, extra={"weights": self.weight_table})

        wandb.finish()


if __name__ == "__main__":
    config_flags.DEFINE_config_file("config", "config/bo.py", "Batch Bayesian optimization over the product weights of a prompt pool configuration.")
    FLAGS(sys.argv)
    trainer = Trainer(FLAGS.config)
    trainer.run()

"""Searches config.task.name's responses toward a higher reward by sequential (one sample per step) Bayesian
optimization over the unit zero-sum direction u of the per-token product Π_i p_i^{w_i}, with w = 1/N + √(N - 1/N) · u
for a pool of config.N prompts that updates gradually one prompt at a time.

The search starts by sampling config.init_samples responses under RAW_SAMPLING_PARAMS until there are config.N · config.E
distinct responses of finite reward, which form the initial pool. Each prompt p_i in the pool is evaluated once by
greedy sampling to measure its expected reward r_i^{prior}.

The surrogate is a non-parametric GP over U = {u ∈ R^N : Σ_i u_i = 0, ‖u‖_2 = 1} with spherical RBF kernel
k(u, u') = exp(-(1 - u·u') / l²) and prior mean m_0(u) = √(1 - 1/N) · u · r̃^{prior} (so m_0(e_i) equals prompt i's
centered standardized expected reward). Upon every observation, valid rewards are re-normalized to zero mean and unit
variance. The posterior mean conditions only on valid evaluations while the posterior variance conditions on all
evaluations (valid and failed), so a failed u lowers variance at its location without biasing the mean.

After at least config.T grace steps since the last pool update, the best untried unused response (or bundle of config.E
responses) is formatted into a candidate prompt and evaluated once greedily to obtain its expected reward. If it
strictly beats the pool prompt with the lowest expected reward — arg min_i r_i^{prior} — that single prompt is evicted
and replaced, and past GP observations are projected onto the surviving (N - 1)-prompt subspace {u ∈ U : u_k = 0} with
noise variance inflated inversely with surviving squared norm (dropping observations aligned with the evicted slot).

Usage: CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python trainer/bo-sequential.py --config config/bo-sequential.py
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
RAW_SAMPLING_PARAMS = {
    "temperature": 1.0,
    "top_p": 1.0,
    "top_k": -1,
    "min_p": 0.0,
    "presence_penalty": 0.0,
    "frequency_penalty": 0.0,
    "repetition_penalty": 1.0,
}


def kernel(U1, U2, length_scale):
    """Spherical RBF kernel of unit variance: exp(-(1 - u1·u2) / l²) = exp(-‖u1 - u2‖² / (2 l²)) for unit vectors.

    Args:
        U1: (A, N) float64, unit-norm rows
        U2: (B, N) float64, unit-norm rows
        length_scale: float

    Returns:
        (A, B) float64
    """
    return torch.exp(-(1.0 - U1 @ U2.T) / (length_scale ** 2))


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


def project_unit(U):
    """Each row's Euclidean projection onto the unit zero-sum sphere U = {u : Σ_i u_i = 0, ‖u‖_2 = 1}.

    Args:
        U: (B, N) float64, rows not all equal

    Returns:
        (B, N) float64
    """
    U = U - U.mean(-1, keepdim=True)
    return U / U.norm(dim=-1, keepdim=True).clamp(min=1e-12)


def weights_from_u(U):
    """Maps u ∈ U to product weights w = 1/N + √(N - 1/N) · u on {w : Σ_i w_i = 1, Σ_i w_i² = N}.

    Args:
        U: (..., N) float64

    Returns:
        (..., N) float64
    """
    N = U.shape[-1]
    return 1.0 / N + math.sqrt(N - 1.0 / N) * U


def initial_points(N):
    """The 2N canonical directions toward and away from each prompt alone: project_unit(±e_i).

    Returns:
        (2N, N) float64
    """
    eye = torch.eye(N, dtype=torch.float64)
    return project_unit(torch.cat([eye, -eye]))


def sphere_candidates(N, num_candidates):
    """num_candidates uniform points on U and the 2N canonical initial_points.

    Returns:
        (num_candidates + 2N, N) float64
    """
    U = project_unit(torch.randn(num_candidates, N, dtype=torch.float64))
    return torch.cat([U, initial_points(N)])


def evict_and_project(U_history, y_history, noise_history, evict_idx, min_surviving_energy, shift_noise, max_noise_variance):
    """Projects past GP observations onto the surviving (N - 1)-prompt subspace {u ∈ U : u_k = 0} after evicting slot k.

    Each stored u_t is decomposed orthogonally along e_k and the surviving subspace. Its surviving component has squared
    norm energy_t = 1 - (N / (N - 1)) u_{t,k}². Observations with energy_t < min_surviving_energy (e.g. ±e_k) are
    dropped; surviving observations are renormalized to unit length with coordinate k set to 0, and their observation
    noise variance is inflated to noise_t / energy_t + shift_noise (dropping entries above max_noise_variance).

    Args:
        U_history: (H, N) float64
        y_history: (H) float64
        noise_history: (H) float64
        evict_idx: int, slot k ∈ {0, ..., N - 1} being replaced
        min_surviving_energy: float
        shift_noise: float
        max_noise_variance: float

    Returns:
        tuple of (U_proj, y_proj, noise_proj)
    """
    N = U_history.shape[-1]
    if len(U_history) == 0 or N <= 2:
        return (
            torch.zeros(0, N, dtype=U_history.dtype),
            torch.zeros(0, dtype=y_history.dtype),
            torch.zeros(0, dtype=noise_history.dtype),
        )
    mask = torch.arange(N) != evict_idx
    U_surv = U_history[:, mask]
    V_surv = U_surv - U_surv.mean(-1, keepdim=True)
    energy = V_surv.square().sum(-1)
    new_noise = noise_history / energy.clamp(min=1e-12) + shift_noise
    keep = (energy >= min_surviving_energy) & (new_noise <= max_noise_variance)
    if not keep.any():
        return (
            torch.zeros(0, N, dtype=U_history.dtype),
            torch.zeros(0, dtype=y_history.dtype),
            torch.zeros(0, dtype=noise_history.dtype),
        )
    V_unit = V_surv[keep] / energy[keep].sqrt()[:, None]
    U_proj = torch.zeros(int(keep.sum()), N, dtype=U_history.dtype)
    U_proj[:, mask] = V_unit
    return U_proj, y_history[keep], new_noise[keep]


def sanitize_prior_rewards(expected_rewards):
    """Converts expected_rewards to a finite float64 tensor, replacing non-finite entries with min(finite) - 1.0."""
    r = torch.tensor(expected_rewards, dtype=torch.float64)
    finite = r.isfinite()
    if not finite.any():
        return torch.zeros_like(r)
    fallback = r[finite].min() - 1.0
    return torch.where(finite, r, fallback)


class Posterior:
    """Non-parametric spherical RBF GP posterior over U with a linear prior mean derived from each prompt's greedy
    expected reward.

    Valid rewards are re-normalized to zero mean and unit variance at construction, and the prompt expected rewards are
    standardized on the same scale so the prior mean m_0(u) = √(1 - 1/N) · u · r̃^{prior} matches the GP's units
    (evaluating to prompt i's centered standardized expected reward at canonical direction e_i). The posterior mean
    conditions only on valid observations while the posterior variance conditions on all observations (valid and failed).
    """

    def __init__(self, U_valid, y_valid, noise_valid, U_all, noise_all, expected_rewards, length_scale, kappa):
        """
        Args:
            U_valid: (S, N) float64, valid observations' directions on U
            y_valid: (S) float64, their finite rewards
            noise_valid: (S) float64, their observation noise variances
            U_all: (S + F, N) float64, all observations' directions on U (valid and failed)
            noise_all: (S + F) float64, their observation noise variances
            expected_rewards: sequence (N) of float, greedy expected reward of each pool prompt
            length_scale: float, spherical RBF kernel length scale
            kappa: float, UCB exploration multiplier
        """
        self.U_valid = U_valid
        self.U_all = U_all
        self.length_scale = length_scale
        self.kappa = kappa
        N = len(expected_rewards)
        self.prior_scale = math.sqrt(1.0 - 1.0 / N) if N > 1 else 1.0

        r_prior = sanitize_prior_rewards(expected_rewards)
        if len(y_valid):
            y_mean = y_valid.mean()
            y_std = y_valid.std(unbiased=False)
            scale = y_std if y_std > 0 else (r_prior.std(unbiased=False) if r_prior.std(unbiased=False) > 0 else torch.tensor(1.0, dtype=torch.float64))
            y_tilde = (y_valid - y_mean) / scale
            self.r_prior_tilde = (r_prior - y_mean) / scale
            residual = y_tilde - self.prior_mean(U_valid)
            K_valid = kernel(U_valid, U_valid, length_scale) + torch.diag(noise_valid)
            L_valid = cholesky(K_valid)
            self.alpha = torch.cholesky_solve(residual[:, None], L_valid)[:, 0]
        else:
            r_std = r_prior.std(unbiased=False)
            self.r_prior_tilde = (r_prior - r_prior.mean()) / (r_std if r_std > 0 else 1.0)
        if len(U_all):
            K_all = kernel(U_all, U_all, length_scale) + torch.diag(noise_all)
            self.L_all = cholesky(K_all)

    def prior_mean(self, U):
        """Linear prior mean m_0(u) = √(1 - 1/N) · u · r̃^{prior} at each row of U.

        Args:
            U: (B, N) float64

        Returns:
            (B) float64
        """
        return self.prior_scale * (U @ self.r_prior_tilde)

    def mean(self, U):
        """Posterior mean μ_S at each row of U.

        Args:
            U: (B, N) float64

        Returns:
            (B) float64
        """
        m0 = self.prior_mean(U)
        if not len(self.U_valid):
            return m0
        return m0 + kernel(U, self.U_valid, self.length_scale) @ self.alpha

    def std(self, U):
        """Posterior standard deviation σ_{S∪F} at each row of U.

        Args:
            U: (B, N) float64

        Returns:
            (B) float64
        """
        if not len(self.U_all):
            return torch.ones(len(U), dtype=torch.float64)
        V = torch.linalg.solve_triangular(self.L_all, kernel(self.U_all, U, self.length_scale), upper=False)
        return (1.0 - V.square().sum(0)).clamp(min=1e-12).sqrt()

    def ucb(self, U):
        """μ_S + kappa · σ_{S∪F} at each row of U.

        Args:
            U: (B, N) float64

        Returns:
            (B) float64
        """
        return self.mean(U) + self.kappa * self.std(U)


def maximize_ucb(posterior, N, num_candidates, num_starts):
    """The point on U of the highest UCB: the best num_starts of sphere_candidates, each refined by L-BFGS-B over the
    unconstrained reparameterization v ↦ UCB(project_unit(v)).

    Args:
        posterior: Posterior
        N: int, pool size
        num_candidates: int
        num_starts: int

    Returns:
        (N) float64, unit zero-sum vector on U
    """
    U = sphere_candidates(N, num_candidates)
    starts = U[posterior.ucb(U).topk(min(num_starts, len(U))).indices]

    def objective(v):
        v = torch.tensor(v, dtype=torch.float64, requires_grad=True)
        neg_ucb = -posterior.ucb(project_unit(v[None]))[0]
        grad, = torch.autograd.grad(neg_ucb, v)
        return neg_ucb.item(), grad.numpy()

    candidates = []
    for u0 in starts:
        result = scipy.optimize.minimize(objective, u0.numpy(), method="L-BFGS-B", jac=True)
        candidates.append(torch.tensor(result.x, dtype=torch.float64))
    U_refined = project_unit(torch.stack(candidates))
    return U_refined[posterior.ucb(U_refined).argmax()]


class Trainer(BaseTrainer):

    def __init__(self, config):
        super().__init__(config)
        self.weight_table = wandb.Table(
            columns=["step", "u", "w", "pool", "expected-rewards", "reward", "objective-evaluations", "pool-updates", "evicted-idx", "history-size"],
            log_mode="INCREMENTAL",
        )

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
            key = response.strip()
            if math.isfinite(reward) and reward > self.ranked.get(key, (None, -math.inf))[1]:
                self.ranked[key] = (response, reward)

    def build_prompt(self, slot_items: list[tuple[str, float]]) -> str:
        """Builds one pool prompt from its list of E (response, reward) pairs."""
        return self.task.prompt_with_rewards([r for r, _ in slot_items], [y for _, y in slot_items])

    def best_unused_slot(self) -> list[tuple[str, float]] | None:
        """The highest-rewarded config.E distinct responses not yet tried as a pool prompt, or None if fewer than E."""
        unused = [item for key, item in self.ranked.items() if key not in self.tried_in_pool]
        if len(unused) < self.config.E:
            return None
        unused.sort(key=lambda item: item[1], reverse=True)
        return unused[:self.config.E]

    def build_posterior(self, U_history, y_history, noise_history, expected_rewards) -> Posterior:
        """Builds the current spherical RBF GP Posterior with greedy expected-reward prior mean."""
        cfg = self.config.bo
        valid = y_history.isfinite()
        return Posterior(
            U_history[valid],
            y_history[valid],
            noise_history[valid],
            U_history,
            noise_history,
            expected_rewards,
            cfg.length_scale,
            cfg.kappa,
        )

    def record_responses(self, objective_evaluations: int, rewards: list[float], responses: list[str], prompts: list[str | None]):
        """Appends responses to self.response_table without triggering an immediate wandb upload."""
        for idx, (response, reward, prompt) in enumerate(zip(responses, rewards, prompts)):
            self.response_table.add_data(idx, prompt, response, float(reward), objective_evaluations)

    def flush_tables(self, objective_evaluations: int):
        """Flushes the incremental responses and weights tables to wandb."""
        wandb.log({
            "objective-evaluations": objective_evaluations,
            "responses": self.response_table,
            "weights": self.weight_table,
        })

    def run(self):
        """Bootstraps the initial pool, evaluates each prompt's greedy expected reward as the prior, then runs config.L
        sequential single-sample BO steps over U with gradual expected-reward eviction after at least config.T grace steps."""
        task, N, E, T, cfg = self.task, self.config.N, self.config.E, self.config.T, self.config.bo
        greedy_params = {**RAW_SAMPLING_PARAMS, "temperature": 0.0}
        self.ranked = {}
        self.tried_in_pool = set()
        objective_evaluations = 0

        while len(self.ranked) < N * E:
            prompts = [task.prompt()] * self.config.init_samples
            responses = self.pipeline.generate(prompts, sampling_params=RAW_SAMPLING_PARAMS)
            rewards = task.evaluate(responses)
            self.update_ranked(responses, rewards)
            objective_evaluations += len(prompts)
            rewards_tensor = torch.tensor(rewards, dtype=torch.float64)
            self.log_rewards(objective_evaluations=objective_evaluations, rewards=rewards_tensor, extra={"step": -2, "pool-updates": 0})
            self.record_responses(objective_evaluations, rewards, responses, prompts)

        items = sorted(self.ranked.values(), key=lambda item: item[1], reverse=True)
        pool = [items[i * E:(i + 1) * E] for i in range(N)]
        for slot in pool:
            for resp, _ in slot:
                self.tried_in_pool.add(resp.strip())
        prompts = [self.build_prompt(slot) for slot in pool]
        pool_rewards = [[y for _, y in slot] for slot in pool]

        # One greedy sample per initial prompt distribution as the expected-reward prior.
        prior_responses = self.pipeline.generate(prompts, sampling_params=greedy_params)
        expected_rewards = task.evaluate(prior_responses)
        self.update_ranked(prior_responses, expected_rewards)
        objective_evaluations += N
        self.log_rewards(
            objective_evaluations=objective_evaluations,
            rewards=torch.tensor(expected_rewards, dtype=torch.float64),
            extra={
                "step": -1,
                "pool-updates": 0,
                "expected-reward-best": max(expected_rewards),
                "expected-reward-worst": min(expected_rewards),
            },
        )
        self.record_responses(objective_evaluations, expected_rewards, prior_responses, prompts)
        self.flush_tables(objective_evaluations)

        U_history = torch.zeros(0, N, dtype=torch.float64)
        y_history = torch.zeros(0, dtype=torch.float64)
        noise_history = torch.zeros(0, dtype=torch.float64)

        pool_updates = 0
        steps_since_update = 0

        print(
            f"[init] evals={objective_evaluations} pool_rewards={pool_rewards} "
            f"expected_rewards={[round(x, 4) for x in expected_rewards]}",
            flush=True,
        )

        for step in range(self.config.L):
            posterior = self.build_posterior(U_history, y_history, noise_history, expected_rewards)
            u = maximize_ucb(posterior, N, cfg.num_candidates, cfg.num_starts)

            w = weights_from_u(u)
            responses = self.pipeline.group_generate([prompts], [w.tolist()], mode="product")
            rewards = task.evaluate(responses)
            reward = rewards[0]
            self.update_ranked(responses, rewards)

            U_history = torch.cat([U_history, u[None]])
            y_history = torch.cat([y_history, torch.tensor([reward], dtype=torch.float64)])
            noise_history = torch.cat([noise_history, torch.tensor([cfg.noise_variance], dtype=torch.float64)])
            objective_evaluations += 1
            steps_since_update += 1
            self.record_responses(objective_evaluations, rewards, responses, [None])

            evicted_idx = -1
            if steps_since_update >= T:
                new_slot = self.best_unused_slot()
                if new_slot is not None:
                    for resp, _ in new_slot:
                        self.tried_in_pool.add(resp.strip())
                    new_prompt = self.build_prompt(new_slot)
                    cand_responses = self.pipeline.generate([new_prompt], sampling_params=greedy_params)
                    cand_rewards = task.evaluate(cand_responses)
                    cand_expected = cand_rewards[0]
                    self.update_ranked(cand_responses, cand_rewards)
                    objective_evaluations += 1
                    self.record_responses(objective_evaluations, cand_rewards, cand_responses, [new_prompt])
                    if math.isfinite(cand_expected):
                        self.log_best_so_far_rewards = max(self.log_best_so_far_rewards, cand_expected)

                    worst_idx = min(range(N), key=lambda i: expected_rewards[i])
                    if cand_expected > expected_rewards[worst_idx]:
                        old_expected = expected_rewards[worst_idx]
                        evicted_idx = worst_idx
                        pool[evicted_idx] = new_slot
                        prompts[evicted_idx] = new_prompt
                        pool_rewards[evicted_idx] = [y for _, y in new_slot]
                        expected_rewards[evicted_idx] = cand_expected
                        U_history, y_history, noise_history = evict_and_project(
                            U_history,
                            y_history,
                            noise_history,
                            evicted_idx,
                            cfg.min_surviving_energy,
                            cfg.shift_noise,
                            cfg.max_noise_variance,
                        )
                        pool_updates += 1
                        steps_since_update = 0
                        print(
                            f"[step {step}] EVICT slot={evicted_idx} "
                            f"(exp_rew={old_expected:.4f} -> {cand_expected:.4f}, "
                            f"new_slot_rew={[round(y, 4) for _, y in new_slot]}, "
                            f"kept_history={len(U_history)}, updates={pool_updates})",
                            flush=True,
                        )
                    else:
                        print(
                            f"[step {step}] REJECT candidate "
                            f"(cand_exp={cand_expected:.4f} <= worst_exp={expected_rewards[worst_idx]:.4f}, "
                            f"slot_rew={[round(y, 4) for _, y in new_slot]})",
                            flush=True,
                        )

            flat_pool_rewards = [y for slot in pool_rewards for y in slot]
            self.weight_table.add_data(
                step,
                u.tolist(),
                w.tolist(),
                [list(slot) for slot in pool_rewards],
                list(expected_rewards),
                reward,
                objective_evaluations,
                pool_updates,
                evicted_idx,
                len(U_history),
            )
            rewards_tensor = torch.tensor([reward], dtype=torch.float64)
            extra = {
                "step": step,
                "pool-updates": pool_updates,
                "steps-since-update": steps_since_update,
                "history-size": len(U_history),
                "evicted-idx": evicted_idx,
                "pool-reward-best": max(flat_pool_rewards),
                "pool-reward-worst": min(flat_pool_rewards),
                "expected-reward-best": max(expected_rewards),
                "expected-reward-worst": min(expected_rewards),
            }
            self.log_rewards(objective_evaluations=objective_evaluations, rewards=rewards_tensor, extra=extra)
            if (step + 1) % self.config.log_table_every == 0 or step == self.config.L - 1:
                self.flush_tables(objective_evaluations)
            if step % 20 == 0 or evicted_idx >= 0:
                print(
                    f"[step {step}] evals={objective_evaluations} rew={reward:.4f} "
                    f"best_so_far={self.log_best_so_far_rewards:.4f} "
                    f"exp=[{min(expected_rewards):.3f}, {max(expected_rewards):.3f}] "
                    f"hist={len(U_history)} updates={pool_updates}",
                    flush=True,
                )

        wandb.finish()


if __name__ == "__main__":
    config_flags.DEFINE_config_file(
        "config",
        "config/bo-sequential.py",
        "Sequential single-sample Bayesian optimization with greedy expected-reward prior and gradual pool eviction.",
    )
    FLAGS(sys.argv)
    trainer = Trainer(FLAGS.config)
    trainer.run()

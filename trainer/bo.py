"""Searches for higher rewards by mixing the prompts of the latest steps.

Every step samples config.M = config.B * config.K responses, builds one prompt from the step's top config.E examples
with distinct contexts and rewards, and keeps the config.N most recent distinct prompts (starting with an empty pool).
While accumulating fewer than config.N prompts, a step runs a best-of-n warmup step under the client's default sampling
params—using the task's base prompt before any finite response has been seen, otherwise repeating the prompt built from
the dataset's top 1 to config.E valid examples, keeping the previous finite dataset when a step has no finite
responses—always enrolling each new distinct prompt (sorted ascending by best reward, without recording those
stochastic samples in the BO GPs). Once there are config.N prompts, each outer step implements bo.md: it hot-swaps
prompts while retaining overlapping observations in a union weight space, then runs config.K BO updates of batch size
config.B optimizing mixing weights w directly on the constraint ball B = {w : Σ w_i = 1, (1/N) Σ w_i² ≤ 1} using two
independent GPs (reward-GP + probit validity-GP) with a shared Chordal RBF kernel of length scale √(N - 1/N),
standardized valid reward targets (routing lower outliers with z_MAD < -3.5 to invalid), and Constrained Thompson
Sampling (SCBO) via Matheron's rule with Random Fourier Features (drawing random weights on B for the first BO batch),
greedily decoding each batch (temperature = 0.0) from the product of the prompts' distributions weighted by w, and
enrolls a new prompt (evicting the lowest-reward/oldest) only when its best example's reward strictly improves over the
current pool's max.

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

_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)
_NUM_RFF = 1024


def normalize_rewards(rewards: list[float]) -> torch.Tensor:
    """Standardizes valid rewards to zero mean and unit variance (zeros if empty or all tied)."""
    r = torch.tensor(rewards, dtype=torch.float64)
    if len(r) == 0:
        return r
    r = r - r.mean()
    r_std = r.std(unbiased=False)
    return r / r_std if r_std > 0 else r


def filter_outlier(rewards: list[float], threshold: float = -3.5) -> torch.Tensor:
    """Returns indices of finite lower-tail outliers with Modified Z-score z_MAD < threshold."""
    r = torch.tensor(rewards, dtype=torch.float64)
    is_finite = r.isfinite()
    r_fin = r[is_finite]
    if len(r_fin) < 3:
        return torch.empty(0, dtype=torch.long)
    med = torch.quantile(r_fin, 0.5)
    mad = torch.quantile((r_fin - med).abs(), 0.5)
    if mad <= 0.0:
        return torch.empty(0, dtype=torch.long)
    z_mad = 0.6745 * (r - med) / mad
    return torch.where(is_finite & (z_mad < threshold))[0]


def project_weights(v: torch.Tensor) -> torch.Tensor:
    """Exact orthogonal projection Π_B(v) onto B = {w ∈ R^N : Σ w_i = 1, (1/N) Σ w_i² ≤ 1}."""
    N = v.shape[-1]
    radius = math.sqrt(N - 1.0 / N)
    centered = v - v.mean(-1, keepdim=True)
    scale = (radius / centered.norm(dim=-1, keepdim=True).clamp_min(1e-12)).clamp_max(1.0)
    return 1.0 / N + centered * scale


def sample_weights(num: int, N: int, dtype: torch.dtype) -> torch.Tensor:
    """Samples points in B with uniform direction on the sphere and uniform radius in [0, √(N - 1/N)]."""
    radius = math.sqrt(N - 1.0 / N)
    direction = torch.randn(num, N, dtype=dtype)
    direction = direction - direction.mean(-1, keepdim=True)
    direction = direction / direction.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    radii = radius * torch.rand(num, 1, dtype=dtype)
    return 1.0 / N + radii * direction


def fit_laplace_probit(K: torch.Tensor, m_g: float, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Fits the Laplace approximation for p(c | δ) = Π Φ(s_i (m_g + δ_i)), δ ~ N(0, K).

    Uses damped Newton updates without inverting K (Rasmussen & Williams Algorithm 3.1).

    Returns:
        (gamma, w): probit gradient s_i φ(z_i)/Φ(z_i) and negative Hessian diagonal at the mode
    """
    n = len(s)
    Sigma = 0.5 * (K + K.T)
    Sigma.diagonal().add_(1e-8)
    a = torch.zeros(n, dtype=torch.float64)
    delta = torch.zeros(n, dtype=torch.float64)
    cur = torch.special.log_ndtr(s * (m_g + delta)).sum()

    for _ in range(25):
        z = s * (m_g + delta)
        log_phi = -0.5 * z.square() - _LOG_SQRT_2PI
        log_Phi = torch.special.log_ndtr(z)
        lam = torch.exp((log_phi - log_Phi).clamp_max(700.0))
        z_neg = z.clamp_max(-20.0)
        w = torch.where(z > -20.0, lam * (z + lam), 1.0 - 1.0 / z_neg.square()).clamp(1e-12, 1.0)
        gamma = s * lam

        sw = w.sqrt()
        B = sw[:, None] * Sigma * sw[None, :]
        B = 0.5 * (B + B.T)
        B.diagonal().add_(1.0)
        L_B = torch.linalg.cholesky(B)

        b = w * delta + gamma
        Sb = Sigma @ b
        a_new = b - sw * torch.cholesky_solve((sw * Sb)[:, None], L_B).flatten()
        delta_new = Sigma @ a_new
        delta_prev = delta
        step = 1.0
        for _ in range(10):
            a_try = (1.0 - step) * a + step * a_new
            delta_try = (1.0 - step) * delta + step * delta_new
            val = torch.special.log_ndtr(s * (m_g + delta_try)).sum() - 0.5 * (delta_try * a_try).sum()
            if val >= cur - 1e-12:
                a, delta, cur = a_try, delta_try, val
                break
            step *= 0.5
        if (delta - delta_prev).abs().max().item() < 1e-10:
            break

    z = s * (m_g + delta)
    log_phi = -0.5 * z.square() - _LOG_SQRT_2PI
    log_Phi = torch.special.log_ndtr(z)
    lam = torch.exp((log_phi - log_Phi).clamp_max(700.0))
    z_neg = z.clamp_max(-20.0)
    w = torch.where(z > -20.0, lam * (z + lam), 1.0 - 1.0 / z_neg.square()).clamp(1e-12, 1.0)
    return s * lam, w


class BayesianOptimizer:
    """An independent reward-GP + probit validity-GP optimizer using Constrained Thompson Sampling (SCBO) over B.

    Retained observations are stored by prompt identity so overlapping prompts carry information forward across
    hot-swaps via the union-space Chordal RBF kernel. Reward f is fit on valid non-outlier observations with
    standardized targets and noise variance σ_n²; validity g is fit on all observations (treating non-finite rewards
    and lower outliers with z_MAD < -3.5 as invalid) with a Laplace-approximated probit likelihood and smoothed
    empirical prior mean m_g. Each batch draws independent posterior paths via Matheron's rule with Random Fourier
    Features and selects the best feasible candidate per path.
    """

    def __init__(self, N: int, noise_variance: float, num_candidates: int):
        if N < 2:
            raise ValueError("N must be at least 2")
        if num_candidates < 1:
            raise ValueError("num_candidates must be at least 1")
        self.N = N
        self.length_scale = math.sqrt(N - 1.0 / N)
        self.noise_variance = noise_variance
        self.num_candidates = num_candidates
        self.active_prompts: list[str] = []
        self.obs_weights: list[dict[str, float]] = []
        self.obs_rewards: list[float] = []
        self.fit()

    def kernel(self, W1: torch.Tensor, W2: torch.Tensor, extra_sq: torch.Tensor | None = None) -> torch.Tensor:
        dist_sq = (W1[:, None] - W2).square().sum(-1)
        if extra_sq is not None:
            dist_sq = dist_sq + extra_sq[:, None]
        return torch.exp(-dist_sq / (2.0 * self.length_scale ** 2))

    def set_prompts(self, prompts: list[str]):
        """Hot-swaps the active prompt set (1 ≤ d ≤ N), pruning zero-overlap observations and refitting both GPs."""
        if not (1 <= len(prompts) <= self.N) or len(set(prompts)) != len(prompts):
            raise ValueError(f"Expected 1 to {self.N} distinct prompts")
        if prompts == self.active_prompts:
            return
        self.active_prompts = list(prompts)
        active_set = set(self.active_prompts)
        kept = [
            (w_dict, reward)
            for w_dict, reward in zip(self.obs_weights, self.obs_rewards, strict=True)
            if any(prompt in active_set for prompt in w_dict)
        ]
        self.obs_weights = [w_dict for w_dict, _ in kept]
        self.obs_rewards = [reward for _, reward in kept]
        self.fit()

    def observe(self, batch_w: torch.Tensor, rewards: list[float]):
        """Records a batch of measured rewards for the active prompts and refits both GPs."""
        if not self.active_prompts:
            raise ValueError("Active prompts must be set before observing")
        if len(batch_w) != len(rewards) or batch_w.shape[-1] != len(self.active_prompts):
            raise ValueError("Expected one weight vector of length len(active_prompts) per reward")
        for w, reward in zip(batch_w, rewards, strict=True):
            self.obs_weights.append({prompt: float(val) for prompt, val in zip(self.active_prompts, w.tolist(), strict=True) if val != 0.0})
            self.obs_rewards.append(float(reward))
        self.fit()

    def fit(self):
        """Rebuilds the union-space kernel and caches Cholesky factors for the reward-GP and validity-GP."""
        d = len(self.active_prompts)
        n = len(self.obs_rewards)
        if n == 0:
            self.W_union = torch.empty(0, d, dtype=torch.float64)
            self.W_active = torch.empty(0, d, dtype=torch.float64)
            self.evicted_sq = torch.empty(0, dtype=torch.float64)
            self.K_all = torch.empty(0, 0, dtype=torch.float64)
            self.valid_idx = torch.empty(0, dtype=torch.long)
            self.Y_valid = torch.empty(0, dtype=torch.float64)
            self.L_V = None
            self.m_g = 0.0
            self.gamma_g = torch.empty(0, dtype=torch.float64)
            self.w_g = torch.empty(0, dtype=torch.float64)
            self.L_B = None
            return

        # Active prompts occupy the first d columns so evicted weights slice cleanly.
        prompt_to_col = {prompt: idx for idx, prompt in enumerate(self.active_prompts)}
        for w_dict in self.obs_weights:
            for prompt in w_dict:
                prompt_to_col.setdefault(prompt, len(prompt_to_col))
        W_union = torch.zeros(n, len(prompt_to_col), dtype=torch.float64)
        for i, w_dict in enumerate(self.obs_weights):
            for prompt, val in w_dict.items():
                W_union[i, prompt_to_col[prompt]] = val

        self.W_union = W_union
        self.W_active = W_union[:, :d]
        self.evicted_sq = W_union[:, d:].square().sum(-1)
        K_all = self.kernel(W_union, W_union)
        self.K_all = 0.5 * (K_all + K_all.T)

        is_valid = torch.tensor([math.isfinite(r) for r in self.obs_rewards], dtype=torch.bool)
        is_valid[filter_outlier(self.obs_rewards)] = False
        self.valid_idx = torch.where(is_valid)[0]
        n_v = len(self.valid_idx)

        # Reward-GP on valid observations only.
        if n_v > 0:
            self.Y_valid = normalize_rewards([self.obs_rewards[i] for i in self.valid_idx.tolist()])
            S_V = self.K_all[self.valid_idx][:, self.valid_idx] + self.noise_variance * torch.eye(n_v, dtype=torch.float64)
            self.L_V = torch.linalg.cholesky(0.5 * (S_V + S_V.T))
        else:
            self.Y_valid = torch.empty(0, dtype=torch.float64)
            self.L_V = None

        # Validity-GP on all observations with smoothed empirical probit prior mean.
        p_hat = (n_v + 0.5) / (n + 1.0)
        self.m_g = 2.0 * torch.erfinv(torch.tensor(2.0 * p_hat - 1.0, dtype=torch.float64)).item()
        s = torch.where(is_valid, 1.0, -1.0).to(torch.float64)
        self.gamma_g, self.w_g = fit_laplace_probit(self.K_all, self.m_g, s)

        Sigma = self.K_all.clone()
        Sigma.diagonal().add_(1e-8)
        sw = self.w_g.sqrt()
        B = sw[:, None] * Sigma * sw[None, :]
        B = 0.5 * (B + B.T)
        B.diagonal().add_(1.0)
        self.L_B = torch.linalg.cholesky(B)

    def propose(self, size: int) -> torch.Tensor:
        """Selects a batch by Constrained Thompson Sampling (SCBO) via Matheron's rule with Random Fourier Features."""
        d = len(self.active_prompts)
        n = len(self.obs_rewards)
        n_v = len(self.valid_idx)
        if n == 0:
            return sample_weights(size, d, torch.float64)

        # Local perturbations around top/observed points (suited for short length scales) + global draws in B_d.
        n_local = self.num_candidates // 2
        n_global = self.num_candidates - n_local
        n_top = n_local // 2
        n_obs = n_local - n_top
        if n_v > 0:
            top_pool = self.valid_idx[self.Y_valid.topk(min(n_v, 20)).indices]
            obs_pool = self.valid_idx
        else:
            top_pool = torch.arange(n)
            obs_pool = torch.arange(n)
        idx = torch.cat([
            top_pool[torch.randint(len(top_pool), (n_top,))],
            obs_pool[torch.randint(len(obs_pool), (n_obs,))],
        ])
        base = project_weights(self.W_active[idx])
        std = self.length_scale * (0.05 + 0.45 * torch.rand(n_local, 1, dtype=torch.float64))
        W_local = project_weights(base + std * torch.randn(n_local, d, dtype=torch.float64))
        W_cand = torch.cat([W_local, sample_weights(n_global, d, torch.float64)], dim=0)

        k_A = self.kernel(self.W_active, W_cand, self.evicted_sq)
        P_all = self.W_union.shape[1]
        scale_rff = math.sqrt(2.0 / _NUM_RFF)

        # Validity-GP posterior path draws.
        omega_g = torch.randn(P_all, _NUM_RFF, dtype=torch.float64) / self.length_scale
        phase_g = 2.0 * math.pi * torch.rand(_NUM_RFF, dtype=torch.float64)
        phi_obs_g = scale_rff * torch.cos(self.W_union @ omega_g + phase_g)
        phi_cand_g = scale_rff * torch.cos(W_cand @ omega_g[:d] + phase_g)
        theta_g = torch.randn(_NUM_RFF, size, dtype=torch.float64)
        z_g = torch.randn(n, size, dtype=torch.float64)
        sw = self.w_g.sqrt()
        v_g = sw[:, None] * torch.cholesky_solve(sw[:, None] * (phi_obs_g @ theta_g) + z_g, self.L_B)
        mu_g = self.m_g + k_A.T @ self.gamma_g
        g_samp = mu_g[:, None] + phi_cand_g @ theta_g - k_A.T @ v_g

        if n_v == 0:
            return W_cand[g_samp.argmax(dim=0)].clone()

        # Reward-GP posterior path draws.
        omega_f = torch.randn(P_all, _NUM_RFF, dtype=torch.float64) / self.length_scale
        phase_f = 2.0 * math.pi * torch.rand(_NUM_RFF, dtype=torch.float64)
        phi_obs_f = scale_rff * torch.cos(self.W_union[self.valid_idx] @ omega_f + phase_f)
        phi_cand_f = scale_rff * torch.cos(W_cand @ omega_f[:d] + phase_f)
        theta_f = torch.randn(_NUM_RFF, size, dtype=torch.float64)
        eps_f = math.sqrt(self.noise_variance) * torch.randn(n_v, size, dtype=torch.float64)
        v_f = torch.cholesky_solve(self.Y_valid[:, None] - phi_obs_f @ theta_f - eps_f, self.L_V)
        f_samp = phi_cand_f @ theta_f + k_A[self.valid_idx].T @ v_f

        # SCBO constrained selection: maximize f^(b) over feasible {g^(b) > 0}, else maximize g^(b).
        feasible = g_samp > 0.0
        has_feasible = feasible.any(dim=0)
        f_masked = torch.where(feasible, f_samp, -math.inf)
        best_idx = torch.where(has_feasible, f_masked.argmax(dim=0), g_samp.argmax(dim=0))
        return W_cand[best_idx].clone()


class Trainer(BaseTrainer):

    def __init__(self, config):
        if config.N < 2 or config.B < 1 or config.K < 1 or config.E < 1:
            raise ValueError("N must be at least 2, and B, K and E must be positive")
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

    def run_best_of_n_step(self, dataset: list[tuple[str, float]]) -> tuple[list[str], list[str], list[float]]:
        """Runs one best-of-n warmup step using dataset's top <= E valid examples, or the base prompt if none."""
        task, M = self.task, self.config.M
        if dataset:
            examples = self.select_in_contexts(dataset)
            prompts = [task.prompt_with_rewards([r for r, _ in examples], [v for _, v in examples])] * M
        else:
            prompts = [task.prompt()] * M
        responses = self.client.generate(prompts)
        rewards = task.evaluate(responses)
        return prompts, responses, rewards

    def run_bo_step(self, l: int, bo: BayesianOptimizer, prompts: list[str]) -> tuple[list[str], list[float]]:
        """Hot-swaps prompts if changed, then runs K BO updates of batch size B before returning all M results.

        Args:
            l: int, the outer step
            bo: persistent BayesianOptimizer carrying overlapping observations forward
            prompts: the N active prompts

        Returns:
            the M responses and their rewards for this step
        """
        bo.set_prompts(prompts)
        responses = []
        step_rewards = []
        for k in range(self.config.K):
            weights = bo.propose(self.config.B)
            batch = self.client.group_generate([prompts] * self.config.B, weights.tolist(), sampling_params={"temperature": 0.0})
            rewards = self.task.evaluate(batch)
            bo.observe(weights, rewards)
            for i, (w, reward) in enumerate(zip(weights, rewards, strict=True), k * self.config.B + 1):
                print(f"[step {l + 1} sample {i}] weights={w.tolist()} reward={reward}", flush=True)
            responses.extend(batch)
            step_rewards.extend(rewards)
        return responses, step_rewards

    def run(self):
        """Runs best-of-n warmup steps (starting with an empty pool), always enrolling each distinct prompt sorted
        ascending by best reward while len(recent_prompts) < N. Once N prompts are enrolled, runs BO over the N active
        prompts, enrolling a new prompt (evicting the lowest-reward/oldest) only when its best example's reward strictly
        improves over the current pool's max."""
        task, L, M, N = self.task, self.config.L, self.config.M, self.config.N
        recent_prompts: dict[str, float] = {}
        dataset: list[tuple[str, float]] = []
        bo = BayesianOptimizer(N, **self.config.bo)

        for l in range(L):
            active_prompts = list(recent_prompts)
            if len(active_prompts) >= N:
                responses, rewards = self.run_bo_step(l, bo, active_prompts)
                prompts = [None] * M
            else:
                prompts, responses, rewards = self.run_best_of_n_step(dataset)

            step_dataset = [(response, reward) for response, reward in zip(responses, rewards) if math.isfinite(reward)]
            dataset = step_dataset or dataset
            examples = self.select_in_contexts(step_dataset)
            if examples and (len(recent_prompts) < N or examples[0][1] > max(recent_prompts.values())):
                prompt = task.prompt_with_rewards([response for response, _ in examples], [reward for _, reward in examples])
                if prompt not in recent_prompts:
                    recent_prompts[prompt] = examples[0][1]
                    recent_prompts = dict(sorted(recent_prompts.items(), key=lambda item: item[1])[-N:])

            objective_evaluations = (l + 1) * M
            rewards_tensor = torch.tensor(rewards, dtype=torch.float64)
            extra = {"step": l, "bo-history": len(bo.obs_rewards)}
            self.log_rewards(objective_evaluations=objective_evaluations, rewards=rewards_tensor, extra=extra)
            self.log_responses(objective_evaluations=objective_evaluations, rewards=rewards_tensor, responses=responses, prompts=prompts)

            print(
                f"[step {l + 1:3d}/{L} | eval {objective_evaluations:5d}/{L * M}] "
                f"batch_best={max((reward for _, reward in step_dataset), default=-math.inf):8.4f} best={self.log_best_so_far_rewards:8.4f} "
                f"finite={len(step_dataset):3d}/{M} hist={len(bo.obs_rewards)}",
                flush=True,
            )

        wandb.finish()


if __name__ == "__main__":
    config_flags.DEFINE_config_file(
        "config",
        "config/bo.py",
        "Bayesian optimization of mixing weights w over the most recent prompts with distinct best rewards.",
    )
    FLAGS(sys.argv)
    trainer = Trainer(FLAGS.config)
    trainer.run()

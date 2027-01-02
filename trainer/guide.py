"""Searches config.task.name's programs with periodic product-of-distributions mixing over config.system_prompts.

Before any finite response has been seen (e.g. step 0), each step samples config.M responses to task.prompt() without a
system prompt. Once a finite response has been seen, every step builds prompt_with_rewards from the top 1 to config.E
valid responses with distinct contexts and rewards via trainer.scs.Trainer.select_best_in_contexts—either from the latest
step with any finite response (config.in_contexts_selection = "batch-best") or across all previous steps
("global-best"):
- Steps 1 .. update_interval - 1 sample from uniform weights w = (1/N) 1.
- Every config.update_interval steps (l > 0 and l % config.update_interval == 0, e.g. 10, 20, ..., 90), score the
  immediately preceding prompt_with_rewards step (l - 1) under all N = len(config.system_prompts) candidate system
  prompts via client.log_probs (base-free /v1/chat/log_probs on the SGLang servers), compute g = Phi_tilde^T u with
  centered exact E[max@k] winner weights u (subset size config.k, splitting ties across tied ranks), and set
  w = (1/N) 1 + (g - mean(g)) / ||g - mean(g)||_2 (unit sphere, no EMA; uniform if ||g - mean(g)||_2 <= 1e-12).
- Steps [l, ..., l + update_interval - 1] sample config.M responses from Π_i p_i^{w_i} via group_generate
  (greedy=config.greedy, False by default so the M samples are diverse).

Run python trainer/guide.py --config config/guide.py with SGLang servers and a tasks server on Tailscale.
"""

import asyncio
import math
import sys

import numpy as np
import torch
import wandb
from absl import flags
from ml_collections import config_flags
from scipy.special import gammaln
from scipy.stats import rankdata

from trainer.base import BaseTrainer
from trainer.scs import Trainer as SCSTrainer

FLAGS = flags.FLAGS


def score_agents(mean_logprobs: list[list[float]], rewards: list[float], k: int = 10) -> torch.Tensor:
    """Computes strategy score vector g = Phi_tilde^T u in R^N using row-ranked double-centered mean_logprobs (N, M)
    and centered exact E[max@k] winner weights u over finite rewards (splitting ties across tied ranks)."""
    lp = np.asarray(mean_logprobs, dtype=np.float64).T  # (M, N)
    M, N = lp.shape
    finite_mask = np.array([math.isfinite(r) for r in rewards], dtype=bool)
    if not finite_mask.any():
        return torch.zeros(N, dtype=torch.float64)

    row_ranks = np.empty_like(lp)
    for j in range(M):
        rks = rankdata(lp[j], method="average")
        row_ranks[j] = rks - rks.mean()
    phi_tilde = row_ranks - row_ranks.mean(axis=0, keepdims=True)

    k_eff = min(k, M)
    r = np.arange(M, dtype=np.float64)
    log_denom = gammaln(M + 1.0) - gammaln(k_eff + 1.0) - gammaln(M - k_eff + 1.0)
    rank_w = np.zeros(M, dtype=np.float64)
    valid_r = r >= k_eff - 1
    rv = r[valid_r]
    rank_w[valid_r] = np.exp(
        gammaln(rv + 1.0) - gammaln(k_eff) - gammaln(rv - k_eff + 2.0) - log_denom
    )

    p = np.zeros(M, dtype=np.float64)
    finite_idxs = np.flatnonzero(finite_mask)
    vals = np.array([rewards[i] for i in finite_idxs], dtype=np.float64)
    r_lo = M - len(finite_idxs)
    for v in np.unique(vals):
        group = finite_idxs[vals == v]
        t = len(group)
        p[group] = rank_w[r_lo:r_lo + t].sum() / t
        r_lo += t
    p /= p.sum()
    u = p - p.mean()
    return torch.as_tensor(phi_tilde.T @ u, dtype=torch.float64)


def compute_mixture_weights(scores: torch.Tensor) -> torch.Tensor:
    """Computes unit-sphere mixture weights w* = (1/N) 1 + g_tilde / ||g_tilde||_2."""
    N = scores.shape[-1]
    centered = scores.to(dtype=torch.float64)
    centered = centered - centered.mean()
    norm = centered.norm()
    uniform = torch.full((N,), 1.0 / N, dtype=torch.float64)
    if norm <= 1e-12:
        return uniform
    return uniform + centered / norm


class Trainer(BaseTrainer):

    def __init__(self, config):
        if config.in_contexts_selection not in ("batch-best", "global-best"):
            raise ValueError(
                f"Unknown in_contexts_selection={config.in_contexts_selection!r}; expected 'batch-best' or 'global-best'"
            )
        if len(config.system_prompts) < 2 or config.M < 1 or config.E < 1:
            raise ValueError("system_prompts must have >= 2 entries, and M and E must be >= 1")
        if config.k < 1:
            raise ValueError("k must be >= 1")
        if config.update_interval < 1:
            raise ValueError("update_interval must be >= 1")
        super().__init__(config)

    async def group_generate_and_evaluate(
        self, prompts: list[str], weights: list[float], system_prompts: list[str | None],
    ) -> tuple[str, float]:
        """Returns a response from the weighted mixture of (system_prompt, prompt) pairs and its reward."""
        response = await self.client.group_generate(
            prompts, weights, system_prompts=system_prompts, greedy=self.config.greedy,
        )
        reward = await self.tasks_client.evaluate(response)
        return response, reward

    def log_step(
        self,
        l: int,
        responses,
        rewards,
        prompts: list[str],
        weights: torch.Tensor,
        agent_scores: torch.Tensor | None = None,
    ):
        """Logs one step's rewards, responses, and mixture metrics to W&B and prints a summary line."""
        L, M = self.config.L, self.config.M
        objective_evaluations = (l + 1) * M
        rewards_tensor = torch.tensor(rewards, dtype=torch.float64)
        rewards_finite = rewards_tensor[rewards_tensor.isfinite()]
        batch_best = rewards_finite.max().item() if len(rewards_finite) else -math.inf
        extra = {"step": l}
        for i, value in enumerate(weights.tolist()):
            extra[f"weight-{i}"] = value
        if agent_scores is not None:
            for i, value in enumerate(agent_scores.tolist()):
                extra[f"agent-score-{i}"] = value
        self.log_rewards(objective_evaluations=objective_evaluations, rewards=rewards_tensor, extra=extra)
        self.log_responses(objective_evaluations=objective_evaluations, rewards=rewards_tensor, responses=responses, prompts=prompts)
        print(
            f"[step {l + 1:3d}/{L} | eval {objective_evaluations:5d}/{L * M}] "
            f"batch_best={batch_best:8.4f} best={self.log_best_so_far_rewards:8.4f} "
            f"finite={len(rewards_finite):3d}/{M}",
            flush=True,
        )

    async def run(self):
        """Runs config.L steps of periodic unit-sphere product-of-distributions mixing over config.system_prompts."""
        task, L, M, E = self.task, self.config.L, self.config.M, self.config.E
        system_prompts = list(self.config.system_prompts)
        N = len(system_prompts)
        dataset: list[tuple[str, float]] = []
        weights = torch.full((N,), 1.0 / N, dtype=torch.float64)
        last_step: tuple[str, list[str], list[float]] | None = None
        for l in range(L):
            agent_scores = None
            if dataset:
                if l > 0 and l % self.config.update_interval == 0 and last_step is not None:
                    prev_prompt, prev_responses, prev_rewards = last_step
                    mean_logprobs = await self.client.log_probs(prev_prompt, system_prompts, prev_responses)
                    agent_scores = score_agents(mean_logprobs, prev_rewards, k=self.config.k)
                    weights = compute_mixture_weights(agent_scores)
                    scores_str = ", ".join(f"{v:+.4f}" for v in agent_scores.tolist())
                    weights_str = "[" + ", ".join(f"{v:+.4f}" for v in weights.tolist()) + "]"
                    print(
                        f"[step {l + 1:3d}/{L} | mix] from_step={l} "
                        f"agent_scores=[{scores_str}] weights={weights_str}",
                        flush=True,
                    )
                [in_contexts] = SCSTrainer.select_best_in_contexts(dataset, task, 1, E)
                prompt = task.prompt_with_rewards(
                    responses=[response for response, _ in in_contexts],
                    rewards=[reward for _, reward in in_contexts],
                )
                prompts_group = [prompt] * N
                weights_list = weights.tolist()
                responses, rewards = zip(*await asyncio.gather(
                    *(self.group_generate_and_evaluate(prompts_group, weights_list, system_prompts) for _ in range(M)),
                ))
                last_step = (prompt, list(responses), list(rewards))
            else:
                prompt = task.prompt()
                responses, rewards = zip(*await asyncio.gather(*map(self.generate_and_evaluate, [prompt] * M)))

            batch_dataset = [
                (response, reward)
                for response, reward in zip(responses, rewards, strict=True)
                if math.isfinite(reward)
            ]
            if self.config.in_contexts_selection == "global-best":
                dataset.extend(batch_dataset)
            elif self.config.in_contexts_selection == "batch-best":
                dataset = batch_dataset or dataset

            self.log_step(l, responses, rewards, [prompt] * M, weights, agent_scores)

        wandb.finish()


if __name__ == "__main__":
    config_flags.DEFINE_config_file(
        "config",
        "config/guide.py",
        "Periodic unit-sphere product-of-distributions mixture configuration.",
    )
    FLAGS(sys.argv)
    trainer = Trainer(FLAGS.config)
    asyncio.run(trainer.run())

"""Searches config.task.name's programs with online EMA product-of-distributions mixing over config.system_prompts.

Before any finite response has been seen, each step samples config.M responses to task.prompt() without a system
prompt. Once a finite response has been seen, every step builds prompt_with_rewards from the top 1 to config.E valid
responses with distinct contexts and rewards via trainer.scs.Trainer.select_best_in_contexts—either from the latest
step with any finite response (config.in_contexts_selection = "batch-best") or across all previous steps
("global-best")—and runs one online mirror-ascent / EMA update:
- Sample config.M responses from the current mixture Π_i p_i^{w_i} via group_generate (greedy=config.greedy, False by
  default so the M samples are diverse; initialized to uniform w = (1/N) 1).
- Score those M responses under all N = len(config.system_prompts) candidate system prompts via client.log_probs
  (base-free /v1/chat/log_probs on the local SGLang servers), compute g = Phi_tilde^T u with centered top-1 indicator u
  (max-reward / zero-temperature forward-KL gradient).
- When ||g - mean(g)||_2 > 1e-12, update g_ema = (1 - config.ema) * g_ema + config.ema * (g - mean(g)) and set
  w = (1/N) 1 + config.scale * g_ema / ||g_ema||_2.

Run python trainer/guide.py --config config/guide.py with SGLang servers and a tasks server on Tailscale plus local
log-prob SGLang servers.
"""

import asyncio
import math
import sys

import numpy as np
import torch
import wandb
from absl import flags
from ml_collections import config_flags
from scipy.stats import rankdata

from trainer.base import BaseTrainer
from trainer.scs import Trainer as SCSTrainer

FLAGS = flags.FLAGS


def score_agents(mean_logprobs: list[list[float]], rewards: list[float]) -> torch.Tensor:
    """Computes strategy score vector g = Phi_tilde^T u in R^N using row-ranked double-centered mean_logprobs (N, M)
    and centered top-1 indicator u over finite rewards (split on exact ties)."""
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

    vals = np.array([r if math.isfinite(r) else -math.inf for r in rewards], dtype=np.float64)
    top_mask = finite_mask & (vals == vals[finite_mask].max())
    u = top_mask.astype(np.float64) / top_mask.sum()
    u = u - u.mean()
    return torch.as_tensor(phi_tilde.T @ u, dtype=torch.float64)


def compute_mixture_weights(scores: torch.Tensor, scale: float) -> torch.Tensor:
    """Computes Section N mixture weights w* = (1/N) 1 + scale * g_tilde / ||g_tilde||_2."""
    N = scores.shape[-1]
    centered = scores.to(dtype=torch.float64)
    centered = centered - centered.mean()
    norm = centered.norm()
    uniform = torch.full((N,), 1.0 / N, dtype=torch.float64)
    if norm <= 1e-12 or scale == 0.0:
        return uniform
    return uniform + scale * (centered / norm)


class Trainer(BaseTrainer):

    def __init__(self, config):
        if config.in_contexts_selection not in ("batch-best", "global-best"):
            raise ValueError(
                f"Unknown in_contexts_selection={config.in_contexts_selection!r}; expected 'batch-best' or 'global-best'"
            )
        if len(config.system_prompts) < 2 or config.M < 1 or config.E < 1:
            raise ValueError("system_prompts must have >= 2 entries, and M and E must be >= 1")
        if not (0.0 < config.ema <= 1.0):
            raise ValueError("ema must be in (0, 1]")
        if config.scale < 0:
            raise ValueError("scale must be non-negative")
        super().__init__(config)

    async def group_generate_and_evaluate(
        self, prompts: list[str], weights: list[float], system_prompts: list[str],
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
        """Runs config.L steps of online EMA product-of-distributions mixing over config.system_prompts."""
        task, L, M, E = self.task, self.config.L, self.config.M, self.config.E
        system_prompts = list(self.config.system_prompts)
        N = len(system_prompts)
        dataset: list[tuple[str, float]] = []
        weights = torch.full((N,), 1.0 / N, dtype=torch.float64)
        g_ema = torch.zeros(N, dtype=torch.float64)
        for l in range(L):
            agent_scores = None
            if dataset:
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
                mean_logprobs = await self.client.log_probs(prompt, system_prompts, list(responses))
                agent_scores = score_agents(mean_logprobs, list(rewards))
                g_centered = agent_scores - agent_scores.mean()
                if g_centered.norm() > 1e-12:
                    g_ema = (1.0 - self.config.ema) * g_ema + self.config.ema * g_centered
                    weights = compute_mixture_weights(g_ema, self.config.scale)
                scores_str = ", ".join(f"{v:+.4f}" for v in agent_scores.tolist())
                weights_str = ", ".join(f"{v:+.4f}" for v in weights.tolist())
                print(
                    f"[step {l + 1:3d}/{L} | mix] ema={self.config.ema:.2f} scale={self.config.scale:.4f} "
                    f"agent_scores=[{scores_str}] weights=[{weights_str}]",
                    flush=True,
                )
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
        "Online EMA product-of-distributions mixture configuration.",
    )
    FLAGS(sys.argv)
    trainer = Trainer(FLAGS.config)
    asyncio.run(trainer.run())

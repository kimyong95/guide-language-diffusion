"""Evaluate each LLM response on the tasks server with the smallest queue on Tailscale.

    reward = await TasksClient("circle-packing").evaluate(response)
"""

import math

from tailscale_client import TailscaleClient


class TasksClient(TailscaleClient):
    """Evaluates a task's responses on the tasks servers, one request per response."""

    tag = "tag:tasks-server"

    def __init__(self, task_name: str, *, timeout: float = 3600):
        """
        Args:
            task_name: str, as tasks.get_reward_fn takes it
            timeout: float, seconds to wait for a reward
        """
        super().__init__(timeout)
        self.task_name = task_name

    async def get_workload(self, url: str) -> int | None:
        """Returns the server's number of evaluations running and waiting, or None if it does not evaluate this task."""
        data = (await self.get(f"{url}/queue_size")).json()
        return data["queue_size"] if self.task_name in data["task_names"] else None

    async def evaluate(self, response: str) -> float:
        """Returns the response's reward, higher is better; -inf where it is invalid or fails.

        Raises:
            RuntimeError: No server is ready, or the request failed.
        """
        [reward] = await self.post("evaluate", {"task_name": self.task_name, "responses": [response]})
        return -math.inf if reward is None else reward

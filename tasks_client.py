"""Evaluate LLM responses on the tasks server with the smallest queue on Tailscale.

    rewards = TasksClient("circle-packing").evaluate(responses)
"""

from concurrent.futures import ThreadPoolExecutor
import logging
import math
import os
import random

import requests

from sglang_client import SGLangClient
from utils import retry


class TasksClient:
    """Sends each list of a task's responses to one tasks server."""

    def __init__(self, task_name: str, *, timeout: float = 3600):
        """
        Args:
            task_name: str, as tasks.get_reward_fn takes it
            timeout: float, seconds to wait for the rewards
        """
        self.task_name = task_name
        self.timeout = timeout
        self.session = requests.Session()
        self.session.trust_env = False
        self.session.proxies = {"http": os.environ.get("TAILSCALE_HTTP_PROXY")}

    def get_queue_size(self, url: str) -> int | None:
        """Returns the server's number of evaluations running and waiting, or None if it is not ready, does not
        evaluate this task or is an SGLang server."""
        try:
            response = self.session.get(f"{url}/queue_size", timeout=5, allow_redirects=False)
            if response.status_code == 404:
                return None
            response.raise_for_status()
            # A server finishing its last evaluations before it stops answers 503 here.
            self.session.get(f"{url}/ready", timeout=5, allow_redirects=False).raise_for_status()
            data = response.json()
            return data["queue_size"] if self.task_name.split("[")[0] in data["task_names"] else None
        except (requests.RequestException, ValueError, KeyError, TypeError) as error:
            logging.warning("Skipping %s: %s", url, error)
            return None

    def select_server(self) -> str:
        """Returns the URL of the server with the smallest queue, breaking ties without advancing the trainer's seeded
        random."""
        urls = SGLangClient.tailscale_urls()
        random.SystemRandom().shuffle(urls)
        with ThreadPoolExecutor() as pool:
            queue_sizes = {url: queue_size for url, queue_size in zip(urls, pool.map(self.get_queue_size, urls)) if queue_size is not None}
        if not queue_sizes:
            raise RuntimeError(f"No ready tasks server at tag:server on TCP 8080 for {self.task_name}")
        return min(queue_sizes, key=queue_sizes.get)

    @retry((requests.RequestException, RuntimeError))
    def evaluate(self, responses: list[str]) -> list[float]:
        """Evaluates the responses on one server, selected anew on a retry.

        Args:
            responses: list (N) of str

        Returns:
            list (N) of float, each response's reward, higher is better; -inf where it is invalid or fails

        Raises:
            RuntimeError: No server is ready, or the request failed.
        """
        response = self.session.post(
            f"{self.select_server()}/evaluate", allow_redirects=False, timeout=(15, self.timeout),
            json={"task_name": self.task_name, "responses": responses},
        )
        if not response.ok:
            raise RuntimeError(f"The tasks server returned HTTP {response.status_code}: {response.text[:1000]}")
        return [-math.inf if reward is None else reward for reward in response.json()]

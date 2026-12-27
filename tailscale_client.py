"""The base of the async clients of the servers on Tailscale."""

import asyncio
import json
import logging
import os
import random
import subprocess

from async_lru import alru_cache
import httpx

from utils import retry


class TailscaleClient:
    """Sends each request to the server with the smallest workload.

    A subclass defines tag and get_workload. The workloads are cached, each request sent meanwhile added to its
    server's. A client belongs to the event loop of its first request.

    Attributes:
        tag: The Tailscale tag of the client's servers.
    """

    tag: str

    def __init__(self, timeout: float):
        """
        Args:
            timeout: Seconds to wait for a response.
        """
        self.session = httpx.AsyncClient(
            proxy=os.environ.get("TAILSCALE_HTTP_PROXY"), trust_env=False,
            timeout=httpx.Timeout(timeout, connect=15), limits=httpx.Limits(max_connections=None),
        )
        self.random = random.SystemRandom()  # Leaves the trainer's seeded random alone.

    async def get_workload(self, url: str) -> int | None:
        """Returns the server's workload, or None if it does not serve this client."""
        raise NotImplementedError

    def tailscale_urls(self) -> list[str]:
        """Lists the online servers of this client visible to this trainer."""
        socket = os.environ.get("TAILSCALE_SOCKET", "/var/run/tailscale/tailscaled.sock")
        status = json.loads(subprocess.check_output(["tailscale", f"--socket={socket}", "status", "--json"], timeout=10))
        return [
            f"http://{ip}:8080"
            for peer in (status.get("Peer") or {}).values()
            if peer.get("Online") and self.tag in (peer.get("Tags") or [])
            for ip in (peer.get("TailscaleIPs") or []) if ":" not in ip
        ]

    async def get(self, url: str) -> httpx.Response:
        """Returns the response of a GET request, raising httpx.HTTPError if it fails."""
        return (await self.session.get(url, timeout=5)).raise_for_status()

    @alru_cache(ttl=10)
    async def query_workloads(self) -> dict[str, int]:
        """Returns the workload of every ready server of this client by URL, the same dict for 10 seconds."""
        async def query(url):
            try:
                # A server finishing its last requests before it stops answers 503 here.
                await self.get(f"{url}/ready")
                return await self.get_workload(url)
            except (httpx.HTTPError, ValueError, KeyError, TypeError) as error:
                logging.warning("Skipping %s: %r", url, error)
                return None

        urls = await asyncio.to_thread(self.tailscale_urls)
        workloads = await asyncio.gather(*map(query, urls))
        return {url: workload for url, workload in zip(urls, workloads) if workload is not None}

    async def select_server(self, workload: int) -> str:
        """Returns the URL of a server with the smallest workload, random among equals, and adds workload to it."""
        workloads = await self.query_workloads()
        if not workloads:
            raise RuntimeError(f"No ready server at {self.tag} on TCP 8080 for {type(self).__name__}")
        url = min(workloads, key=lambda url: (workloads[url], self.random.random()))
        workloads[url] += workload  # Kept in the cached dict.
        return url

    @retry((httpx.HTTPError, subprocess.SubprocessError, RuntimeError))
    async def post(self, path: str, data: dict, workload: int = 1):
        """Returns the JSON response of a POST request to one server, selected anew on a retry.

        Args:
            path: The path to post to.
            data: The JSON body.
            workload: What the request adds to its server's workload.

        Raises:
            RuntimeError: No server is ready, or the request failed.
        """
        url = await self.select_server(workload)
        response = await self.session.post(f"{url}/{path}", json=data)
        if not response.is_success:
            raise RuntimeError(f"{url}/{path} returned HTTP {response.status_code}: {response.text[:1000]}")
        return response.json()

"""Web page showing the live status of every tasks server on Tailscale, with a button to stop each one.

    python tasks_monitor.py --port 8080
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Annotated

from fastapi import Body, FastAPI
from fastapi.responses import FileResponse
import requests
import uvicorn

from sglang_monitor import get_json, request, stop_server, tailscale_peers

TAG = "tag:tasks-server"

app = FastAPI()


def server_status(peer: dict) -> dict | None:
    """Queries one server.

    Args:
        peer: An element of tailscale_peers.

    Returns:
        The server's name, ip, status, "up" or "not-ready" (/ready fails, as after /stop), and queue_size, its
        evaluations running and waiting. None for a peer that is offline or does not answer.
    """
    if not peer["online"]:
        return None
    try:
        queue_size = get_json(peer["ip"], "/queue_size")["queue_size"]
        status = "up" if request("GET", peer["ip"], "/ready").ok else "not-ready"
    except (requests.RequestException, ValueError, KeyError, TypeError):
        return None
    return {"name": peer["name"], "ip": peer["ip"], "status": status, "queue_size": queue_size}


@app.get("/")
def index() -> FileResponse:
    """Serves the page."""
    return FileResponse(Path(__file__).with_suffix(".html"))


@app.get("/api/servers")
def servers() -> list[dict]:
    """Returns every tasks server's server_status."""
    peers = tailscale_peers(TAG)
    with ThreadPoolExecutor(max_workers=max(1, len(peers))) as pool:
        return [server for server in pool.map(server_status, peers) if server is not None]


@app.post("/api/stop")
def stop(ip: Annotated[str, Body(embed=True)]) -> None:
    """Stops the tasks server at ip."""
    stop_server(TAG, ip)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port, access_log=False)


if __name__ == "__main__":
    main()

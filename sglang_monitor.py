"""Web page showing the live status of every SGLang server on Tailscale, with a button to stop each one.

    python sglang_monitor.py --port 8000
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
from typing import Annotated

from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import FileResponse
import requests
import uvicorn

SERVER_PORT = 8080
TAG = "tag:sglang-server"

app = FastAPI()


def tailscale_peers(tag: str) -> list[dict]:
    """Lists the peers with tag on Tailscale, online or not, by name."""
    status = json.loads(subprocess.check_output(["tailscale", "status", "--json"], timeout=10))
    peers = [
        {"name": peer["HostName"], "ip": ip, "online": peer["Online"]}
        for peer in (status.get("Peer") or {}).values() if tag in (peer.get("Tags") or [])
        for ip in (peer.get("TailscaleIPs") or []) if ":" not in ip
    ]
    return sorted(peers, key=lambda peer: (peer["name"], peer["ip"]))


def request(method: str, ip: str, path: str) -> requests.Response:
    """Sends a request to the server at ip, bypassing any proxy."""
    with requests.Session() as session:
        session.trust_env = False
        return session.request(method, f"http://{ip}:{SERVER_PORT}{path}", timeout=5, allow_redirects=False)


def get_json(ip: str, path: str) -> dict:
    """Returns the JSON response of a GET request to the server at ip."""
    response = request("GET", ip, path)
    response.raise_for_status()
    return response.json()


def server_load(ip: str) -> dict:
    """Returns one server's model, GPUs and load, summed over data parallel ranks."""
    info = get_json(ip, "/server_info")
    load = get_json(ip, "/v1/loads?include=core")
    ranks = load["loads"]
    num_running_reqs = sum(rank["num_running_reqs"] for rank in ranks)
    return {
        "model": info["served_model_name"],
        "model_path": info["model_path"],
        "gpu": f"{load['num_accelerators'] * info['dp_size']} × {load['accelerator'].removeprefix('NVIDIA ')}",
        "num_running_reqs": num_running_reqs,
        "num_waiting_reqs": sum(rank["num_waiting_reqs"] for rank in ranks),
        "token_usage": sum(rank["num_used_tokens"] for rank in ranks) / sum(rank["max_total_num_tokens"] for rank in ranks),
        # SGLang keeps the last throughput after its requests finish.
        "gen_throughput": sum(state["last_gen_throughput"] for state in info["internal_states"]) if num_running_reqs else 0.0,
    }


def server_status(peer: dict) -> dict:
    """Queries one server.

    Args:
        peer: An element of tailscale_peers.

    Returns:
        The server's name, ip and status: "up", "not-ready" (/ready fails, as after /stop), "unreachable" (with an error)
        or "offline" (not on Tailscale). When up or not-ready, also its server_load.
    """
    server = {"name": peer["name"], "ip": peer["ip"]}
    if not peer["online"]:
        return {**server, "status": "offline"}
    try:
        status = "up" if request("GET", peer["ip"], "/ready").ok else "not-ready"
        return {**server, "status": status, **server_load(peer["ip"])}
    except (requests.RequestException, ValueError, KeyError, TypeError, ZeroDivisionError) as error:
        return {**server, "status": "unreachable", "error": type(error).__name__}


@app.get("/")
def index() -> FileResponse:
    """Serves the page."""
    return FileResponse(Path(__file__).with_suffix(".html"))


@app.get("/api/servers")
def servers() -> list[dict]:
    """Returns every server's server_status."""
    peers = tailscale_peers(TAG)
    with ThreadPoolExecutor(max_workers=max(1, len(peers))) as pool:
        return list(pool.map(server_status, peers))


def stop_server(tag: str, ip: str) -> None:
    """Sends /stop to the server at ip, which must have tag."""
    if ip not in [peer["ip"] for peer in tailscale_peers(tag)]:
        raise HTTPException(404, f"No server at {ip}")
    try:
        request("POST", ip, "/stop").raise_for_status()
    except requests.RequestException as error:
        raise HTTPException(502, str(error))


@app.post("/api/stop")
def stop(ip: Annotated[str, Body(embed=True)]) -> None:
    """Stops the SGLang server at ip."""
    stop_server(TAG, ip)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port, access_log=False)


if __name__ == "__main__":
    main()

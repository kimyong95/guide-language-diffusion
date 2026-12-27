#!/bin/bash -l
# Evaluate the tasks on this machine's CPU cores and CUDA_VISIBLE_DEVICES, reachable at tag:tasks-server's TCP 8080.
# Usage: CUDA_VISIBLE_DEVICES=2,3 jobs/tasks-server.sh [TASKS_SERVER_FLAGS...]
set -e
if [[ -f .env ]]; then set -a; source .env; set +a; fi
: "${TS_AUTHKEY:?missing in .env or the environment}"

port=$(shuf -i 20000-29999 -n 1)
uid=$(hostname -s)-$$
socket=/tmp/tailscale-socket/$uid.sock

mkdir -p /tmp/tailscale-socket
# Its own socket and in-memory state make this an ephemeral device, separate from the machine's own tailscaled.
TS_LOGS_DIR=/tmp/tailscale-socket tailscaled --tun=userspace-networking --state=mem: --socket="$socket" &
tailscaled=$!
# Stopping tailscaled removes this device from the tailnet.
trap 'kill $tailscaled && wait $tailscaled' EXIT

pixi run --frozen python tasks_server.py --port "$port" "$@" &
server=$!

# Join the tailnet only once the tasks server is ready, so clients never reach a closed port.
until curl -sf -o /dev/null "http://127.0.0.1:$port/ready"; do kill -0 $server; sleep 5; done

# Read from stdin so the key stays out of the process list.
tailscale --socket="$socket" up --auth-key=file:/dev/stdin --hostname="$uid" --advertise-tags=tag:tasks-server --timeout=60s <<<"$TS_AUTHKEY"
tailscale --socket="$socket" serve --bg --yes --tcp=8080 "tcp://127.0.0.1:$port"

wait -n

#!/bin/bash -l
# Serve one model on this machine's CUDA_VISIBLE_DEVICES, reachable at tag:server's TCP 8080.
# Usage: CUDA_VISIBLE_DEVICES=2,3 jobs/sglang-server.sh [MODEL] [SGLANG_FLAGS...]
set -e
if [[ -f .env ]]; then set -a; source .env; set +a; fi
: "${TS_AUTHKEY:?missing in .env or the environment}"
export NCCL_P2P_DISABLE=1

model=${1:-qwen-next-instruct}
port=$(shuf -i 20000-29999 -n 1)
uid=$(hostname -s)-$$
socket=/tmp/tailscale-socket/$uid.sock

mkdir -p /tmp/tailscale-socket
# Its own socket and in-memory state make this an ephemeral device, separate from the machine's own tailscaled.
TS_LOGS_DIR=/tmp/tailscale-socket tailscaled --tun=userspace-networking --state=mem: --socket="$socket" &
tailscaled=$!
# Stopping tailscaled removes this device from the tailnet.
trap 'kill $tailscaled && wait $tailscaled' EXIT

pixi run --frozen python sglang_server.py --model "$model" --port "$port" "${@:2}" &
server=$!

# Join the tailnet only once SGLang is healthy, so clients never reach a closed port.
until curl -sf -o /dev/null "http://127.0.0.1:$port/health"; do kill -0 $server; sleep 5; done

until [[ -S $socket ]]; do kill -0 $tailscaled; sleep 1; done
# Read from stdin so the key stays out of the process list.
tailscale --socket="$socket" up --auth-key=file:/dev/stdin --hostname="$uid" --advertise-tags=tag:server <<<"$TS_AUTHKEY"
tailscale --socket="$socket" serve --bg --yes --tcp=8080 "tcp://127.0.0.1:$port"

wait -n

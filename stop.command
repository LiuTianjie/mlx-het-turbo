#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if [ -x ".venv/bin/mlx-het-turbo" ]; then
  .venv/bin/mlx-het-turbo stop --host 127.0.0.1 --port 8088
else
  PIDS=$(lsof -ti tcp:8088 -sTCP:LISTEN || true)
  if [ -n "$PIDS" ]; then
    kill -TERM $PIDS
    echo "[mlx-het-turbo] Sent SIGTERM to PIDs: $PIDS"
  else
    echo "[mlx-het-turbo] No active server found on port 8088."
  fi
fi

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -d ".venv" ]; then
  echo "[mlx-het-turbo] 首次运行，正在创建虚拟环境并安装依赖..."
  make install
fi

source .venv/bin/activate
URL="http://127.0.0.1:8088"
echo "[mlx-het-turbo] 正在启动本地引擎与 Web 控制台：$URL"
echo "[mlx-het-turbo] 启动后会自动预热模型，按 Ctrl+C 停止服务。"

# Open default browser once port 8088 is listening
(
  for _ in $(seq 1 30); do
    if nc -z 127.0.0.1 8088 2>/dev/null; then
      open "$URL"
      exit 0
    fi
    sleep 0.5
  done
) &

exec mlx-het-turbo serve --host 127.0.0.1 --port 8088 --model z-image-turbo

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ../.venv/bin/activate
echo "[1/3] Exporting CoreML ANE 4D Conv1x1 FFN benchmarks..."
python3 export_ane_grid.py
echo "[2/3] Compiling native Swift Metal + CoreML ANE harness..."
swiftc -O bench_het_grid.swift -o bench_het_grid
echo "[3/3] Running concurrent GPU + ANE benchmark on Apple Silicon..."
./bench_het_grid
echo "Cleaning up temporary .mlmodel artifacts..."
rm -f ffn_ane_*.mlmodel bench_het_grid

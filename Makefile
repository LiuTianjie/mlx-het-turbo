.PHONY: install serve serve-qwen serve-zimage stop export-ane bench bench-summary bench-ablation bench-ane test clean

VENV := .venv/bin
MODEL ?= z-image-turbo
SIZES ?= 512,768,1024
PRESET ?= fast
BENCH_ARGS ?=

install:
	python3 -m venv .venv
	$(VENV)/pip install -U pip
	$(VENV)/pip install -e ".[ane]"

serve:
	$(VENV)/mlx-het-turbo serve --host 127.0.0.1 --port 8088 --model qwen-image-2.1-turbo

serve-qwen:
	$(VENV)/mlx-het-turbo serve --host 127.0.0.1 --port 8088 --model qwen-image-2.1-turbo

serve-zimage:
	$(VENV)/mlx-het-turbo serve --host 127.0.0.1 --port 8088 --model z-image-turbo

stop:
	$(VENV)/mlx-het-turbo stop --host 127.0.0.1 --port 8088

bench:
	$(VENV)/mlx-het-turbo bench --model $(MODEL) --sizes $(SIZES) --preset $(PRESET) $(BENCH_ARGS)

bench-summary:
	$(VENV)/mlx-het-turbo bench --summary-only

bench-ablation:
	$(VENV)/python benchmarks/run_ablation.py --model qwen21
	$(VENV)/python benchmarks/run_ablation.py --model zimage

export-ane:
	$(VENV)/mlx-het-turbo export-ane --model all --workers 4

export-ane-qwen:
	$(VENV)/mlx-het-turbo export-ane --model qwen21 --workers 4

export-ane-zimage:
	$(VENV)/mlx-het-turbo export-ane --model zimage --workers 4

bench-ane:
	$(VENV)/mlx-het-turbo bench-ane

test:
	$(VENV)/pytest -q

clean:
	rm -rf benchmarks/ffn_ane_*.mlmodel benchmarks/bench_het_grid .pytest_cache src/*.egg-info

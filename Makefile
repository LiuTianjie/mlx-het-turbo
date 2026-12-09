.PHONY: install doctor calibrate app app-notarize serve serve-qwen serve-zimage serve-minimax stop menubar export-ane export-ane-qwen export-ane-zimage bench bench-summary bench-ablation bench-ane bench-prefill test clean

VENV := .venv/bin
MODEL ?= z-image-turbo
SIZES ?= 512,768,1024
PRESET ?= fast
BENCH_ARGS ?=

install:
	bash scripts/install.sh

doctor:
	$(VENV)/mlx-het-turbo doctor

calibrate:
	$(VENV)/mlx-het-turbo calibrate

app:
	bash macos/MLXHetTurboApp/build.sh
	open "macos/MLXHetTurboApp/build/MLX Het Turbo.app"

app-notarize:
	bash macos/MLXHetTurboApp/notarize.sh

menubar:
	bash macos/MLXHetTurboBar/build.sh
	open macos/MLXHetTurboBar/build/MLXHetTurboBar.app

serve:
	$(VENV)/mlx-het-turbo serve --host 127.0.0.1 --port 8088 --model qwen-image-2.1-turbo

serve-qwen:
	$(VENV)/mlx-het-turbo serve --host 127.0.0.1 --port 8088 --model qwen-image-2.1-turbo

serve-zimage:
	$(VENV)/mlx-het-turbo serve --host 127.0.0.1 --port 8088 --model z-image-turbo

serve-minimax:
	$(VENV)/mlx-het-turbo serve --host 127.0.0.1 --port 8088 --model minimax-h3-turbo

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

bench-prefill:
	$(VENV)/mlx-het-turbo bench-prefill

test:
	$(VENV)/pytest -q

clean:
	rm -rf benchmarks/ffn_ane_*.mlmodel benchmarks/bench_het_grid .pytest_cache src/*.egg-info macos/MLXHetTurboBar/build macos/MLXHetTurboApp/build

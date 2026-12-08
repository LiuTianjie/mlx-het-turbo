<div align="center">

# mlx-het-turbo

**Apple Silicon Heterogeneous AI Inference Toolkit (`M1–M6+`) · Metal GPU / NAX + Apple Neural Engine + NVMe Co-Scheduling**

[English](README.md) · [简体中文](README.zh-CN.md) · [Technical Report (PDF)](paper/mlx_het_turbo_arxiv.pdf) · [Hugging Face Blog](https://huggingface.co/blog/Nickname4th/mlx-het-turbo-m3-max) · [Methodology & Experiment Archive (ZH)](docs/OPTIMIZATION_METHODOLOGY.zh-CN.md)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24894431.svg)](https://doi.org/10.5281/zenodo.24894431)
[![Platform](https://img.shields.io/badge/Apple%20Silicon-M1%20%7C%20M2%20%7C%20M3%20%7C%20M4%20%7C%20M5%20%7C%20M6-141413?style=flat-square)](https://github.com/ml-explore/mlx)
[![Backend](https://img.shields.io/badge/Compute-Metal%204%20NAX%20%2B%20CoreML%209%20MIL%20ANE-2E5B32?style=flat-square)](#core-architecture)
[![Report](https://img.shields.io/badge/Paper-Technical%20Report%20(PDF)-1E40AF?style=flat-square)](paper/mlx_het_turbo_arxiv.pdf)
[![License](https://img.shields.io/badge/License-Apache--2.0-5C5B57?style=flat-square)](LICENSE)

</div>

---

`mlx-het-turbo` (`v0.4.0`) is a native macOS heterogeneous AI inference toolkit and resident studio engineered for Apple Silicon Unified Memory Architecture (`M1` through `M6+`). By co-scheduling **Metal GPU (`simdgroup_matrix` & M5/M6 per-core NAX)**, **zero-copy `IOSurface` + DLPack CoreML ANE (`MLProgram` MIL on M4+ / SRAM-chunked `NNv7` on M1–M3, dual-slot ready for M6 Dual 16-Core ANE)**, and **4-layer NVMe sequential flash streaming**, it unlocks both diffusion generation and long-context LLM prefill on any Mac:

- **Live-Verified Across 3 Apple Silicon Generations (`M3 Max`, `M4 Mac mini`, `M5 MacBook Air`)** — all speedups strictly vs native stock `mflux` (or GPU-only for LLM prefill):
  - **Apple M4 Mac mini (`16 GB`, 10c GPU + 38-TOPS ANE)**: `Z-Image-Turbo` Fast **`8.52 s`** (`512²`, **`2.89×`** vs stock) · **`16.66 s`** (`768²`, **`3.47×`** vs stock, **`0` swapouts** vs `1.24M` stock swapouts) · **`32.70 s`** (`1024²`) · LLM Prefill SwiGLU **`33.10 ms` (`14.60 TFLOPS`, `4.01×` faster than M4 GPU-only)**
  - **Apple M3 Max (`36 GB`, 30c GPU + 16c ANE)**: `Z-Image-Turbo` Fast **`6.21 s`** (`512²`, **`3.30×`**) · **`11.90 s`** (`768²`, **`3.66×`**) · **`22.52 s`** (`1024²`, **`3.36×`**) · `Qwen-Image-2.1-Turbo` **`7.19 s`** Fast (**`9.97×`**) / **`24.37 s`** (`768²` 8-step Exact, **`4.51×`**) / **`50.88 s`** (`1024²` 8-step Exact, **`2.43×`**) · LLM Prefill **`38.00 ms` (`16.28 TFLOPS`, `1.77×`)**
  - **Apple M5 MacBook Air (`16 GB`, 8c Metal 4 GPU-NAX + 16c ANE, fanless)**: `Z-Image-Turbo` Fast **`6.49 s`** (`512²`, **`3.05×`** vs live stock `19.80 s`) · **`10.22 s`** (`768²`, **`2.95×`** vs stock `30.15 s`, `0.9526 SSIM`, 14% faster than 36 GB 30-core M3 Max) · **`21.80 s`** (`1024²`, `4.48 s/step`, **`2.04×`** vs stock `44.37 s`, `0.9720 SSIM`, faster than 36 GB 30-core M3 Max) · GPU-NAX BF16 `11.93 TFLOPS` (`1.27×` above 30c M3 Max) · CoreML 9 MIL ANE `16.53 TFLOPS` (`1.75×` above NNv7) · Real-Weight LLM Prefill **`26.80 ms` (`18.03 TFLOPS`, `1.84×`, `cos=0.999986`)**
- **macOS Toolkit (`v0.4.0`)**: Full-window **Native SwiftUI macOS Desktop App** (`MLX Het Turbo.app`, `make app`, light/dark themes, live Darwin Mach telemetry), 4-second on-device **Auto-Nash Calibrator** (`mlx-het-turbo calibrate`), `mlx_het_turbo.core` **Python SDK** (`HetANEPool`, zero-recompile **`HetLoRAOverlay`**, **`HetLLMPrefillBlock`**), **FLUX.1-schnell-Turbo** adapter, **ComfyUI Custom Nodes**, **6-tool MCP Server**, **Homebrew Formula**, and `mlx-het-turbo doctor`.

<p align="center">
  <img src="docs/assets/three_gen_benchmark.png" alt="Three-Generation Apple Silicon Matrix: M3 Max, M4 Mac mini, and Fanless M5 MacBook Air" width="100%"/>
</p>

<p align="center">
  <img src="docs/assets/macos_app_preview.png" alt="MLX Het Turbo Native macOS Desktop App (Warm Alabaster Light Studio & Obsidian Graphite Dark Silicon Instrument)" width="100%"/>
</p>

<p align="center">
  <a href="docs/assets/promo_launch.mp4">
    <img src="docs/assets/promo_launch.gif" alt="mlx-het-turbo Heterogeneous Inference Overview (Click for 1080p MP4)" width="100%"/>
  </a>
</p>

<p align="center">
  <img src="docs/assets/benchmark_overview.svg" alt="Benchmark Overview" width="100%"/>
</p>

<p align="center">
  <img src="docs/assets/showcase_grid.png" alt="Native Local Renders on M3 Max" width="92%"/>
</p>

---

## Core Architecture

<p align="center">
  <img src="docs/assets/architecture.svg" alt="System Architecture" width="100%"/>
</p>

### 1. Zero-Copy `IOSurface` (`CVPixelBuffer` + `outputBackings`) GPU + ANE Co-Execution
Standard CoreML `MLMultiArray` inference incurs XPC serialization copies into `aned`. Our native Swift bridge ([ane_ffn_bridge.swift](src/mlx_het_turbo/native/ane_ffn_bridge.swift)) backs inputs and outputs with `kCVPixelFormatType_OneComponent16Half` `IOSurface` shared pages bound via `MLPredictionOptions.outputBackings`, allowing ANE DMA to write directly into locked unified-memory pointers:
- Boosts single-layer ANE `Conv1x1` throughput from `5.85 TFLOPS` to **`7.32 TFLOPS` (`1.45×`)** with **0 bit mismatches** across 11.01M FP16 elements;
- Dispatches Metal GPU `mx.async_eval` ahead of ANE submission to hide driver latency while partitioning `QKV` and `SwiGLU FFN` tokens at Nash-equilibrium ratios across all 30/32 blocks;
- Uses a **modulo-$K$ async ring prefetcher** (`~1.2 GB` wired ANE RAM) to stream 60–64 compiled CoreML operators without pinning full-model kernel memory.

### 2. In-Place `Dense BF16` (`simdgroup_matrix`) Matrix Engine
Cross-layer cold DRAM sweeps show that `QuantizedLinear` (`q8`) drops from `8.2 TFLOPS` to `5.06 TFLOPS` at `S = 4096` due to per-tile `uint32` bit-unpacking and group-scale ALU pressure. Where unified memory permits, `mlx-het-turbo` unpacks fused `W_qkv`, `W_out`, `W_gate_up`, and `W_down` tensors in-place into dense `bfloat16`, sustaining **`8.95 TFLOPS`** on hardware `simdgroup_matrix` units (**`1.77×` faster** at `1024×1024`) while rebinding module attributes to zero-copy `nn.Linear` views.

### 3. 4-Layer Sliding-Window Sequential NVMe Text Streaming
To eliminate the `4.3–8.8 GB` idle footprint of the text encoder ([ssd_flash.py](src/mlx_het_turbo/optimizations/ssd_flash.py) & [fast_text.py](src/mlx_het_turbo/optimizations/fast_text.py)):
- Strips fixed padding waste, executes native causal GQA, and serves warm prompts in `0.000 s` from a 32-entry in-memory LRU;
- On cold prompts, issues `madvise(MADV_SEQUENTIAL | MADV_WILLNEED)` over contiguous `.safetensors` shards (~`6.5 GB/s` NVMe sequential read-ahead) and evaluates **4 transformer layers at a time**, shrinking transient memory overhead from `+8.8 GB` to **`+0.88 GB`** and freeing 100% of text encoder memory before DiT denoising begins.

### 4. Scale-Equivariant ($\alpha = 2^{-5}$) Pure-NHWC FP16 VAE Decoder
Rebuilt in pure `NHWC` ([qwen21_fast_vae.py](src/mlx_het_turbo/optimizations/qwen21_fast_vae.py) & [zimage_fast.py](src/mlx_het_turbo/optimizations/zimage_fast.py)) with single-kernel `mx.fast.rms_norm` folding. To prevent `Qwen21VAE` residual activations (`3.45×10⁵` at `1024×1024`) from overflowing `FP16` (`65,504`), an exact radix-2 $\alpha = 2^{-5} = \frac{1}{32}$ homogeneous scaling is applied across `up_blocks[3:]` (shifting the IEEE-754 FP16 exponent by `-5` with zero mantissa rounding) and cancels identically inside scale-invariant `norm_out` (`RMSNorm`), achieving **`61.3 dB PSNR / 0.9998 SSIM`** vs `FP32` in `0.18–0.35 s` (`512²`) and `1.06–1.49 s` (`1024²`).

<p align="center">
  <img src="docs/assets/pixel_diff_proof.png" alt="Scale-Equivariant alpha=2^-5 FP16 VAE Activation Envelope and PSNR Fidelity" width="100%"/>
</p>

### 5. Constant-Captured `shapeless` Graphs, Final-Layer Pruning & Trajectory Scheduling
- Closure-captured weights eliminate `+340 ms/step` explicit-argument `@mx.compile` overhead while `shapeless=True` cross-attention enables **`0.00 ms` zero-recompilation** across variable prompt lengths;
- **Final-Layer (`Layer 29`) Dead Caption Pruning** + stacked native `BF16 adaLN` & `FinalLayer` fusion eliminates 100% of unused final-block caption Query, Attention Out, SwiGLU FFN, and Head compute with **0 bit error**;
- Staggered initialization warmup and automatic cross-resolution Metal buffer reclamation prevent allocator bloat, while anchor subsequence `(0, 2, 5, 7)` with first-order $\sigma$-Taylor extrapolation ([taylorseer.py](src/mlx_het_turbo/optimizations/taylorseer.py)) reaches `0.9110 SSIM` in 4 DiT evaluations on 8-step distilled schedules.

---

## Benchmarks Across Three Real Apple Silicon Generations (`M3 Max` · `M4` · `M5`)

> All diffusion speedups compare strictly against **unmodified native stock `mflux`** on the same host (reporting our best verified results).

### 1. Cross-Generation Silicon Roofline & Auto-Nash Calibration (Live Measured)

| Host Mac (`Architecture`) | Auto-Nash Cal | GPU BF16 / Q8 | ANE Format & Peak FFN | Auto-Solved Nash Split (QKV / FFN) | LLM Prefill (`L=2048` GPU-Only → **GPU+ANE**) |
|---|---:|---:|---|---|---|
| **Apple M3 Max** (`applegpu_g15s`, 30c GPU + 16c ANE, 36 GB) | `2.28 s` | `8.91 / 7.09 TF` | `nnv7_sram_chunked` (`8.73 TF`) | `45.6% / 53.6%` (BF16) | `67.37 ms` (`9.18 TF`) → **`38.00 ms` (`16.28 TF`, `1.77×`, `cos=0.999968`)** |
| **Apple M4 Mac mini** (`applegpu_g16g`, 10c GPU + 38-TOPS ANE, 16 GB) | `4.57 s` | `3.67 / 2.95 TF` | `mlprogram_sram_chunked` (**`15.60 TF`**) | `83.5% / 86.2%` (Q8) | `132.77 ms` (`3.64 TF`) → **`33.10 ms` (`14.60 TF`, `4.01×`, `cos=0.999984`)** |
| **Apple M5 MacBook Air** (`applegpu_g17g`, 8c Metal 4 NAX + 16c ANE, 16 GB) | `4.09 s` | **`11.93`** / `7.08 TF` | `mlprogram_sram_chunked` (**`16.53 TF`**) | `57.6% / 62.5%` (BF16) · `69.3% / 73.4%` (Q8) | `49.45 ms` (`9.77 TF`) → **`26.80 ms` (`18.03 TF`, `1.84×`, `cos=0.999986`)** |

*Empirical M5 SwiGLU (`3840→10240→3840`, `S=2560`) concurrent co-execution on 8-core fanless MacBook Air M5: **BF16 NAX GPU-only `62.55 ms` (`9.66 TF`) → GPU+ANE `37.44 ms` (`16.13 TF`, `1.67×`)**; **Q8 GPU-only `92.79 ms` (`6.51 TF`) → GPU+ANE `42.67 ms` (`14.15 TF`, `2.17×`)**. CoreML 9 MIL (`16.53 TF`) is **`1.75×` faster** than NNv7 (`9.42 TF`) on M5, confirming automatic `g16+ → MIL` / `g13..g15 → NNv7` routing.*

### 2. Entry 16 GB Apple Silicon (`M5 MacBook Air` & `M4 Mac mini` · Z-Image-Turbo `fast 4/4` vs Live Stock `mflux`)

| Host & Resolution | Variant | Warm Total | Steady Step / VAE | Peak RAM | Speedup vs Same-Host Stock `mflux` | PSNR / SSIM | Notes |
|---|---|---:|---|---:|---:|---:|---|
| **M5 Air** `512×512` | **`mlx-het-turbo` (`Q8 + MIL ANE`)** | **`6.49 s`** | **`1.49 s/step`** / `0.35 s` | `8.53 GB` | **`3.05×`** (vs `19.80 s`) | `28.32 dB` / **`0.9450`** | Fanless 8c NAX + 16c ANE |
| **M5 Air** `768×768` | **`mlx-het-turbo` (`Q8 + MIL ANE`)** | **`10.22 s`** | **`2.31 s/step`** / `0.90 s` | `10.27 GB` | **`2.95×`** (vs `30.15 s`) | `29.60 dB` / **`0.9526`** | 14% faster than 36 GB 30c M3 Max |
| **M5 Air** `1024×1024` | **`mlx-het-turbo` (`Q8 + MIL ANE`)** | **`21.80 s`** | **`4.48 s/step`** / `2.12 s` | `12.50 GB` | **`2.04×`** (vs `44.37 s`) | `31.22 dB` / **`0.9720`** | Faster than 36 GB 30c M3 Max |
| **M4 mini** `512×512` | **`mlx-het-turbo` (`Q8 + MIL ANE`)** | **`8.52 s`** | **`1.90 s/step`** / `0.52 s` | `8.53 GB` | **`2.89×`** (vs `~24.9 s`) | `28.01 dB` / **`0.9446`** | **`0` swapouts** |
| **M4 mini** `768×768` | **`mlx-het-turbo` (`Q8 + MIL ANE`)** | **`16.66 s`** | **`3.86 s/step`** / `1.10 s` | `10.27 GB` | **`3.47×`** (vs `~58.4 s`) | `27.37 dB` / **`0.9315`** | **`0` vs `1.24M` stock swapouts** |
| **M4 mini** `1024×1024` | **`mlx-het-turbo` (`Q8 + MIL ANE`)** | **`32.70 s`** | **`6.92 s/step`** / `2.10 s` | `12.75 GB` | — | — | Zero OOM |

### 3. Apple M3 Max (`36 GB UMA` · Z-Image-Turbo & Qwen-Image-2.1-Turbo vs Stock `mflux`)

| Model & Resolution | Variant | Steps | Warm Total | Steady Step / VAE | Peak RAM | Speedup vs Stock `mflux` | PSNR / SSIM |
|---|---|---:|---:|---|---:|---:|---:|
| `Z-Image-Turbo` `512²` | **`mlx-het-turbo` Fast (`BF16+ANE`)** | 4/4 | **`6.21 s`** | **`1.42 s/step`** / `0.19 s` | `13.71 GB` | **`3.30×`** (vs `20.46 s` 9s) | `33.17 dB` / **`0.9758`** |
| `Z-Image-Turbo` `768²` | **`mlx-het-turbo` Fast (`BF16+ANE`)** | 4/4 | **`11.90 s`** | **`2.71 s/step`** / `0.79 s` | `14.86 GB` | **`3.66×`** (vs `43.63 s` 9s) | `32.44 dB` / **`0.9771`** |
| `Z-Image-Turbo` `1024²` | **`mlx-het-turbo` Fast (`BF16+ANE`)** | 4/4 | **`22.52 s`** | **`5.15 s/step`** / `1.54 s` | `16.77 GB` | **`3.36×`** (vs `75.57 s` 9s) | `31.92 dB` / **`0.9753`** |
| `Qwen-Image-2.1` `512²` | **`mlx-het-turbo` Fast / Exact** | 4/8 · 8/8 | **`7.19 s`** / **`13.83 s`** | **`1.67 s/step`** / `0.44 s` | `15.94 GB` | **`9.97×`** / **`5.18×`** (vs `71.70 s`) | `39.65 dB` / **`0.9950`** |
| `Qwen-Image-2.1` `768²` | **`mlx-het-turbo` Fast / Exact** | 4/8 · 8/8 | **`14.29 s`** / **`24.37 s`** | **`2.74 s/step`** / `1.33 s` | `17.41 GB` | **`7.69×`** / **`4.51×`** (vs `109.88 s`) | `41.75 dB` / **`0.9968`** |
| `Qwen-Image-2.1` `1024²` | **`mlx-het-turbo` Fast / Exact** | 4/8 · 8/8 | **`36.08 s`** / **`50.88 s`** | **`5.77 s/step`** / `2.38 s` | `19.47 GB` | **`3.43×`** / **`2.43×`** (vs `123.73 s`) | `37.79 dB` / **`0.9936`** |

*\*Note: `mlx-het-turbo`'s 10-bit-mantissa `FP16` VAE achieves **`52.31–61.3 dB PSNR / 0.9989–0.9998 SSIM`** against full `FP32` VAE with **`0` kernel swapouts** across all M3 Max runs.*

---

## Adaptive Scaling Across All Apple Silicon Tiers

At startup, the engine inspects unified memory and hardware capabilities to select the optimal execution profile automatically:

| Memory Tier | Representative Systems (`M1 – M6+`) | Active Execution Profile | Scaling Behavior |
|---|---|---|---|
| **16 GB – 24 GB** | **Mac mini (`M1–M4`)**, **MacBook Air (`M1–M5`)** | 4-Layer NVMe Text Stream + `Packed Q8` DiT (or NAX `Dense BF16` on `24 GB M5+`) + Compact `win=2..3` IOSurface ANE + Pure-NHWC FP16 VAE | Shrinks active memory from `21–28 GB` to **`8.5–12.8 GB`**, eliminating Swap stalls; **M4** runs 83–86% on 38-TOPS MIL ANE, while **M5** balances 8c GPU-NAX (`11.9 TF`) + MIL ANE (`16.5 TF`) |
| **32 GB – 48 GB** | MacBook Pro / Mac Studio (`Pro / Max`), **M6 Base (`32 GB`)** | 4-Layer NVMe Text Stream + **Full `Dense BF16` DiT** + Ring-Prefetched IOSurface ANE (Dual-Slot on M6 Dual 16c ANE) | Frees `4.3–8.8 GB` from the idle text encoder to run full `simdgroup_matrix` / NAX BF16 throughput alongside single- or dual-cluster ANE concurrency |
| **64 GB – 512 GB** | **Mac Studio / Mac Pro (`M1–M6 Ultra`, 64 GB+ `Max`)** | **Resident Text Encoder (`< 0.1s` cold)** + **Full `Dense BF16` DiT** + **Full 30/32-Layer Resident ANE Pool (`win=30/32`)** + 10 GB Metal Pool | Scales `Dense BF16` / NAX linearly across 40–80+ GPU cores with zero `MLModel` ring-load overhead across multi-cluster ANE |

For the formal systems analysis, roofline derivations, and mathematical proofs, see the **[Technical Report (PDF)](paper/mlx_het_turbo_arxiv.pdf)**; for the complete archive of 13 falsified hypotheses (including 3-way `GPU + ANE + CPU AMX` SoC power-wall analysis, `aned` IPC lock serialization, and single-layer SLC cache vs cross-layer DRAM equilibrium), see **[docs/OPTIMIZATION_METHODOLOGY.zh-CN.md](docs/OPTIMIZATION_METHODOLOGY.zh-CN.md)**.

---

## Mac Ecosystem Toolkit (`v0.4.0`)

- **Auto-Nash Silicon Calibrator & Diagnostics**: `mlx-het-turbo calibrate` probes live host GPU (`BF16`/NAX + `Q8`), ANE (`MIL` / `NNv7`), and dual-stream ANE scaling in ~4 seconds, caching optimal split ratios to `~/.cache/mlx-het-turbo/chip_profile.json`. Run `mlx-het-turbo doctor` for full silicon/bridge/cache diagnostics.
- **Reusable Core SDK (`mlx_het_turbo.core`)**: `detect_chip_profile()` (`M1–M6+`), `HetANEPool` (single & M6 dual-slot zero-copy IOSurface + DLPack), `HetLoRAOverlay` (zero-recompile GPU residual LoRA stacking), and `HetLLMPrefillBlock` (drop-in long-context SwiGLU prefill accelerator for MLX LLMs).
- **Native Full-Window SwiftUI macOS App**: `make app` builds and launches `macos/MLXHetTurboApp/` (`MLX Het Turbo.app`) with zero external dependencies, light/dark themes, and live Darwin Mach `host_statistics64` memory and GPU/ANE Nash telemetry across Studio, Gallery, Silicon, and Runtime panes (`make menubar` also remains available as a lightweight menu bar helper).
- **ComfyUI Custom Nodes**: Copy or symlink `integrations/comfyui_mlx_het_turbo` into `ComfyUI/custom_nodes/` for `MLXHetTurboGenerate` & `MLXHetTurboStatus`.
- **Homebrew Formula & One-Line Installer**: `packaging/homebrew/mlx-het-turbo.rb` and `bash scripts/install.sh` (auto-provisions Python 3.13 + Swift bridge + `doctor`).
- **6-Tool Native stdio MCP Server & OpenAI API**: `list_image_models`, `generate_local_image`, `get_hardware_telemetry`, `calibrate_apple_silicon`, `unload_model`, `list_recent_images`, plus `GET/POST /v1/models`, `/v1/images/generations`, `/api/hardware`, `/api/calibrate`.

## Quick Start

```bash
# 1. One-line install (provisions Python 3.13, MLX, CoreMLTools 9, Swift ANE bridge & doctor)
make install

# 2. Run 4-second on-device Auto-Nash calibration & diagnostics
make calibrate
make doctor

# 3. Download checkpoints (Z-Image-Turbo, Qwen-Image-2.1-Turbo, and/or FLUX.1-schnell-8bit)
source .venv/bin/activate
HF_HUB_DISABLE_XET=1 huggingface-cli download mflux-community/z-image-turbo-mflux-q8 \
  --local-dir models/z-image-turbo-mflux-q8
HF_HUB_DISABLE_XET=1 huggingface-cli download OsaurusAI/Qwen-Image-2.1-Turbo-mflux-8bit \
  --local-dir models/Qwen-Image-2.1-Turbo-mflux-8bit

# 4. Compile local INT8 CoreML ANE caches (auto-selects MIL on M4+ / NNv7 on M1–M3, zero Xcode required!)
make export-ane

# 5. Launch Native macOS Desktop App, Studio Server, or Benchmarks
make app            # Build & launch flagship full-window native macOS SwiftUI app (`MLX Het Turbo.app`)
make serve-zimage   # Resident Web Studio + OpenAI API (http://127.0.0.1:8088)
make bench          # Live COLD/WARM benchmark + vm_stat zero-swap proof (--submit-json supported)
make bench-prefill  # Live GPU + ANE long-context LLM SwiGLU prefill benchmark
make test           # Full 33-test unit, SDK, API, MCP & CLI test suite
```

### OpenAI API & Native MCP Server

- **OpenAI-Compatible Endpoint** (Open WebUI, Cherry Studio, LobeChat, `openai` SDK):
  - Base URL: `http://127.0.0.1:8088/v1` (`GET /v1/models` · `POST /v1/images/generations`)
  - API Key: `local-no-key-needed`
- **Native stdio MCP Server** (Claude Code, Cursor, Codex, Antigravity):
  ```json
  {
    "mcpServers": {
      "mlx-het-turbo": {
        "command": "/path/to/mlx-het-turbo/.venv/bin/mlx-het-turbo",
        "args": ["mcp", "--server-url", "http://127.0.0.1:8088"]
      }
    }
  }
  ```

## Citation

```bibtex
@techreport{liu2026mlxhetturbo,
  title       = {Breaking the Single-Accelerator Roofline on Unified Memory: Zero-Copy GPU--ANE Co-Scheduling, Scale-Equivariant FP16 Decoding, and Flash-Tiered Diffusion Inference on Apple Silicon},
  author      = {Liu, Tao},
  institution = {mlx-het-turbo Open Source Project},
  year        = {2026},
  doi         = {10.5281/zenodo.24894431},
  url         = {https://doi.org/10.5281/zenodo.24894431}
}
```

## License

Released under **Apache-2.0** ([LICENSE](LICENSE)). Model checkpoints follow their respective upstream licenses.

Author: Tao Liu (<liu28719976@gmail.com>) · Hugging Face: [@Nickname4th](https://huggingface.co/Nickname4th)

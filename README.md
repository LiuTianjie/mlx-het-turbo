<div align="center">

# mlx-het-turbo

**Apple Silicon Heterogeneous Diffusion Inference Engine · Metal GPU + Apple Neural Engine + NVMe Co-Scheduling**

[English](README.md) · [简体中文](README.zh-CN.md) · [Technical Report (PDF)](paper/mlx_het_turbo_arxiv.pdf) · [Hugging Face Blog](https://huggingface.co/blog/Nickname4th/mlx-het-turbo-m3-max) · [Methodology & Experiment Archive (ZH)](docs/OPTIMIZATION_METHODOLOGY.zh-CN.md)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24894431.svg)](https://doi.org/10.5281/zenodo.24894431)
[![Platform](https://img.shields.io/badge/Apple%20Silicon-M1%20%7C%20M2%20%7C%20M3%20%7C%20M4-141413?style=flat-square)](https://github.com/ml-explore/mlx)
[![Backend](https://img.shields.io/badge/Compute-Metal%20BF16%20%2B%20CoreML%20ANE%20IOSurface-2E5B32?style=flat-square)](#core-architecture)
[![Report](https://img.shields.io/badge/Paper-Technical%20Report%20(PDF)-1E40AF?style=flat-square)](paper/mlx_het_turbo_arxiv.pdf)
[![License](https://img.shields.io/badge/License-Apache--2.0-5C5B57?style=flat-square)](LICENSE)

</div>

---

`mlx-het-turbo` is a high-throughput Diffusion Transformer (DiT) inference engine and resident studio engineered for Apple Silicon Unified Memory Architecture (UMA). By co-scheduling **Metal `simdgroup_matrix` GPU cores**, **zero-copy `IOSurface` 16/32-core Apple Neural Engine (ANE)**, and **sliding-window NVMe sequential streaming**, it drives 6B–7B diffusion models to silicon roofline limits on a single Mac:

- **`Z-Image-Turbo` (6.0B DiT)**: **`6.21 s`** (`512²` Fast) / **`13.72 s`** (`512²` 9-step Exact, `0.9820 SSIM`) · **`12.12 s`** (`768²` Fast, `0.9771 SSIM`) / **`17.93 s`** (`768²` Balanced) / **`27.23 s`** (`768²` 9-step Exact) · **`23.08 s`** (`1024²` Fast) / **`52.19 s`** (`1024²` 9-step Exact) — up to **`3.60×` faster** than stock pipelines with `0` kernel swapouts
- **`Qwen-Image-2.1-Turbo` (7.0B DiT)**: **`7.19 s`** (`512²` Fast) / **`13.83 s`** (`512²` 8-step Exact, `0.9950 SSIM`) · **`14.29 s`** (`768²` Fast) / **`20.89 s`** (`768²` Balanced) / **`29.83 s`** (`768²` 8-step Exact, `0.9968 SSIM`) · **`36.08 s`** (`1024²` Fast) / **`55.37 s`** (`1024²` 8-step Exact) — up to **`9.97×` faster** than resident stock execution
- **`12.39 TFLOPS` Sustained Heterogeneous Layer Throughput** on M3 Max (`1.30×` above the 30-core GPU's `9.45 TFLOPS` physical ceiling)
- **Hardware-Adaptive Across All Apple Silicon Tiers**: Automatically scales from `16–24 GB Mac mini` (`M1/M2/M4`) and `32–48 GB Pro/Max` up to `64–512 GB M2/M3 Ultra` workstations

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

## Benchmarks (Apple M3 Max · 30-Core GPU · 16-Core ANE · 36 GB UMA)

### 1. Silicon Roofline Micro-Benchmarks

| Compute Path / Kernel | Workload | Latency | Throughput | Notes |
|---|---|---:|---:|---|
| MLX `float16 / bfloat16` GEMM | `4096 × 4096 × 4096` | `14.58 ms` | **`9.42 TFLOPS`** | 30-core GPU ceiling (`9.45 TF` in MPSGraph) |
| MLX `Dense BF16` 32-Layer Sweep | `QKV + FFN (S = 4096)` | `183.82 ms/layer` | **`8.95 TFLOPS`** | Cold cross-layer DRAM streaming |
| MLX `Packed Q8` 32-Layer Sweep | `QKV + FFN (S = 4096)` | `325.22 ms/layer` | `5.06 TFLOPS` | `Dense BF16` is **`1.77×` faster** at `S = 4096` |
| CoreML ANE Zero-Copy `IOSurface` | `Conv1x1 QKV (S = 896)` | `12.29 ms/layer` | **`7.32 TFLOPS`** | **`1.45×` faster** than XPC `MLMultiArray` (`17.87 ms`) |
| **Metal GPU + CoreML ANE Concurrent** | **Qwen-2.1 FFN (`S = 4096`)** | **`99.80 ms/layer`** | **`12.39 TFLOPS`** | **`1.30×` above single-GPU silicon ceiling (`129.99 ms`)** |

### 2. Z-Image-Turbo (`6.0B DiT + Qwen3-4B`)

| Resolution | Variant | Steps | Warm Total (Cold Prompt) | DiT / Steady Step / VAE | Peak RAM | Speedup | PSNR (dB) | SSIM |
|---|---|---:|---:|---|---:|---:|---:|---:|
| `512×512` | Stock `mflux` (4s / 9s) | 4 / 9 | `8.34 s` / `20.46 s` | — | `11.75 GB` | `1.00×` | `ref` | `1.0000` |
| `512×512` | **`mlx-het-turbo` Fast (`BF16`)** | 4/4 | **`6.21 s`** (`7.63 s`) | `5.95s` / **`1.48 s/step`** / `0.26s` | `13.98 GB` | **`3.30×`** (`1.34×` vs 4s) | `33.17`* | **`0.9758`** |
| `512×512` | **`mlx-het-turbo` Exact (`BF16`)** | 9/9 | **`13.72 s`** (`14.21 s`) | `13.45s` / **`1.48 s/step`** / `0.26s` | `13.98 GB` | **`1.49×`** | **`33.88`**\* | **`0.9820`** |
| `768×768` | Stock `mflux` (4 / 6 / 9-step) | 4 / 6 / 9 | `20.33 s` / `30.13 s` / `43.63 s` | — | `11.78 GB` | `1.00×` | `ref` | `1.0000` |
| `768×768` | **`mlx-het-turbo` Fast (`BF16+ANE`)** | 4/4 | **`12.12 s`** (`12.52 s`) | `11.37s` / **`2.80 s/step`** / `0.75s` | `15.89 GB` | **`3.60×`** (**`1.68×`** vs 4s) | **`32.44`** | **`0.9771`** |
| `768×768` | **`mlx-het-turbo` Balanced (`BF16+ANE`)** | 6/6 | **`17.93 s`** (`21.65 s`) | `17.15s` / **`2.84 s/step`** / `0.78s` | `15.89 GB` | **`2.43×`** (**`1.68×`** vs 6s) | **`31.55`** | **`0.9679`** |
| `768×768` | **`mlx-het-turbo` Exact (`BF16+ANE`)** | 9/9 | **`27.23 s`** (`28.35 s`) | `26.49s` / **`2.84 s/step`** / `0.74s` | `15.89 GB` | **`1.60×`** | **`30.51`** | **`0.9590`** |
| `1024×1024` | Stock `mflux` (4-step / 9-step) | 4 / 9 | `34.57 s` / `75.57 s` | `31.8s` / `8.05 s/step` / `2.38s` | `18.90 GB` | `1.00×` | `ref` | `1.0000` |
| `1024×1024` | **`mlx-het-turbo` Fast (`BF16+ANE`)** | 4/4 | **`23.08 s`** (`25.25 s`) | `21.57s` / **`5.32 s/step`** / `1.41s` | `18.51 GB` | **`1.50×`** (**`3.27×`** vs 9s) | **`31.92`** | **`0.9753`** |
| `1024×1024` | **`mlx-het-turbo` Exact (`BF16+ANE`)** | 9/9 | **`52.19 s`** (`53.79 s`) | `50.46s` / **`5.46 s/step`** / `1.73s` | `18.60 GB` | **`1.45×`** | **`30.78`** | **`0.9665`** |

*\*Note: `mlx-het-turbo`'s 10-bit-mantissa `FP16` VAE achieves **`52.31 dB PSNR / 0.9989 SSIM`** against full `FP32` VAE (stock `LOW_MEMORY` uses 7-bit-mantissa `bfloat16`).*

### 3. Qwen-Image-2.1-Turbo (`7.0B DiT + Qwen3-VL`)

| Resolution | Variant | Steps | Warm Total (Cold Prompt) | DiT / Steady Step / VAE | Peak RAM | Speedup vs Resident Stock | PSNR (dB) | SSIM |
|---|---|---:|---:|---|---:|---:|---:|---:|
| `512×512` | Stock `mflux` (resident / single) | 8/8 | `71.70 s` (`33.78 s`) | — | `21.63 GB` | `1.00×` | `ref` | `1.0000` |
| `512×512` | **`mlx-het-turbo` Fast (`(0,2,5,7)`)** | 4/8 | **`7.19 s`** (`12.05 s`) | `6.72s` / **`1.67 s/step`** / `0.45s` | `16.17 GB` | **`9.97×`** (**`4.70×`** vs single) | `24.27` | **`0.9110`** |
| `512×512` | **`mlx-het-turbo` Exact (`BF16`)** | 8/8 | **`13.83 s`** (`18.50 s`) | `13.40s` / **`1.67 s/step`** / `0.44s` | `16.12 GB` | **`5.18×`** (**`2.44×`** vs single) | **`39.65`** | **`0.9950`** |
| `768×768` | Stock `mflux` (resident / single) | 8/8 | `109.88 s` (`39.81 s`) | — | `26.50 GB` | `1.00×` | `ref` | `1.0000` |
| `768×768` | **`mlx-het-turbo` Fast (`BF16+ANE`)** | 4/8 | **`14.29 s`** (`20.82 s`) | `13.36s` / **`3.32 s/step`** / `0.91s` | `17.83 GB` | **`7.69×`** (**`2.79×`** vs single) | `16.52` | `0.7364` |
| `768×768` | **`mlx-het-turbo` Balanced (`BF16+ANE`)** | 6/8 | **`20.89 s`** (`28.35 s`) | `19.96s` / **`3.32 s/step`** / `0.91s` | `17.83 GB` | **`5.26×`** (**`1.91×`** vs single) | `22.58` | **`0.9468`** |
| `768×768` | **`mlx-het-turbo` Exact (`BF16+ANE`)** | 8/8 | **`29.83 s`** (`34.28 s`) | `27.86s` / **`3.36 s/step`** / `1.97s` | `17.78 GB` | **`3.68×`** (**`1.33×`** vs single) | **`41.75`** | **`0.9968`** |
| `1024×1024` | Stock `mflux` (8-step) | 8/8 | `123.73 s` | `109.4s` / `13.68 s/step` / `14.3s` | `28.40 GB` | `1.00×` | `ref` | `1.0000` |
| `1024×1024` | **`mlx-het-turbo` Fast (`BF16+ANE`)** | 4/8 | **`36.08 s`** (`36.59 s`) | `33.63s` / **`8.20 s/step`** / `2.43s` | `20.04 GB` | **`3.43×`** | `21.33` | **`0.9087`** |
| `1024×1024` | **`mlx-het-turbo` Exact (`BF16+ANE`)** | 8/8 | **`55.37 s`** (`57.44 s`) | `53.36s` / **`6.23 s/step`** / `1.99s` | `20.04 GB` | **`2.23×`** | **`37.79`** | **`0.9936`** |

---

## Adaptive Scaling Across All Apple Silicon Tiers

At startup, the engine inspects unified memory and hardware capabilities to select the optimal execution profile automatically:

| Memory Tier | Representative Systems (`M1 / M2 / M3 / M4`) | Active Execution Profile | Scaling Behavior |
|---|---|---|---|
| **16 GB – 24 GB** | **Mac mini (`M1 / M2 / M4`)**, MacBook Air | 4-Layer NVMe Text Stream + `Packed Q8` DiT + Compact `win=2..3` IOSurface ANE + Pure-NHWC FP16 VAE | Shrinks active memory from `21–28 GB` to **`7.0–9.6 GB`**, eliminating Swap stalls; on **M4 Mac mini** (`10-core GPU` + **38 TOPS** `16-core ANE`), ANE delivers an even larger share of total compute |
| **32 GB – 48 GB** | MacBook Pro / Mac Studio (`Pro / Max`), Mac mini (`M4 Pro`) | 4-Layer NVMe Text Stream + **Full `Dense BF16` DiT** + Ring-Prefetched IOSurface ANE | Frees `4.3–8.8 GB` from the idle text encoder to run full `simdgroup_matrix` BF16 throughput alongside 16-core ANE concurrency |
| **64 GB – 512 GB** | **Mac Studio / Mac Pro (`M1 / M2 / M3 Ultra`, 64 GB+ `Max`)** | **Resident Text Encoder (`< 0.1s` cold)** + **Full `Dense BF16` DiT** + **Full 30/32-Layer Resident ANE Pool (`win=30/32`)** + 10 GB Metal Pool | Scales `Dense BF16` linearly across 60–80 Ultra GPU cores (`20–28 TFLOPS`, `800 GB/s`) with zero `MLModel` ring-load overhead across the dual-die 32-core ANE |

For the formal systems analysis, roofline derivations, and mathematical proofs, see the **[Technical Report (PDF)](paper/mlx_het_turbo_arxiv.pdf)**; for the complete archive of 13 falsified hypotheses (including 3-way `GPU + ANE + CPU AMX` SoC power-wall analysis, `aned` IPC lock serialization, and single-layer SLC cache vs cross-layer DRAM equilibrium), see **[docs/OPTIMIZATION_METHODOLOGY.zh-CN.md](docs/OPTIMIZATION_METHODOLOGY.zh-CN.md)**.

---

## Quick Start

```bash
# 1. Install
make install

# 2. Download checkpoints
source .venv/bin/activate
HF_HUB_DISABLE_XET=1 huggingface-cli download OsaurusAI/Qwen-Image-2.1-Turbo-mflux-8bit \
  --local-dir models/Qwen-Image-2.1-Turbo-mflux-8bit
HF_HUB_DISABLE_XET=1 huggingface-cli download mflux-community/z-image-turbo-mflux-q8 \
  --local-dir models/z-image-turbo-mflux-q8

# 3. Compile local INT8 CoreML ANE caches (one-time build)
make export-ane

# 4. Launch & gracefully stop resident studio (http://127.0.0.1:8088)
./start.command     # One-click macOS launcher
./stop.command      # Gracefully stop server & reclaim GPU / ANE / OS page-cache memory
# or via terminal:
make serve          # Preloads Qwen-Image-2.1-Turbo
make serve-zimage   # Preloads Z-Image-Turbo
make stop           # Gracefully stop running server (`mlx-het-turbo stop`)

# 5. Reproduce benchmarks, zero-swap telemetry & run unit tests
make bench-summary  # Instant hardware tier & isolated telemetry report (`mlx-het-turbo bench --summary-only`)
make bench          # Live COLD/WARM benchmark (`mlx-het-turbo bench --model z-image-turbo --sizes 512,768,1024 --preset fast`)
make bench-ane      # Standalone zero-copy Swift IOSurface ANE micro-benchmark
make test           # Unit, API, MCP & benchmark CLI test suite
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
  author      = {Liu, Tianjie},
  institution = {mlx-het-turbo Open Source Project},
  year        = {2026},
  doi         = {10.5281/zenodo.24894431},
  url         = {https://doi.org/10.5281/zenodo.24894431}
}
```

## License

Released under **Apache-2.0** ([LICENSE](LICENSE)). Model checkpoints follow their respective upstream licenses.

Author: Tianjie Liu (<liu28719976@gmail.com>) · Hugging Face: [@Nickname4th](https://huggingface.co/Nickname4th)

<div align="center">

# mlx-het-turbo

**Heterogeneous Apple Silicon GPU × Neural Engine inference engine (`M1–M6+`) — powering [Picavinci](https://liutianjie.github.io/mlx-het-turbo/), its native macOS creative studio for local image generation, local ROI retouch, cinema audio-video (`MiniMax-H3 33.1B`), and LLM prefill**

[Website & Picavinci](https://liutianjie.github.io/mlx-het-turbo/) · [Download `.dmg` (v0.6.2)](https://github.com/LiuTianjie/mlx-het-turbo/releases/latest) · [English](README.md) · [简体中文](README.zh-CN.md) · [Benchmarks](#benchmarks) · [How It Works](#how-it-works) · [Paper (PDF)](paper/mlx_het_turbo_arxiv.pdf) · [Blog](https://huggingface.co/blog/Nickname4th/mlx-het-turbo-m3-max)

[![Website](https://img.shields.io/badge/Website-Picavinci%20%C3%97%20mlx--het--turbo-0B0D11?style=flat-square)](https://liutianjie.github.io/mlx-het-turbo/)
[![Release](https://img.shields.io/github/v/release/LiuTianjie/mlx-het-turbo?label=Picavinci&color=1F232A&style=flat-square)](https://github.com/LiuTianjie/mlx-het-turbo/releases/latest)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24894431.svg)](https://doi.org/10.5281/zenodo.24894431)
[![Platform](https://img.shields.io/badge/Apple%20Silicon-M1%20%7C%20M2%20%7C%20M3%20%7C%20M4%20%7C%20M5%20%7C%20M6-141413?style=flat-square)](https://github.com/ml-explore/mlx)
[![Backend](https://img.shields.io/badge/Compute-Metal%20GPU%20%2B%20CoreML%20ANE-2E5B32?style=flat-square)](#how-it-works)
[![License](https://img.shields.io/badge/License-Apache--2.0-5C5B57?style=flat-square)](LICENSE)

</div>

---

Most MLX, diffusion, and video tools on macOS run exclusively on the GPU. The 16-to-64-core Apple Neural Engine (ANE) sits unused the whole time, and on 16–36 GB Macs keeping a 4–32B text encoder resident next to a 6B–33B diffusion model pushes macOS straight into heavy SSD swapping.

`mlx-het-turbo` splits each heavy DiT and LLM layer across the **Metal GPU and CoreML ANE in parallel** over zero-copy unified memory, **streams giant text encoders (up to Qwen3-VL-32B) from NVMe SSD on demand** with zero disk writes, solves closed-form Auto-Nash schedules across **`M1–M6+` (including M5/M6 Ultra Dual-ANE & Metal 4 GPU-NAX)**, and fixes FP16 VAE overflow without losing quality.

Built directly on top of this engine is **[Picavinci](https://liutianjie.github.io/mlx-het-turbo/)** — our flagship, Apple-notarized native Swift 6 macOS creative studio (`Picavinci.app`, drag-to-Applications `.dmg`, zero-terminal 1-click onboarding, Sparkle 2 live auto-updates). The repository also ships a Web Studio, OpenAI-compatible Image & Video API, 8-tool MCP server, ComfyUI nodes, and reusable Python SDK (`mlx_het_turbo.core`).

---

## Picavinci — Native macOS Studio Powered by `mlx-het-turbo`

> **One engine, zero cloud fees, full Apple Silicon hardware utilization.**
> Download the notarized **[Picavinci `.dmg`](https://github.com/LiuTianjie/mlx-het-turbo/releases/latest)** or explore the interactive **[Official Website](https://liutianjie.github.io/mlx-het-turbo/)**.

<p align="center">
  <img src="docs/assets/picavinci_studio_dark.png" alt="Picavinci — Native macOS Darkroom Studio powered by mlx-het-turbo" width="100%"/>
</p>

<table>
  <tr>
    <td width="50%" align="center">
      <img src="docs/assets/picavinci_cinema_dark.png" alt="Picavinci Cinema Audio-Video with MiniMax-H3 33.1B" width="100%"/>
      <br/><sub><b>Cinema Audio-Video (MiniMax-H3 33.1B)</b> · 24fps + 32 kHz Stereo & live waveform HUD</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/assets/picavinci_retouch_dark.png" alt="Picavinci Local ROI Retouch" width="100%"/>
      <br/><sub><b>Local ROI Retouch (Qwen-Image-2.1)</b> · Brush/Box Mask, Luminance Histogram & 1:1 Zero-Drift Inpaint</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="docs/assets/picavinci_silicon_dark.png" alt="Picavinci Live Apple Silicon GPU x ANE Telemetry" width="100%"/>
      <br/><sub><b>Calm Apple Silicon Telemetry</b> · 60s Mach VM Memory Track & GPU × ANE Auto-Nash Equilibrium</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/assets/picavinci_engine_dark.png" alt="Picavinci Model Portals and OpenAI / MCP Runtime" width="100%"/>
      <br/><sub><b>Local Model Portals & Runtime</b> · 1-Click Load / Unload, OpenAI <code>/v1</code> API & 8-Tool MCP</sub>
    </td>
  </tr>
</table>

<details>
<summary>View Anodized Light Mode & Aspect-Aware Masonry Gallery</summary>
<br/>
<table>
  <tr>
    <td width="50%" align="center">
      <img src="docs/assets/picavinci_studio_light.png" alt="Picavinci Light Studio" width="100%"/>
      <br/><sub><b>Anodized Silver Light Studio</b> · Adaptive monochrome chrome</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/assets/picavinci_gallery_light.png" alt="Picavinci Aspect-Aware Masonry Gallery" width="100%"/>
      <br/><sub><b>Masonry Gallery & Lightbox</b> · Timestamps, generation duration badges & 120 Hz zoom</sub>
    </td>
  </tr>
</table>
</details>

### Headline Results

All numbers are measured live on real hardware against unmodified stock `mflux`, GPU-only MLX (for LLM prefill), or the unoptimized full-VAE baseline (for MiniMax-H3 33.1B) on the same Mac:

| Workload & Machine | Baseline | `mlx-het-turbo` | Key Result |
|---|---:|---:|---|
| **M5 MacBook Air (`16 GB`, fanless)** · Z-Image `768²` | `30.15 s` | **`10.22 s`** (`2.95×`) | 14% faster than a 36 GB 30-core M3 Max (`11.90 s`) |
| **M4 Mac mini (`16 GB`)** · Z-Image `768²` | `~58.4 s` (`1.24M` swapouts) | **`16.66 s`** (`3.47×`) | **`0` swapouts**, `10.27 GB` peak RAM |
| **M3 Max (`36 GB`)** · Qwen-Image-2.1 `512²` | `71.70 s` | **`7.19 s`** Fast / **`13.83 s`** Exact | **`9.97×`** / **`5.18×`** (`0.995` SSIM in Exact) |
| **M3 Max (`36 GB`)** · **MiniMax-H3 `33.1B`** `960×544` (`3.0s` 24fps + `32 kHz` audio) | `14m 20s` (`859.7 s`, `657K` swapouts) | **`~5m 53s`** Fast (`4s` v1.3) / **`10m 44s`** Exact (`8s` v1.2) | **`2.44×`** / **`1.34×`**, 100% Full Attention, `Sol-H3-VAE` `21.8 s` (`3.9×`) |
| **M4 Mac mini (`16 GB`)** · LLM Prefill (`L=2048`) | `132.77 ms` | **`33.10 ms`** (`4.01×`) | `14.60 TFLOPS`, `cos = 0.999984` |
| **M5 MacBook Air (`16 GB`)** · LLM Prefill (`L=2048`) | `49.45 ms` | **`26.80 ms`** (`1.84×`) | `18.03 TFLOPS` (`19.03 TF` peak), `cos = 0.999986` |

---

## Key Findings

1. **The ANE is worth waking up, especially on base chips.**
   On an M4 Mac mini, the 16-core ANE (`15.60 TFLOPS`) is over 4× faster than the 10-core GPU (`3.67 TFLOPS`) on large FFN layers. Splitting tokens across GPU + ANE speeds up long-context LLM prefill by `4.01×` and diffusion by `2.89×–3.47×`.
2. **16 GB Macs can run `1024×1024` with zero swap.**
   Reading the text encoder 4 layers at a time from `.safetensors` shards (`MADV_SEQUENTIAL`, `0 B` written to SSD) and freeing it before denoising cuts peak memory from `21–28 GB` down to `8.5–12.8 GB`. On a 16 GB M4 Mac mini, `768²` drops from `1.24M` swapouts to `0`.
3. **A fanless 16 GB M5 MacBook Air outperforms a 36 GB 30-core M3 Max.**
   M5's Metal 4 GPU-NAX (`11.93 TFLOPS` BF16) paired with CoreML 9 MIL ANE (`16.53 TFLOPS`) runs Z-Image `768²` in `10.22 s` and `1024²` in `21.80 s`, beating our 30-core M3 Max (`11.90 s` / `22.52 s`).
4. **Speed without sacrificing fidelity.**
   Even full-step `Exact` generation runs `2.43×–5.18×` faster than stock `mflux` (`0.994–0.997 SSIM` on Qwen-Image-2.1), and our exponent-shifted `FP16` VAE hits `61.3 dB PSNR / 0.9998 SSIM` against full `FP32`.
5. **Chip generations need different ANE paths, handled automatically in 4 seconds.**
   CoreML 9 `MIL` is `1.75×` faster than `NNv7` on M4/M5 (`16.53` vs `9.42 TFLOPS`), while SRAM-chunked `NNv7` is faster on M1–M3. `mlx-het-turbo calibrate` benchmarks your Mac locally (~4 s) and saves the optimal format and GPU/ANE split.

---

## What's Included

### Interfaces

| Interface | Use Case | Command |
|---|---|---|
| **Picavinci (`Picavinci.app`)** | Flagship native Swift 6 macOS creative studio built on `mlx-het-turbo` — Image, Local ROI Retouch, Cinema Audio-Video (`AVKit`), Masonry Gallery, Live Mach VM + GPU/ANE Auto-Nash telemetry, Sparkle 2 auto-updates | [Download `.dmg`](https://github.com/LiuTianjie/mlx-het-turbo/releases/latest) or `make app` |
| **Web Studio & OpenAI API** | Browser UI (`http://127.0.0.1:8088`) and `/v1/images/generations` + `/v1/videos/generations` for Open WebUI, Cherry Studio, LobeChat, or `openai` SDK | `make serve-zimage` / `make serve-minimax` |
| **stdio MCP Server** | 8 tools for Claude Code, Cursor, Codex, and Antigravity (`generate_local_image`, `edit_local_image`, `generate_local_video`, telemetry, calibration, etc.) | `mlx-het-turbo mcp` |
| **ComfyUI Custom Nodes** | `MLXHetTurboGenerate` and `MLXHetTurboStatus` with zero extra packages inside ComfyUI | Symlink `integrations/comfyui_mlx_het_turbo` |
| **Python SDK** (`mlx_het_turbo.core`) | Reusable `HetANEPool`, `select_video_het_policy`, `ChannelShardedVideoFFN`, `HetLLMPrefillBlock`, zero-recompile `HetLoRAOverlay`, and Auto-Nash calibrator | `import mlx_het_turbo.core` |

*(A lightweight menu bar app is also available via `make menubar`.)*

### Supported Models & Workloads

| Model / Workload | Modality & Size | Notes |
|---|---|---|
| **Z-Image-Turbo** | Image · 6.0B DiT + Qwen3-4B | Fast bilingual generation (`512²–1024²`), full GPU + ANE co-execution |
| **Qwen-Image-2.1-Turbo** | Image & Mask Edit · 7.0B DiT + Qwen3-VL | Photorealism, Chinese/English typography & mask-guided editing, GPU + ANE + `α = 2⁻⁵` FP16 VAE |
| **FLUX.1-schnell-Turbo** | Image · 12.0B MMDiT + T5-XXL + CLIP-L | 2-step Turbo and 4-step Fast rectified-flow generation |
| **MiniMax-H3 (Hailuo 3.0) Turbo** | **Cinema Audio-Video** · 33.1B DiT (`50L`) + Qwen3-VL-32B + `Sol-H3-VAE` + `BigVGAN` `32 kHz` | Joint 24 fps video + synchronized `32 kHz` stereo sound (`Fast 4-step v1.3` / `Exact 8-step v1.2`), 100% Full Attention, Channel-Sharded GPU + ANE, zero-swap 32B NVMe text streaming |
| **LLM SwiGLU Prefill (SDK)** | Any MLX SwiGLU layer | Drop-in `HetLLMPrefillBlock` (`1.77×–4.01×` faster, `cos > 0.99996`) |

Existing weights in your local Hugging Face Hub cache or custom model directories are discovered automatically.

---

## Quick Start

Requires an **Apple Silicon Mac (`M1–M6+`)** with **16 GB+ Unified Memory**. Xcode is not required.

### Option A — Download Picavinci Desktop App (Zero Terminal)

1. Download **`Picavinci-v0.6.2-macOS-arm64.dmg`** from [GitHub Releases](https://github.com/LiuTianjie/mlx-het-turbo/releases/latest) (Developer ID signed & Apple notarized).
2. Drag **`Picavinci.app`** to `/Applications` and open it.
3. Click **One-Click Setup** to automatically configure `mlx-het-turbo`, run 4-second Auto-Nash silicon calibration for your exact chip, and compile CoreML ANE caches automatically on first model load.

### Option B — Developer CLI, API & SDK

```bash
# 1. Install (Python 3.13, MLX, CoreMLTools 9, Swift ANE bridge & diagnostics)
make install

# 2. Run 4-second Auto-Nash calibration and environment check
make calibrate
make doctor

# 3. Download checkpoints (Image models or MiniMax-H3 33.1B Cinema Audio-Video)
source .venv/bin/activate
mlx-het-turbo download-model --model z-image-turbo
mlx-het-turbo download-model --model qwen-image-2.1-turbo
mlx-het-turbo download-model --model minimax-h3-turbo

# 4. Compile local INT8 CoreML ANE caches (MIL on M4+ / NNv7 on M1–M3)
make export-ane

# 5. Launch Picavinci, Web Studio, or benchmarks
make app            # Build & open Picavinci.app (Image + Local Retouch + Cinema Video)
make serve-zimage   # Resident Image Studio + OpenAI API (http://127.0.0.1:8088)
make serve-minimax  # Resident MiniMax-H3 Cinema Audio-Video Studio + /v1/videos/generations
make bench          # COLD/WARM diffusion benchmark + vm_stat zero-swap check
make bench-prefill  # GPU + ANE long-context LLM SwiGLU prefill benchmark
make test           # Unit, SDK, API, MCP & CLI test suite
```

Homebrew formula (`packaging/homebrew/mlx-het-turbo.rb`) and standalone installer (`bash scripts/install.sh`) are also included.

---

## Benchmarks

> All diffusion speedups compare strictly against **unmodified stock `mflux`** on the same machine. LLM prefill compares GPU+ANE against **GPU-only MLX** on the same machine. Raw JSON logs are in [benchmarks/results/](benchmarks/results/).

<p align="center">
  <img src="docs/assets/three_gen_benchmark.png" alt="Three-Generation Apple Silicon Benchmark Matrix: M3 Max, M4 Mac mini, and Fanless M5 MacBook Air" width="100%"/>
</p>

### 1. Silicon Roofline & Long-Context LLM Prefill (`M3 Max` · `M4` · `M5`)

| Host Mac (`Architecture`) | Auto-Nash Cal | GPU BF16 / Q8 | ANE Format & Peak FFN | Auto-Solved Nash Split (QKV / FFN) | LLM Prefill (`L=2048` GPU-Only → **GPU+ANE**) |
|---|---:|---:|---|---|---|
| **Apple M3 Max** (`applegpu_g15s`, 30c GPU + 16c ANE, 36 GB) | `2.28 s` | `8.91 / 7.09 TF` | `nnv7_sram_chunked` (`8.73 TF`) | `45.6% / 53.6%` (BF16) | `67.37 ms` (`9.18 TF`) → **`38.00 ms` (`16.28 TF`, `1.77×`, `cos=0.999968`)** |
| **Apple M4 Mac mini** (`applegpu_g16g`, 10c GPU + 38-TOPS ANE, 16 GB) | `4.57 s` | `3.67 / 2.95 TF` | `mlprogram_sram_chunked` (**`15.60 TF`**) | `83.5% / 86.2%` (Q8) | `132.77 ms` (`3.64 TF`) → **`33.10 ms` (`14.60 TF`, `4.01×`, `cos=0.999984`)** |
| **Apple M5 MacBook Air** (`applegpu_g17g`, 8c Metal 4 NAX + 16c ANE, 16 GB) | `4.09 s` | **`11.93`** / `7.08 TF` | `mlprogram_sram_chunked` (**`16.53 TF`**) | `57.6% / 62.5%` (BF16) · `69.3% / 73.4%` (Q8) | `49.45 ms` (`9.77 TF`) → **`26.80 ms` (`18.03 TF`, `1.84×`, `cos=0.999986`)** |

*On the fanless 8-core M5 Air, GPU-NAX BF16 reaches `11.93 TFLOPS` (`1.27×` above 30-core M3 Max), and CoreML 9 `MIL` (`16.53 TF`) is `1.75×` faster than `NNv7` (`9.42 TF`). Concurrent SwiGLU (`3840→10240→3840`, `S=2560`): BF16 GPU-only `62.55 ms` (`9.66 TF`) → GPU+ANE `37.44 ms` (`16.13 TF`, `1.67×`); Q8 GPU-only `92.79 ms` (`6.51 TF`) → GPU+ANE `42.67 ms` (`14.15 TF`, `2.17×`).*

### 2. Entry 16 GB Macs (`M5 MacBook Air` & `M4 Mac mini` · Z-Image-Turbo Fast `4/4`)

| Host & Resolution | Variant | Warm Total | Steady Step / VAE | Peak RAM | Speedup vs Same-Host Stock `mflux` | PSNR / SSIM | Notes |
|---|---|---:|---|---:|---:|---:|---|
| **M5 Air** `512×512` | `mlx-het-turbo` (`Q8 + MIL ANE`) | **`6.49 s`** | `1.49 s/step` / `0.35 s` | `8.53 GB` | **`3.05×`** (vs `19.80 s`) | `28.32 dB` / `0.9450` | Fanless 8c NAX + 16c ANE |
| **M5 Air** `768×768` | `mlx-het-turbo` (`Q8 + MIL ANE`) | **`10.22 s`** | `2.31 s/step` / `0.90 s` | `10.27 GB` | **`2.95×`** (vs `30.15 s`) | `29.60 dB` / `0.9526` | 14% faster than 36 GB 30c M3 Max |
| **M5 Air** `1024×1024` | `mlx-het-turbo` (`Q8 + MIL ANE`) | **`21.80 s`** | `4.48 s/step` / `2.12 s` | `12.50 GB` | **`2.04×`** (vs `44.37 s`) | `31.22 dB` / `0.9720` | Faster than 36 GB 30c M3 Max |
| **M4 mini** `512×512` | `mlx-het-turbo` (`Q8 + MIL ANE`) | **`8.52 s`** | `1.90 s/step` / `0.52 s` | `8.53 GB` | **`2.89×`** (vs `~24.9 s`) | `28.01 dB` / `0.9446` | `0` swapouts |
| **M4 mini** `768×768` | `mlx-het-turbo` (`Q8 + MIL ANE`) | **`16.66 s`** | `3.86 s/step` / `1.10 s` | `10.27 GB` | **`3.47×`** (vs `~58.4 s`) | `27.37 dB` / `0.9315` | `0` vs `1.24M` stock swapouts |
| **M4 mini** `1024×1024` | `mlx-het-turbo` (`Q8 + MIL ANE`) | **`32.70 s`** | `6.92 s/step` / `2.10 s` | `12.75 GB` | — | — | Zero OOM |

### 3. Workstation 36 GB (`M3 Max` · Z-Image-Turbo & Qwen-Image-2.1-Turbo)

| Model & Resolution | Variant | Steps | Warm Total | Steady Step / VAE | Peak RAM | Speedup vs Stock `mflux` | PSNR / SSIM |
|---|---|---:|---:|---|---:|---:|---:|
| `Z-Image-Turbo` `512²` | `mlx-het-turbo` Fast (`BF16+ANE`) | 4/4 | **`6.21 s`** | `1.42 s/step` / `0.19 s` | `13.71 GB` | **`3.30×`** (vs `20.46 s` 9s) | `33.17 dB` / `0.9758` |
| `Z-Image-Turbo` `768²` | `mlx-het-turbo` Fast (`BF16+ANE`) | 4/4 | **`11.90 s`** | `2.71 s/step` / `0.79 s` | `14.86 GB` | **`3.66×`** (vs `43.63 s` 9s) | `32.44 dB` / `0.9771` |
| `Z-Image-Turbo` `1024²` | `mlx-het-turbo` Fast (`BF16+ANE`) | 4/4 | **`22.52 s`** | `5.15 s/step` / `1.54 s` | `16.77 GB` | **`3.36×`** (vs `75.57 s` 9s) | `31.92 dB` / `0.9753` |
| `Qwen-Image-2.1` `512²` | `mlx-het-turbo` Fast / Exact | 4/8 · 8/8 | **`7.19 s`** / **`13.83 s`** | `1.67 s/step` / `0.44 s` | `15.94 GB` | **`9.97×`** / **`5.18×`** (vs `71.70 s`) | `39.65 dB` / `0.9950` *(Exact)* |
| `Qwen-Image-2.1` `768²` | `mlx-het-turbo` Fast / Exact | 4/8 · 8/8 | **`14.29 s`** / **`24.37 s`** | `2.74 s/step` / `1.33 s` | `17.41 GB` | **`7.69×`** / **`4.51×`** (vs `109.88 s`) | `41.75 dB` / `0.9968` *(Exact)* |
| `Qwen-Image-2.1` `1024²` | `mlx-het-turbo` Fast / Exact | 4/8 · 8/8 | **`36.08 s`** / **`50.88 s`** | `5.77 s/step` / `2.38 s` | `19.47 GB` | **`3.43×`** / **`2.43×`** (vs `123.73 s`) | `37.79 dB` / `0.9936` *(Exact)* |

*Note: Against full `FP32` VAE, the 10-bit-mantissa `FP16` VAE achieves `52.31–61.3 dB PSNR / 0.9989–0.9998 SSIM`, with `0` kernel swapouts across all M3 Max runs.*

### 4. Cinema Audio-Video (`MiniMax-H3 33.1B` · `960×544`, `73f = 3.04s` @ `24 fps` + `32 kHz` Stereo)

Measured live on a **36 GB Apple M3 Max** with **100% Full Attention** (no attention pruning or quality shortcuts), 4-layer NVMe `Qwen3-VL-32B` streaming, `Fast-Q8→BF16` GPU + `16c ANE` concurrent Channel-Sharded DiT (`50L`), and `BigVGAN` `32 kHz` stereo audio synthesis:

| Configuration | Steps | DiT Time | Video VAE (`Sol-H3` vs `36L`) | Total Time | Kernel Swapouts | Speedup vs Baseline |
|---|---:|---:|---:|---:|---:|---:|
| Baseline (`8step_v1.2`, 36L VAE, sequential) | 8 | `724.7 s` | `86.0 s` | `859.7 s` (`14m 20s`) | `656,796` | `1.00×` |
| **`mlx-het-turbo` Exact** (`8step_v1.2` + `Sol-H3-VAE` + Concurrent GPU/ANE) | 8 | `574.9 s` (`67–72 s/step`) | **`22.2 s`** (`3.88×`) | **`644.2 s` (`10m 44s`)** | **`35,600`** (`-18.4×`) | **`1.34×`** *(lossless)* |
| **`mlx-het-turbo` Fast** (`4step_v1.3` + `Sol-H3-VAE` + Concurrent GPU/ANE, warm) | 4 | **`~288 s`** (`69.7–74.7 s/step`) | **`21.8 s`** (`3.94×`) | **`~353 s` (`~5m 53s`)** | Low | **`2.44×`** |

*First-ever cold run of a newly compiled 4-step ANE shard set adds `~101 s` of one-time macOS `aned` E5RT compilation (`454.2 s` cold → `~353 s` warm thereafter). Audio `BigVGAN` `32 kHz` stereo synthesis takes `1.8 s`.*

### 5. Closed-Form Auto-Scaling Across Chips & Memory Tiers (`16 GB – 512 GB`, `M1–M6+ Ultra`)

At startup, `detect_chip_profile()`, `calibrate_host_silicon()`, and `select_video_het_policy()` solve a closed-form roofline + memory-budget equilibrium (`solve_video_nash_ratios`) — so newer, wider Apple Silicon chips scale automatically with zero manual tuning:

| Silicon & Memory Tier | Representative Macs (`M1–M6+`) | Image DiT Profile | Cinema Video (`MiniMax-H3 33.1B`) Profile |
|---|---|---|---|
| **16 GB – 24 GB** | Mac mini (`M1–M4`), MacBook Air (`M1–M5`) | 4-Layer NVMe Text Stream + `Packed Q8` DiT (`Dense BF16` on `24 GB M5+`) + `win=2..3` ANE + FP16 VAE (`8.5–12.8 GB` peak, `0` swap) | 4-Layer NVMe `Qwen3-VL-32B` Stream + `Fast-Q8` DiT (SSD-streamed on `<=16 GB M1–M3`) + MIL ANE `85%` offload on M4 (`win=2`) |
| **32 GB – 48 GB** | MacBook Pro / Mac Studio (`M1–M4 Pro/Max`, `M5 Pro 48G`) | 4-Layer NVMe Text Stream + `Dense BF16` DiT + Ring ANE (`win=3..8`) | 4-Layer NVMe `Qwen3-VL-32B` Stream + `Fast-Q8` (or `GPU-NAX BF16` on `48 GB M5+`) + Concurrent Channel-Sharded GPU/ANE (`win=3`) |
| **64 GB – 128 GB** | **M5 Max (`64–128 GB`)**, **M6 Max (`64–128 GB`)** | Resident Text Encoder + `Dense BF16` GPU-NAX + Full `30/32L` Resident ANE Pool | **`GPU-NAX BF16` + Full `50L` Resident ANE Pool (`win=50`)** + Dual-ANE concurrent tile streaming on M6 (`32c`) |
| **192 GB – 512 GB** | **M5 Ultra (`192 GB+`)**, **M6 Ultra (`256–512 GB`)**, **M7+ Ultra** | Fully Resident Stack + Dual-Slot ANE + 10 GB Metal Pool | **Resident `Qwen3-VL-32B` + `GPU-NAX BF16` + `32c/64c` Dual-ANE Concurrent Tile Streams (`win=50`)**; auto-switches to **Pure GPU-NAX Bypass** whenever measured GPU exceeds effective ANE by `>= 8×` |

### Sample Outputs

<p align="center">
  <img src="docs/assets/showcase_grid.png" alt="Native Local Renders on Apple Silicon" width="90%"/>
</p>

<details>
<summary>Animated overview & 1080p walkthrough video</summary>
<br/>
<p align="center">
  <a href="docs/assets/promo_launch.mp4">
    <img src="docs/assets/promo_launch.gif" alt="mlx-het-turbo Heterogeneous Inference Overview (Click for 1080p MP4)" width="100%"/>
  </a>
</p>
</details>

---

## How It Works

```mermaid
flowchart TD
    UI["macOS Swift 6 App (Image · Edit · AVKit Video) · Web Studio · OpenAI Image/Video API · 8-Tool MCP · ComfyUI · SDK"]
    ENG["ResidentEngine + BaseMediaAdapter + Closed-Form Auto-Nash Planner (M1–M6+ Ultra)"]
    TXT["Stage 1: 4-Layer NVMe Text Stream (Qwen3-4B / Qwen3-VL-32B · MADV_SEQUENTIAL · 0 B SSD Writes)"]
    DIT["Stage 2: Token-Sharded Image/LLM & Channel-Sharded 50L Video DiT"]
    subgraph UMA["Zero-Copy Unified Memory (UMA)"]
        GPU["Metal GPU via MLX (Dense BF16 / GPU-NAX / Fast-Q8 · Prefix / GPU Channels)"]
        ANE["CoreML ANE via Swift Bridge (IOSurface + DLPack · Single or 32c/64c Dual-ANE Streams)"]
    end
    VAE["Stage 3: Pure-NHWC FP16 Image VAE (α=2^-5 · 61.3 dB) & Sol-H3-VAE + BigVGAN 32 kHz Stereo"]

    UI --> ENG --> TXT --> DIT
    DIT --> GPU
    DIT --> ANE
    GPU --> VAE
    ANE --> VAE
```

### 1. Zero-Copy `IOSurface` + DLPack GPU & ANE Co-Scheduling
Standard CoreML `MLMultiArray` inference copies activation buffers over XPC to `aned` on every call, capping ANE throughput at `5.85 TFLOPS`. Our Swift bridge ([ane_ffn_bridge.swift](src/mlx_het_turbo/native/ane_ffn_bridge.swift)) backs inputs and outputs with `kCVPixelFormatType_OneComponent16Half` `IOSurface` pages bound through `MLPredictionOptions.outputBackings` and wrapped via `mx.from_dlpack` (`0.07 ms` vs `1.82 ms`). ANE DMA writes directly into locked unified memory, lifting M3 Max single-layer `Conv1x1` to `7.32 TFLOPS` (`1.45×`) with 0 bit mismatches across 11.01M FP16 elements, and reaching `15.60–16.53 TFLOPS` on M4/M5 with SRAM-chunked CoreML 9 `MIL`.

During denoising, Metal GPU dispatches `mx.async_eval` on the zero-offset prefix slice `x[:, :s_gpu, :]` before submitting `x[:, s_gpu:, :]` to ANE to hide driver latency. A modulo-$K$ async ring prefetcher (`~1.2 GB` wired RAM) rotates 60–64 compiled operators across all 30/32 blocks and is dual-slot ready for M6 Dual 16-Core ANE.

### 2. In-Place `Dense BF16` (`simdgroup_matrix` / NAX) Matrix Engine
In 32-layer cold-DRAM sweeps, `QuantizedLinear` (`q8`) falls from `8.2 TFLOPS` (single-layer cache) down to `5.06 TFLOPS` at `S = 4096` due to per-tile `uint32` bit-unpacking and scale ALU pressure, and cannot use Metal 4 NAX units. When memory allows, `mlx-het-turbo` unpacks fused `W_qkv`, `W_out`, `W_gate_up`, and `W_down` tensors in-place into dense `bfloat16` and rebinds module attributes to zero-copy `nn.Linear` views with no duplicate weight residency. This sustains `8.95 TFLOPS` on M3 Max (`1.77×` faster at `1024²`) and `11.93 TFLOPS` on M5 GPU-NAX.

### 3. Zero-Write 4-Layer NVMe Text Streaming
Text encoders occupy `4.3–8.8 GB` yet run only once before denoising. [ssd_flash.py](src/mlx_het_turbo/optimizations/ssd_flash.py) and [fast_text.py](src/mlx_het_turbo/optimizations/fast_text.py) strip padding waste, serve repeat prompts in `0.000 s` from a 32-entry LRU, and on cold prompts issue read-only `madvise(MADV_SEQUENTIAL | MADV_WILLNEED)` over contiguous `.safetensors` shards (`~6.5 GB/s` sequential read-ahead) while evaluating 4 transformer layers at a time. Transient overhead drops from `+8.8 GB` to `+0.88 GB`, `0 B` are written to SSD, and text encoder RAM returns to `0.00 GB` before DiT starts.

### 4. Exact Radix-2 ($\alpha = 2^{-5}$) Pure-NHWC FP16 VAE
Rebuilding the VAEs in pure `NHWC` ([qwen21_fast_vae.py](src/mlx_het_turbo/optimizations/qwen21_fast_vae.py), [zimage_fast.py](src/mlx_het_turbo/optimizations/zimage_fast.py)) removes 30+ full-image transposes and folds `ChannelNorm` into `mx.fast.rms_norm`. However, `Qwen21VAE` residual activations peak at `3.45×10⁵` at `1024×1024`, overflowing `FP16` (`65,504`) into `Inf/NaN` black patches, while falling back to 7-bit-mantissa `BF16` loses `~10 dB` PSNR.

Because the final `norm_out` (`RMSNorm`) is strictly scale-invariant ($\text{RMSNorm}(\alpha x) \equiv \text{RMSNorm}(x)$), we apply an exact power-of-two factor $\alpha = 2^{-5} = \frac{1}{32}$ across `up_blocks[3:]`. This subtracts `5` from the IEEE-754 FP16 exponent with zero mantissa rounding, caps peak activations at `10,792`, and cancels identically inside `norm_out`. Result: `61.3 dB PSNR / 0.9998 SSIM` vs `FP32` in `0.18–0.35 s` (`512²`) and `1.06–1.49 s` (`1024²`).

<p align="center">
  <img src="docs/assets/pixel_diff_proof.png" alt="Scale-Equivariant alpha=2^-5 FP16 VAE Activation Envelope and PSNR Fidelity" width="100%"/>
</p>

### 5. Graph Compilation, Final-Layer Pruning & Trajectory Scheduling
- Closure-captured weights eliminate `+340 ms/step` explicit-argument `@mx.compile` overhead, and `shapeless=True` cross-attention gives `0.00 ms` recompilation across variable prompt lengths.
- On `Z-Image-Turbo`, Layer 29 caption outputs are discarded immediately before unpatchify; pruning final-layer caption Query, Attention Out, SwiGLU FFN, and Head alongside stacked `BF16 adaLN` saves compute with 0 bit error.
- On 8-step distilled `Qwen-Image-2.1`, anchor steps `(0, 2, 5, 7)` with first-order $\sigma$-Taylor extrapolation ([taylorseer.py](src/mlx_het_turbo/optimizations/taylorseer.py)) reach `0.9110 SSIM` in 4 DiT evaluations.

### Falsified Ideas (13 Negative Experiments)

We also benchmarked and dropped 13 approaches that looked promising on paper but regressed on real UMA hardware (full quantitative archive in [docs/OPTIMIZATION_METHODOLOGY.zh-CN.md](docs/OPTIMIZATION_METHODOLOGY.zh-CN.md) and the [Paper](paper/mlx_het_turbo_arxiv.pdf)). Three representative findings:

- **3-way `GPU + ANE + CPU AMX` (`1.01–1.03×` net):** AMX reaches `2.03 TF` alone, but adding `~18 W` CPU power and `604 MB/layer` FP32 reads hits the SoC power/bandwidth wall and downclocks the GPU. Two-way `GPU + ANE` (`~5 W` ANE) wins cleanly.
- **Multi-threaded ANE model prefetching (`0.937 s → 1.534 s` regression):** `aned` holds a global IPC lock during `MLModel` loading, stalling active predictions. Dedicated serial queues per pool fixed it.
- **Tuning Nash ratios from single-layer microbenchmarks:** Looping a single layer keeps `236 MB` weights hot in SLC/L2 cache, overstating GPU speed by ~20% vs 30-layer cold-DRAM sweeps; non-zero GPU slice offsets also forced `3.84 GB/step` copies inside `@mx.compile`.

---

## Integrations and Python SDK

### OpenAI-Compatible Image & Video API
Compatible with Open WebUI, Cherry Studio, LobeChat, and the `openai` SDK:
- **Base URL:** `http://127.0.0.1:8088/v1` (`GET /v1/models` · `POST /v1/images/generations` · `POST /v1/videos/generations` · `POST /api/generate/video` · `/api/hardware` · `/api/calibrate`)
- **API Key:** `local-no-key-needed`

### Native stdio MCP Server (Claude Code, Cursor, Codex, Antigravity)
Provides 8 tools: `list_image_models`, `generate_local_image`, `edit_local_image`, `generate_local_video`, `get_hardware_telemetry`, `calibrate_apple_silicon`, `unload_model`, and `list_recent_images`.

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

### ComfyUI Custom Nodes
Symlink or copy [`integrations/comfyui_mlx_het_turbo`](integrations/comfyui_mlx_het_turbo/README.md) into `ComfyUI/custom_nodes/` for `MLXHetTurboGenerate` and `MLXHetTurboStatus`.

### Python SDK (`mlx_het_turbo.core`)
- `detect_chip_profile()` — detects `M1–M6+` architecture, Metal 4 NAX, CoreML MIL support, and 32c/64c Dual-ANE (`Ultra` & `M6+`).
- `calibrate_host_silicon()` — runs the 4-second Auto-Nash probe and writes `~/.cache/mlx-het-turbo/chip_profile.json` (`schema_version=2`, Image + Video ratios).
- `select_video_het_policy()` — closed-form Video DiT execution planner (`GPU-NAX BF16`, `Fast-Q8`, `Dual-ANE` concurrent tile streaming, `50L` residency, and Pure GPU-NAX bypass).
- `HetANEPool` — single- and dual-slot zero-copy `IOSurface` + DLPack CoreML ANE pool.
- `HetLoRAOverlay` — zero-recompile GPU residual LoRA stacking (`< 1e-4` error, `.safetensors` compatible).
- `HetLLMPrefillBlock` — drop-in GPU + ANE long-context SwiGLU prefill accelerator for MLX LLMs.

---

## Paper and Citation

- **Technical Report (10-page PDF):** [paper/mlx_het_turbo_arxiv.pdf](paper/mlx_het_turbo_arxiv.pdf) · DOI [`10.5281/zenodo.24894431`](https://doi.org/10.5281/zenodo.24894431)
- **Blog Post:** [Hugging Face Blog](https://huggingface.co/blog/Nickname4th/mlx-het-turbo-m3-max)
- **Experiment Archive & 13 Falsified Hypotheses (ZH):** [docs/OPTIMIZATION_METHODOLOGY.zh-CN.md](docs/OPTIMIZATION_METHODOLOGY.zh-CN.md)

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

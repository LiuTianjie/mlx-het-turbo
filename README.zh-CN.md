<div align="center">

# mlx-het-turbo

**Apple Silicon 全代异构 AI 推理工具集（`M1–M6+`）· Metal GPU / NAX + Apple Neural Engine + NVMe 协同调度**

[English](README.md) · [简体中文](README.zh-CN.md) · [Technical Report (PDF)](paper/mlx_het_turbo_arxiv.pdf) · [Hugging Face Blog](https://huggingface.co/blog/Nickname4th/mlx-het-turbo-m3-max) · [架构方法论与实验录](docs/OPTIMIZATION_METHODOLOGY.zh-CN.md)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24894431.svg)](https://doi.org/10.5281/zenodo.24894431)
[![Platform](https://img.shields.io/badge/Apple%20Silicon-M1%20%7C%20M2%20%7C%20M3%20%7C%20M4%20%7C%20M5%20%7C%20M6-141413?style=flat-square)](https://github.com/ml-explore/mlx)
[![Backend](https://img.shields.io/badge/Compute-Metal%204%20NAX%20%2B%20CoreML%209%20MIL%20ANE-2E5B32?style=flat-square)](#核心架构设计)
[![Report](https://img.shields.io/badge/Paper-Technical%20Report%20(PDF)-1E40AF?style=flat-square)](paper/mlx_het_turbo_arxiv.pdf)
[![License](https://img.shields.io/badge/License-Apache--2.0-5C5B57?style=flat-square)](LICENSE)

</div>

---

`mlx-het-turbo`（`v0.4.0`）是面向 Apple Silicon 统一内存架构（`M1–M6+`）打造的原生 macOS 异构 AI 推理工具集与常驻生成工作台。通过 **Metal GPU（`simdgroup_matrix` 与 M5/M6 核内 NAX）**、**零拷贝 `IOSurface` + DLPack CoreML ANE（M4+ 自动路由 `MLProgram` MIL / M1–M3 自动路由 SRAM 分块 `NNv7`，原生支持 M6 双 16 核 ANE 双流并发）** 与 **4 层 NVMe 顺序流** 协同调度，同时加速文生图扩散推理与长上下文 LLM Prefill：

- **三代 Apple Silicon 真机实测验证（`M3 Max` · `M4 Mac mini` · `M5 MacBook Air`）**（所有扩散加速比严格对标原版 `mflux`，取最佳实测成绩）：
  - **Apple M4 Mac mini（`16 GB`，10 核 GPU + 38 TOPS ANE）**：`Z-Image-Turbo` Fast **`8.52 s`**（`512²`，较原版 **`2.89×`**）· **`16.66 s`**（`768²`，较原版 **`3.47×`**，**`0` Swap 换出** vs 原版 `124 万` 次）· **`32.70 s`**（`1024²`）· LLM Prefill SwiGLU **`33.10 ms`（`14.60 TFLOPS`，较 M4 纯 GPU 快 `4.01×`）**
  - **Apple M3 Max（`36 GB`，30 核 GPU + 16 核 ANE）**：`Z-Image-Turbo` Fast **`6.21 s`**（`512²`，**`3.30×`**）· **`11.90 s`**（`768²`，**`3.66×`**）· **`22.52 s`**（`1024²`，**`3.36×`**）· `Qwen-Image-2.1-Turbo` **`7.19 s`** Fast（**`9.97×`**）/ **`24.37 s`**（`768²` 8 步满血，**`4.51×`**）/ **`50.88 s`**（`1024²` 8 步满血，**`2.43×`**）· LLM Prefill **`38.00 ms`（`16.28 TFLOPS`，`1.77×`）**
  - **Apple M5 MacBook Air（`16 GB`，8 核 Metal 4 GPU-NAX + 16 核 ANE，无风扇）**：`Z-Image-Turbo` Fast **`6.49 s`**（`512²`，较同机原版 `19.80 s` 快 **`3.05×`**）· **`10.22 s`**（`768²`，较同机原版 `30.15 s` 快 **`2.95×`**，`0.9526 SSIM`，比 36 GB 30 核 M3 Max 快 14%）· **`21.80 s`**（`1024²`，`4.48 s/步`，较同机原版 `44.37 s` 快 **`2.04×`**，`0.9720 SSIM`，略快于 36 GB 30 核 M3 Max）· GPU-NAX BF16 `11.93 TFLOPS` · CoreML 9 MIL ANE `16.53 TFLOPS`（较 NNv7 快 `1.75×`）· 真实权重 LLM Prefill **`26.80 ms`（`18.03 TFLOPS`，`1.84×`，`cos=0.999986`）**
- **Mac 工具链（`v0.4.0`）**：完整桌面级 **原生 SwiftUI macOS 客户端**（`MLX Het Turbo.app`，`make app`，浅/深双主题，Darwin Mach 实时硬件监控）、4 秒本机 **Auto-Nash 标定器**（`mlx-het-turbo calibrate`）、`mlx_het_turbo.core` **Python SDK**（`HetANEPool`、零重编译 **`HetLoRAOverlay`**、**`HetLLMPrefillBlock`**）、**FLUX.1-schnell-Turbo** 适配器、**ComfyUI 自定义节点**、**6 工具 MCP Server**、**Homebrew Formula** 与 `mlx-het-turbo doctor`。

<p align="center">
  <img src="docs/assets/three_gen_benchmark.png" alt="三代 Apple Silicon 真机异构性能矩阵：M3 Max · M4 Mac mini · 无风扇 M5 MacBook Air" width="100%"/>
</p>

<p align="center">
  <img src="docs/assets/macos_app_preview.png" alt="MLX Het Turbo 原生 macOS 桌面应用（浅色 Studio 创作台 & 深色 Silicon 芯片仪）" width="100%"/>
</p>

<p align="center">
  <a href="docs/assets/promo_launch.mp4">
    <img src="docs/assets/promo_launch.gif" alt="mlx-het-turbo 异构推理架构与实测总览（点击查看 1080p MP4）" width="100%"/>
  </a>
</p>

<p align="center">
  <img src="docs/assets/benchmark_overview.svg" alt="Benchmark Overview" width="100%"/>
</p>

<p align="center">
  <img src="docs/assets/showcase_grid.png" alt="Native Local Renders on M3 Max" width="92%"/>
</p>

---

## 核心架构设计

<p align="center">
  <img src="docs/assets/architecture.svg" alt="System Architecture" width="100%"/>
</p>

### 1. 零拷贝 `IOSurface`（`CVPixelBuffer` + `outputBackings`）GPU + ANE 同帧并发
常规 CoreML 推理通过跨进程 XPC 在应用与 `aned` 守护进程间拷贝张量缓冲区。我们在原生 Swift 桥接层（[ane_ffn_bridge.swift](src/mlx_het_turbo/native/ane_ffn_bridge.swift)）中直接构造 `kCVPixelFormatType_OneComponent16Half` 共享物理页帧缓冲，并绑定 `MLPredictionOptions.outputBackings` 让 ANE 硬件 DMA 直写统一内存锁页地址：
- 单层 ANE `Conv1x1` 实测有效吞吐从 `5.85 TFLOPS` 提升至 **`7.32 TFLOPS`（`1.45×`）**，1,101 万元素逐位比对 **0 bit 误差**；
- 采用 **GPU 先行异步投递（`mx.async_eval` 先于 ANE 提交）** 掩盖驱动层调度开销，按双方实测吞吐比切分全网 30/32 层 `QKV` 与 `SwiGLU FFN` token，实现毫秒级同步对齐；
- 内置 **模 $K$ 环形异步预取池**，以 `~1.2 GB` 锁页内存承载全网 60–64 个编译态算子轮转。

### 2. 原地 `Dense BF16`（`simdgroup_matrix`）矩阵引擎
真实 32 层冷缓存 DRAM 流式扫描证实：在大序列（`S = 1024..4096`）下，`q8` 量化矩阵乘因线程块内高频 `uint32` 解包与分组缩放计算，有效算力从 `8.2 TFLOPS` 跌落至 `5.06 TFLOPS`。引擎在内存预算充足时按层原地展开合并 `W_qkv`、`W_out`、`W_gate_up`、`W_down` 为稠密 `bfloat16` 张量，直接跑满 Apple GPU 硬件 `simdgroup_matrix` 单元（持续 **`8.95 TFLOPS`**，高分辨率跨层扫描提速 **`1.77×`**），并以零拷贝切片视图替换原模块层，消除双份权重驻留。

### 3. 四层滑动窗口 NVMe 顺序流式文本编码
针对推理过程中占大头却仅在首步前执行一次的 `4.3–8.8 GB` 文本编码器（[ssd_flash.py](src/mlx_het_turbo/optimizations/ssd_flash.py) & [fast_text.py](src/mlx_het_turbo/optimizations/fast_text.py)）：
- 剥离固定长度 Padding 冗余，直调原生因果 GQA 核并内置 32 条内存 LRU 秒级缓存（热命中 `0.000 s`）；
- 冷提示词编码对连续 `.safetensors` 分片施加 `madvise(MADV_SEQUENTIAL | MADV_WILLNEED)` 触发 XNU 内核 NVMe 顺序条带预读（`~6.5 GB/s`），以 **4 层滑动窗口** 流式求值并即时回收已执行层，将瞬态显存增量从 `+8.8 GB` 压缩至 **`+0.88 GB`**，去噪阶段编码器驻留归零，为 DiT 腾出完整物理内存空间。

### 4. 齐次尺度等变（$\alpha = 2^{-5}$）纯 NHWC FP16 VAE 解码器
重写全链路纯 `NHWC` 解码器（[qwen21_fast_vae.py](src/mlx_het_turbo/optimizations/qwen21_fast_vae.py) & [zimage_fast.py](src/mlx_het_turbo/optimizations/zimage_fast.py)），消除 30+ 次全图维度转置，并将 `ChannelNorm` 精确等价折叠为单算子 `mx.fast.rms_norm`。针对 `Qwen21VAE` 尾段残差幅值在 `1024×1024` 下飙升至 `3.45×10⁵`（超出 `FP16` `65,504` 上限）的问题，利用尾层 `RMSNorm` 的齐次尺度不变性 $\text{RMSNorm}(\alpha x) \equiv \text{RMSNorm}(x)$ 注入精确 2 的整数次幂 $\alpha = 2^{-5} = \frac{1}{32}$ 指数平移（10 位尾数 0 舍入误差），将全网幅值约束在 `10,792` 以内，以纯 `FP16` 速度达成相对 `FP32` **`61.3 dB PSNR / 0.9998 SSIM`** 的无损精度（`512²` 仅 `0.18–0.35 s`，`1024²` 仅 `1.06–1.49 s`）。

<p align="center">
  <img src="docs/assets/pixel_diff_proof.png" alt="Scale-Equivariant alpha=2^-5 FP16 VAE 激活包络与无损 PSNR 对照" width="100%"/>
</p>

### 5. 常量捕获动态形状图、末层死算力剪枝与蒸馏轨迹调度
- 通过闭包常量捕获消除 `@mx.compile` 显式权重入参带来的 `+340 ms/步` 调度损耗，并对跨注意力启用 `shapeless=True` 实现变长提示词 **`0.00 ms` 零重编译**；
- 针对联合注意力架构（`Z-Image`）实施 **末层（Layer 29）冗余文本 Token 零误差剪枝** 与预堆叠 `BF16 adaLN + FinalLayer` 融合，在不改变任何图像像素分布的前提下消除末层全部无用文本 Query/FFN/Head 计算；
- 内置错峰初始化预热与跨分辨率切换自动缓冲池回收；针对 8 步蒸馏轨迹设计锚点子序列 `(0, 2, 5, 7)` 配合 $\sigma$-Taylor 一阶外推（[taylorseer.py](src/mlx_het_turbo/optimizations/taylorseer.py)），4 次前向即可获得 `0.9110 SSIM` 结构保真度。

---

## 三代 Apple Silicon 真机性能基准（`M3 Max` · `M4` · `M5`）

> 所有端到端扩散加速比均严格仅对标**原版未改动 `mflux`**，并以当前最佳实测成绩为准。

### 1. 跨代硅片算力标定与 Auto-Nash 自动均衡（真机实测）

| 真机型号（架构） | 自动标定耗时 | GPU BF16 / Q8 | ANE 算子格式与峰值 FFN | 自动求解 Nash 配比（QKV / FFN） | LLM Prefill（`L=2048` 纯 GPU → **GPU+ANE**） |
|---|---:|---:|---|---|---|
| **Apple M3 Max**（`applegpu_g15s`，30 核 GPU + 16 核 ANE，36 GB） | `2.28 s` | `8.91 / 7.09 TF` | `nnv7_sram_chunked`（`8.73 TF`） | `45.6% / 53.6%`（BF16） | `67.37 ms`（`9.18 TF`）→ **`38.00 ms`（`16.28 TF`，`1.77×`，`cos=0.999968`）** |
| **Apple M4 Mac mini**（`applegpu_g16g`，10 核 GPU + 38 TOPS ANE，16 GB） | `4.57 s` | `3.67 / 2.95 TF` | `mlprogram_sram_chunked`（**`15.60 TF`**） | `83.5% / 86.2%`（Q8） | `132.77 ms`（`3.64 TF`）→ **`33.10 ms`（`14.60 TF`，`4.01×`，`cos=0.999984`）** |
| **Apple M5 MacBook Air**（`applegpu_g17g`，8 核 Metal 4 NAX + 16 核 ANE，16 GB） | `4.09 s` | **`11.93`** / `7.08 TF` | `mlprogram_sram_chunked`（**`16.53 TF`**） | `57.6% / 62.5%`（BF16）· `69.3% / 73.4%`（Q8） | `49.45 ms`（`9.77 TF`）→ **`26.80 ms`（`18.03 TF`，`1.84×`，`cos=0.999986`）** |

*无风扇 M5 MacBook Air SwiGLU（`3840→10240→3840`，`S=2560`）同帧并发实测：**BF16 NAX 纯 GPU `62.55 ms`（`9.66 TF`）→ GPU+ANE `37.44 ms`（`16.13 TF`，`1.67×`）**；**Q8 纯 GPU `92.79 ms`（`6.51 TF`）→ GPU+ANE `42.67 ms`（`14.15 TF`，`2.17×`）**。M5 上 CoreML 9 MIL（`16.53 TF`）较 NNv7（`9.42 TF`）快 **`1.75×`**，实证验证了 `g16+ → MIL`、`g13..g15 → NNv7` 的跨代自动路由定律。*

### 2. 入门 16 GB Apple Silicon（`M5 MacBook Air` 与 `M4 Mac mini` · Z-Image-Turbo `fast 4/4` 对比同机原生 `mflux`）

| 机型与分辨率 | 方案 | 热态总耗时 | 稳态单步 / VAE | 峰值内存 | 相对同机原生 `mflux` 加速比 | PSNR / SSIM | 亮点说明 |
|---|---|---:|---|---:|---:|---:|---|
| **M5 Air** `512×512` | **`mlx-het-turbo`（`Q8 + MIL ANE`）** | **`6.49 s`** | **`1.49 s/步`** / `0.35 s` | `8.53 GB` | **`3.05×`**（原版 `19.80 s`） | `28.32 dB` / **`0.9450`** | 无风扇 8 核 NAX + 16 核 ANE |
| **M5 Air** `768×768` | **`mlx-het-turbo`（`Q8 + MIL ANE`）** | **`10.22 s`** | **`2.31 s/步`** / `0.90 s` | `10.27 GB` | **`2.95×`**（原版 `30.15 s`） | `29.60 dB` / **`0.9526`** | 比 36 GB 30 核 M3 Max 快 14% |
| **M5 Air** `1024×1024` | **`mlx-het-turbo`（`Q8 + MIL ANE`）** | **`21.80 s`** | **`4.48 s/步`** / `2.12 s` | `12.50 GB` | **`2.04×`**（原版 `44.37 s`） | `31.22 dB` / **`0.9720`** | 略快于 36 GB 30 核 M3 Max |
| **M4 mini** `512×512` | **`mlx-het-turbo`（`Q8 + MIL ANE`）** | **`8.52 s`** | **`1.90 s/步`** / `0.52 s` | `8.53 GB` | **`2.89×`**（原版 `~24.9 s`） | `28.01 dB` / **`0.9446`** | **`0` Swap 换出** |
| **M4 mini** `768×768` | **`mlx-het-turbo`（`Q8 + MIL ANE`）** | **`16.66 s`** | **`3.86 s/步`** / `1.10 s` | `10.27 GB` | **`3.47×`**（原版 `~58.4 s`） | `27.37 dB` / **`0.9315`** | **`0` vs 原版 `124 万` 次 Swap** |
| **M4 mini** `1024×1024` | **`mlx-het-turbo`（`Q8 + MIL ANE`）** | **`32.70 s`** | **`6.92 s/步`** / `2.10 s` | `12.75 GB` | — | — | 全程零 OOM |

### 3. Apple M3 Max（`36 GB UMA` · Z-Image-Turbo 与 Qwen-Image-2.1-Turbo 对比原生 `mflux`）

| 模型与分辨率 | 方案 | 步数 | 热态总耗时 | 稳态单步 / VAE | 峰值内存 | 相对原生 `mflux` 加速比 | PSNR / SSIM |
|---|---|---:|---:|---|---:|---:|---:|
| `Z-Image-Turbo` `512²` | **`mlx-het-turbo` Fast（`BF16+ANE`）** | 4/4 | **`6.21 s`** | **`1.42 s/步`** / `0.19 s` | `13.71 GB` | **`3.30×`**（原版 `20.46 s`） | `33.17 dB` / **`0.9758`** |
| `Z-Image-Turbo` `768²` | **`mlx-het-turbo` Fast（`BF16+ANE`）** | 4/4 | **`11.90 s`** | **`2.71 s/步`** / `0.79 s` | `14.86 GB` | **`3.66×`**（原版 `43.63 s`） | `32.44 dB` / **`0.9771`** |
| `Z-Image-Turbo` `1024²` | **`mlx-het-turbo` Fast（`BF16+ANE`）** | 4/4 | **`22.52 s`** | **`5.15 s/步`** / `1.54 s` | `16.77 GB` | **`3.36×`**（原版 `75.57 s`） | `31.92 dB` / **`0.9753`** |
| `Qwen-Image-2.1` `512²` | **`mlx-het-turbo` Fast / Exact** | 4/8 · 8/8 | **`7.19 s`** / **`13.83 s`** | **`1.67 s/步`** / `0.44 s` | `15.94 GB` | **`9.97×`** / **`5.18×`**（原版 `71.70 s`） | `39.65 dB` / **`0.9950`** |
| `Qwen-Image-2.1` `768²` | **`mlx-het-turbo` Fast / Exact** | 4/8 · 8/8 | **`14.29 s`** / **`24.37 s`** | **`2.74 s/步`** / `1.33 s` | `17.41 GB` | **`7.69×`** / **`4.51×`**（原版 `109.88 s`） | `41.75 dB` / **`0.9968`** |
| `Qwen-Image-2.1` `1024²` | **`mlx-het-turbo` Fast / Exact** | 4/8 · 8/8 | **`36.08 s`** / **`50.88 s`** | **`5.77 s/步`** / `2.38 s` | `19.47 GB` | **`3.43×`** / **`2.43×`**（原版 `123.73 s`） | `37.79 dB` / **`0.9936`** |

*\*注：`mlx-het-turbo` 的 10 位尾数 `FP16` VAE 对标全精度 `FP32` 达 **`52.31–61.3 dB PSNR / 0.9989–0.9998 SSIM`**，M3 Max 全分辨率推理 `0` Swap 换出。*

---

## 全系 Apple Silicon 自适应硬件扩展

引擎在启动时自动探测统一内存容量与芯片资源，从紧凑型桌面主机到旗舰双 Die 工作站动态切换最优调度图：

| 统一内存规格 | 代表设备（`M1 – M6+`） | 自动调度的计算策略 | 芯片扩展特性 |
|---|---|---|---|
| **16 GB – 24 GB** | **Mac mini（`M1–M4`）**、**MacBook Air（`M1–M5`）** | 4 层滑动窗口 NVMe 文本流 + `Packed Q8` DiT（`24 GB M5+` 自动解锁 NAX `Dense BF16`）+ 紧凑 `win=2..3` IOSurface ANE + 纯 NHWC FP16 VAE | 将峰值内存从 `21–28 GB` 压至 **`8.5–12.8 GB`** 消除换页停顿；**M4** 自动由 38 TOPS MIL ANE 承担 83–86% 计算，**M5** 自动在 8 核 GPU-NAX（`11.9 TF`）与 MIL ANE（`16.5 TF`）间动态均衡 |
| **32 GB – 48 GB** | MacBook Pro / Mac Studio（Pro / Max）、**M6（`32 GB`）** | 4 层滑动窗口 NVMe 文本流 + **全量 `Dense BF16` DiT** + 环形预取 IOSurface ANE（M6 自动激活双 16 核双流并发） | 释放闲置文本编码器 `4.3–8.8 GB` 内存空间，全速解锁 `simdgroup_matrix` / NAX BF16 吞吐与单/双集群 ANE 并发 |
| **64 GB – 512 GB** | **Mac Studio / Mac Pro（`M1–M6 Ultra`，64 GB+ Max）** | **文本编码器全常驻（`< 0.1s` 冷响应）** + **全量 `Dense BF16` DiT** + **30/32 层全常驻 ANE 池（`win=30/32`）** + 10 GB Metal 缓冲池 | `Dense BF16` / NAX 线性扩展至 40–80+ GPU 核心，全常驻 ANE 池零轮换调度多集群 ANE |

完整的异构算力模型、纳什均衡切分与形式化证明详见英文技术报告 **[Technical Report (PDF)](paper/mlx_het_turbo_arxiv.pdf)**；研发过程中定量证伪的 13 项实验记录（含三路 `GPU + ANE + CPU AMX` SoC 功耗墙实测、`aned` IPC 锁分析与单层热缓存微基准偏差剖析），详见 **[docs/OPTIMIZATION_METHODOLOGY.zh-CN.md](docs/OPTIMIZATION_METHODOLOGY.zh-CN.md)**。

---

## Mac 生态工具集（`v0.4.0`）

- **Auto-Nash 4 秒本机标定与体检**：`mlx-het-turbo calibrate` 实测当前 Mac 的 GPU（`BF16`/NAX 与 `Q8`）、ANE（`MIL` / `NNv7`）及双流并发加速比，自动写入 `~/.cache/mlx-het-turbo/chip_profile.json`；`mlx-het-turbo doctor` 一键输出芯片微架构、桥接库、算子缓存与标定体检报告。
- **可复用核心 SDK（`mlx_het_turbo.core`）**：提供 `detect_chip_profile()`（`M1–M6+`）、`HetANEPool`（单流与 M6 双流零拷贝 IOSurface + DLPack）、`HetLoRAOverlay`（零重编译 GPU 残差 LoRA 叠加）与 `HetLLMPrefillBlock`（即插即用长上下文 LLM SwiGLU Prefill 加速器）。
- **原生桌面级 SwiftUI macOS 客户端**：`make app` 编译启动 `macos/MLXHetTurboApp/`（`MLX Het Turbo.app`），零第三方依赖，浅/深双主题，直调 Darwin Mach `host_statistics64` 实时读取内存与 GPU/ANE 纳什配比，含 Studio、Gallery、Silicon 与 Runtime 四个面板（同时保留 `make menubar` 菜单栏版本）。
- **ComfyUI 自定义节点**：将 `integrations/comfyui_mlx_het_turbo` 软链接或复制到 `ComfyUI/custom_nodes/` 即可在工作流中使用 `MLXHetTurboGenerate` 与 `MLXHetTurboStatus`。
- **Homebrew Formula 与一键安装脚本**：提供 `packaging/homebrew/mlx-het-turbo.rb` 与 `bash scripts/install.sh`（自动安装 Python 3.13、编译 Swift 桥接库并执行 `doctor`）。
- **6 工具原生 MCP Server 与 OpenAI 接口**：内置 `list_image_models`、`generate_local_image`、`get_hardware_telemetry`、`calibrate_apple_silicon`、`unload_model`、`list_recent_images`，以及 `/v1/models`、`/v1/images/generations`、`/api/hardware`、`/api/calibrate`。

## 快速上手

```bash
# 1. 一键安装（自动配置 Python 3.13、MLX、CoreMLTools 9、Swift ANE 桥接库并体检）
make install

# 2. 运行 4 秒本机 Auto-Nash 标定与环境体检
make calibrate
make doctor

# 3. 下载模型权重（Z-Image-Turbo / Qwen-Image-2.1-Turbo / FLUX.1-schnell-8bit）
source .venv/bin/activate
HF_HUB_DISABLE_XET=1 huggingface-cli download mflux-community/z-image-turbo-mflux-q8 \
  --local-dir models/z-image-turbo-mflux-q8
HF_HUB_DISABLE_XET=1 huggingface-cli download OsaurusAI/Qwen-Image-2.1-Turbo-mflux-8bit \
  --local-dir models/Qwen-Image-2.1-Turbo-mflux-8bit

# 4. 编译本地 INT8 CoreML ANE 缓存（M4+ 自动 MIL / M1–M3 自动 NNv7，免安装 Xcode！）
make export-ane

# 5. 启动原生 macOS 桌面应用、Web 工作台或性能基准
make app            # 编译并启动完整桌面级原生 SwiftUI macOS 应用（MLX Het Turbo.app）
make serve-zimage   # 常驻 Web 工作台 + OpenAI API（http://127.0.0.1:8088）
make bench          # 运行实机 COLD/WARM 基准与零 Swap 审计（支持 --submit-json）
make bench-prefill  # 运行 GPU + ANE 长上下文 LLM SwiGLU Prefill 基准
make test           # 运行完整 33 项单元、SDK、API、MCP 与 CLI 测试套件
```

### OpenAI 兼容 API 与原生 MCP Server

- **OpenAI 兼容接口**（无缝对接 Open WebUI、Cherry Studio、LobeChat、`openai` SDK）：
  - Base URL：`http://127.0.0.1:8088/v1`（`GET /v1/models` · `POST /v1/images/generations`）
  - API Key：`local-no-key-needed`
- **原生 stdio MCP Server**（支持 Claude Code、Cursor、Codex、Antigravity）：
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

## 论文引用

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

## 开源协议

源码采用 **Apache-2.0** 协议发布（[LICENSE](LICENSE)）；模型权重遵循各自上游模型许可证。

作者：Tao Liu (<liu28719976@gmail.com>) · Hugging Face：[@Nickname4th](https://huggingface.co/Nickname4th)

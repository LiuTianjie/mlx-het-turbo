<div align="center">

# mlx-het-turbo

**Apple Silicon 异构扩散推理引擎 · Metal GPU + Apple Neural Engine + NVMe 协同调度**

[English](README.md) · [简体中文](README.zh-CN.md) · [Technical Report (PDF)](paper/mlx_het_turbo_arxiv.pdf) · [Hugging Face Blog](https://huggingface.co/blog/Nickname4th/mlx-het-turbo-m3-max) · [架构方法论与实验录](docs/OPTIMIZATION_METHODOLOGY.zh-CN.md)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24894431.svg)](https://doi.org/10.5281/zenodo.24894431)
[![Platform](https://img.shields.io/badge/Apple%20Silicon-M1%20%7C%20M2%20%7C%20M3%20%7C%20M4-141413?style=flat-square)](https://github.com/ml-explore/mlx)
[![Backend](https://img.shields.io/badge/Compute-Metal%20BF16%20%2B%20CoreML%20ANE%20IOSurface-2E5B32?style=flat-square)](#核心架构设计)
[![Report](https://img.shields.io/badge/Paper-Technical%20Report%20(PDF)-1E40AF?style=flat-square)](paper/mlx_het_turbo_arxiv.pdf)
[![License](https://img.shields.io/badge/License-Apache--2.0-5C5B57?style=flat-square)](LICENSE)

</div>

---

`mlx-het-turbo` 是专为 Apple Silicon 统一内存架构（UMA）打造的本地扩散变换器（DiT）推理引擎与常驻生成工作台。引擎通过 **Metal `simdgroup_matrix` GPU**、**零拷贝 `IOSurface` 16/32 核 ANE** 与 **NVMe 滑动窗口顺序流** 三级硬件协同，将 6B–7B 参数扩散模型在单台 Mac 上的端到端推理推至硅片算力极限：

- **`Z-Image-Turbo`（6.0B DiT）**：`512×512` **`6.21 s`**（Fast）/ **`13.72 s`**（9 步满血，`0.9820 SSIM`）· `768×768` **`12.12 s`**（Fast，`0.9771 SSIM`）/ **`17.93 s`**（Balanced）/ **`27.23 s`**（9 步满血）· `1024×1024` **`23.08 s`**（Fast）/ **`52.19 s`**（9 步满血，较原生管线最高提速 **`3.60×`**，全程 `0` Swap 换出）
- **`Qwen-Image-2.1-Turbo`（7.0B DiT）**：`512×512` **`7.19 s`**（Fast）/ **`13.83 s`**（8 步满血，`0.9950 SSIM`）· `768×768` **`14.29 s`**（Fast）/ **`20.89 s`**（Balanced）/ **`29.83 s`**（8 步满血，`0.9968 SSIM`）· `1024×1024` **`36.08 s`**（Fast）/ **`55.37 s`**（8 步满血，较原生管线最高提速 **`9.97×`**）
- **单层综合异构吞吐达 `12.39 TFLOPS`**（M3 Max 30 核 GPU + 16 核 ANE 同帧并发，突破单一 GPU `9.45 TFLOPS` 物理算力上限 **`1.30×`**）
- **全系 Apple Silicon 自动扩展**：一套代码自适应覆盖 `16–24 GB Mac mini`、`32–48 GB MacBook Pro / Studio` 至 `64–512 GB M2 / M3 Ultra` 工作站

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

## 性能基准（Apple M3 Max · 30 核 GPU · 16 核 ANE · 36 GB UMA）

### 1. 硅片算力标定（Roofline Micro-Benchmarks）

| 计算路径 / 算子 | 负载规模 | 实测延迟 | 有效算力 | 说明 |
|---|---|---:|---:|---|
| MLX `float16 / bfloat16` GEMM | `4096 × 4096 × 4096` | `14.58 ms` | **`9.42 TFLOPS`** | 30 核 GPU 硬件矩阵上限（MPSGraph 对标 `9.45 TF`） |
| MLX `Dense BF16` 32 层流式扫描 | `QKV + FFN (S = 4096)` | `183.82 ms/层` | **`8.95 TFLOPS`** | 跨层冷缓存 DRAM 流式读取实测吞吐 |
| MLX `Packed Q8` 32 层流式扫描 | `QKV + FFN (S = 4096)` | `325.22 ms/层` | `5.06 TFLOPS` | `Dense BF16` 在高分辨率下较 `Q8` 快 **`1.77×`** |
| CoreML ANE `IOSurface` 零拷贝 | `Conv1x1 QKV (S = 896)` | `12.29 ms/层` | **`7.32 TFLOPS`** | 较常规 XPC `MLMultiArray`（`17.87 ms`）快 **`1.45×`** |
| **Metal GPU + CoreML ANE 并发** | **Qwen-2.1 FFN (`S = 4096`)** | **`99.80 ms/层`** | **`12.39 TFLOPS`** | **较纯 GPU 极限（`129.99 ms`）实现 `1.30×` 硬件加速** |

### 2. Z-Image-Turbo（`6.0B DiT + Qwen3-4B`）端到端实测

| 分辨率 | 方案 | 步数 | 热态总耗时（冷提示词） | DiT 总计 / 稳态单步 / VAE | 峰值内存 | 加速比 | PSNR (dB) | SSIM |
|---|---|---:|---:|---|---:|---:|---:|---:|
| `512×512` | 原生 `mflux`（4 步 / 9 步） | 4 / 9 | `8.34 s` / `20.46 s` | — | `11.75 GB` | `1.00×` | `ref` | `1.0000` |
| `512×512` | **`mlx-het-turbo` Fast (`BF16`)** | 4/4 | **`6.21 s`** (`7.63 s`) | `5.95s` / **`1.48 s/步`** / `0.26s` | `13.98 GB` | **`3.30×`** (较4步 `1.34×`) | `33.17`* | **`0.9758`** |
| `512×512` | **`mlx-het-turbo` Exact (`BF16`)** | 9/9 | **`13.72 s`** (`14.21 s`) | `13.45s` / **`1.48 s/步`** / `0.26s` | `13.98 GB` | **`1.49×`** | **`33.88`**\* | **`0.9820`** |
| `768×768` | 原生 `mflux`（4 / 6 / 9 步） | 4 / 6 / 9 | `20.33 s` / `30.13 s` / `43.63 s` | — | `11.78 GB` | `1.00×` | `ref` | `1.0000` |
| `768×768` | **`mlx-het-turbo` Fast (`BF16+ANE`)** | 4/4 | **`12.12 s`** (`12.52 s`) | `11.37s` / **`2.80 s/步`** / `0.75s` | `15.89 GB` | **`3.60×`** (较4步 **`1.68×`**) | **`32.44`** | **`0.9771`** |
| `768×768` | **`mlx-het-turbo` Balanced (`BF16+ANE`)** | 6/6 | **`17.93 s`** (`21.65 s`) | `17.15s` / **`2.84 s/步`** / `0.78s` | `15.89 GB` | **`2.43×`** (较6步 **`1.68×`**) | **`31.55`** | **`0.9679`** |
| `768×768` | **`mlx-het-turbo` Exact (`BF16+ANE`)** | 9/9 | **`27.23 s`** (`28.35 s`) | `26.49s` / **`2.84 s/步`** / `0.74s` | `15.89 GB` | **`1.60×`** | **`30.51`** | **`0.9590`** |
| `1024×1024` | 原生 `mflux`（4 步 / 9 步） | 4 / 9 | `34.57 s` / `75.57 s` | `31.8s` / `8.05 s/步` / `2.38s` | `18.90 GB` | `1.00×` | `ref` | `1.0000` |
| `1024×1024` | **`mlx-het-turbo` Fast (`BF16+ANE`)** | 4/4 | **`23.08 s`** (`25.25 s`) | `21.57s` / **`5.32 s/步`** / `1.41s` | `18.51 GB` | **`1.50×`** (较9步 **`3.27×`**) | **`31.92`** | **`0.9753`** |
| `1024×1024` | **`mlx-het-turbo` Exact (`BF16+ANE`)** | 9/9 | **`52.19 s`** (`53.79 s`) | `50.46s` / **`5.46 s/步`** / `1.73s` | `18.60 GB` | **`1.45×`** | **`30.78`** | **`0.9665`** |

*\*注：`mlx-het-turbo` 的 10 位尾数 `FP16` VAE 对标全精度 `FP32` VAE 达 **`52.31 dB PSNR / 0.9989 SSIM`**（原生默认 `LOW_MEMORY` 采用 7 位尾数 `bfloat16`）。*

### 3. Qwen-Image-2.1-Turbo（`7.0B DiT + Qwen3-VL`）端到端实测

| 分辨率 | 方案 | 步数 | 热态总耗时（冷提示词） | DiT 总计 / 稳态单步 / VAE | 峰值内存 | 相对常驻原版加速比 | PSNR (dB) | SSIM |
|---|---|---:|---:|---|---:|---:|---:|---:|
| `512×512` | 原生 `mflux`（常驻 / 单次） | 8/8 | `71.70 s` (`33.78 s`) | — | `21.63 GB` | `1.00×` | `ref` | `1.0000` |
| `512×512` | **`mlx-het-turbo` Fast (`(0,2,5,7)`)** | 4/8 | **`7.19 s`** (`12.05 s`) | `6.72s` / **`1.67 s/步`** / `0.45s` | `16.17 GB` | **`9.97×`** (较单次 **`4.70×`**) | `24.27` | **`0.9110`** |
| `512×512` | **`mlx-het-turbo` Exact (`BF16`)** | 8/8 | **`13.83 s`** (`18.50 s`) | `13.40s` / **`1.67 s/步`** / `0.44s` | `16.12 GB` | **`5.18×`** (较单次 **`2.44×`**) | **`39.65`** | **`0.9950`** |
| `768×768` | 原生 `mflux`（常驻 / 单次） | 8/8 | `109.88 s` (`39.81 s`) | — | `26.50 GB` | `1.00×` | `ref` | `1.0000` |
| `768×768` | **`mlx-het-turbo` Fast (`BF16+ANE`)** | 4/8 | **`14.29 s`** (`20.82 s`) | `13.36s` / **`3.32 s/步`** / `0.91s` | `17.83 GB` | **`7.69×`** (较单次 **`2.79×`**) | `16.52` | `0.7364` |
| `768×768` | **`mlx-het-turbo` Balanced (`BF16+ANE`)** | 6/8 | **`20.89 s`** (`28.35 s`) | `19.96s` / **`3.32 s/步`** / `0.91s` | `17.83 GB` | **`5.26×`** (较单次 **`1.91×`**) | `22.58` | **`0.9468`** |
| `768×768` | **`mlx-het-turbo` Exact (`BF16+ANE`)** | 8/8 | **`29.83 s`** (`34.28 s`) | `27.86s` / **`3.36 s/步`** / `1.97s` | `17.78 GB` | **`3.68×`** (较单次 **`1.33×`**) | **`41.75`** | **`0.9968`** |
| `1024×1024` | 原生 `mflux`（8 步） | 8/8 | `123.73 s` | `109.4s` / `13.68 s/步` / `14.3s` | `28.40 GB` | `1.00×` | `ref` | `1.0000` |
| `1024×1024` | **`mlx-het-turbo` Fast (`BF16+ANE`)** | 4/8 | **`36.08 s`** (`36.59 s`) | `33.63s` / **`8.20 s/步`** / `2.43s` | `20.04 GB` | **`3.43×`** | `21.33` | **`0.9087`** |
| `1024×1024` | **`mlx-het-turbo` Exact (`BF16+ANE`)** | 8/8 | **`55.37 s`** (`57.44 s`) | `53.36s` / **`6.23 s/步`** / `1.99s` | `20.04 GB` | **`2.23×`** | **`37.79`** | **`0.9936`** |

---

## 全系 Apple Silicon 自适应硬件扩展

引擎在启动时自动探测统一内存容量与芯片资源，从紧凑型桌面主机到旗舰双 Die 工作站动态切换最优调度图：

| 统一内存规格 | 代表设备（M1 / M2 / M3 / M4） | 自动调度的计算策略 | 芯片扩展特性 |
|---|---|---|---|
| **16 GB – 24 GB** | **Mac mini（M1 / M2 / M4）**、MacBook Air | 4 层滑动窗口 NVMe 文本流 + `Packed Q8` DiT + 紧凑 `win=2..3` IOSurface ANE + 纯 NHWC FP16 VAE | 将峰值内存从 `21–28 GB` 压至 **`7.0–9.6 GB`** 消除换页停顿；在 **M4 Mac mini**（10 核 GPU + **38 TOPS** 16 核 ANE）上，ANE 算力占比更高，异构并行红利更为显著 |
| **32 GB – 48 GB** | MacBook Pro / Mac Studio（Pro / Max）、Mac mini（M4 Pro） | 4 层滑动窗口 NVMe 文本流 + **全量 `Dense BF16` DiT** + 环形预取 IOSurface ANE | 释放闲置文本编码器 `4.3–8.8 GB` 内存空间，全速解锁 `simdgroup_matrix` BF16 矩阵吞吐与 16 核 ANE 并发 |
| **64 GB – 512 GB** | **Mac Studio / Mac Pro（M1 / M2 / M3 Ultra，64 GB+ Max）** | **文本编码器全常驻（`< 0.1s` 冷响应）** + **全量 `Dense BF16` DiT** + **30/32 层全常驻 ANE 池（`win=30/32`）** + 10 GB Metal 缓冲池 | `Dense BF16` 线性扩展至 Ultra 芯片 60–80 核 GPU（`20–28 TFLOPS`、`800 GB/s`），全常驻 ANE 池零轮换调度 32 核双 Die ANE |

完整的异构算力模型、纳什均衡切分与形式化证明详见英文技术报告 **[Technical Report (PDF)](paper/mlx_het_turbo_arxiv.pdf)**；研发过程中定量证伪的 13 项实验记录（含三路 `GPU + ANE + CPU AMX` SoC 功耗墙实测、`aned` IPC 锁分析与单层热缓存微基准偏差剖析），详见 **[docs/OPTIMIZATION_METHODOLOGY.zh-CN.md](docs/OPTIMIZATION_METHODOLOGY.zh-CN.md)**。

---

## 快速上手

```bash
# 1. 安装环境
make install

# 2. 下载模型权重
source .venv/bin/activate
HF_HUB_DISABLE_XET=1 huggingface-cli download OsaurusAI/Qwen-Image-2.1-Turbo-mflux-8bit \
  --local-dir models/Qwen-Image-2.1-Turbo-mflux-8bit
HF_HUB_DISABLE_XET=1 huggingface-cli download mflux-community/z-image-turbo-mflux-q8 \
  --local-dir models/z-image-turbo-mflux-q8

# 3. 编译本地 INT8 CoreML ANE 算子缓存（一次性构建）
make export-ane

# 4. 启动与优雅退出常驻服务（http://127.0.0.1:8088）
./start.command     # macOS 一键启动并打开浏览器
./stop.command      # 一键优雅退出并释放全部 GPU / ANE / 系统页缓存
# 或终端运行：
make serve          # 默认加载 Qwen-Image-2.1-Turbo
make serve-zimage   # 默认加载 Z-Image-Turbo
make stop           # 优雅停止后台常驻服务（等价于 mlx-het-turbo stop）

# 5. 一键复现性能基准、零 Swap 内存探针与单元测试
make bench-summary  # 秒级输出当前芯片分档策略与隔离实测基准（等价于 mlx-het-turbo bench --summary-only）
make bench          # 运行实机 COLD/WARM 基准与 vm_stat 换页审计（mlx-het-turbo bench --model z-image-turbo --sizes 512,768,1024 --preset fast）
make bench-ane      # 运行独立零拷贝 Swift IOSurface ANE 算子微基准
make test           # 运行单元、API、MCP 与基准 CLI 测试套件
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
  author      = {Liu, Tianjie},
  institution = {mlx-het-turbo Open Source Project},
  year        = {2026},
  doi         = {10.5281/zenodo.24894431},
  url         = {https://doi.org/10.5281/zenodo.24894431}
}
```

## 开源协议

源码采用 **Apache-2.0** 协议发布（[LICENSE](LICENSE)）；模型权重遵循各自上游模型许可证。

作者：Tianjie Liu (<liu28719976@gmail.com>) · Hugging Face：[@Nickname4th](https://huggingface.co/Nickname4th)

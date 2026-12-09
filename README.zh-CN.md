<div align="center">

# mlx-het-turbo

**Apple Silicon（`M1–M6+`）GPU × 神经网络引擎（ANE）异构推理引擎 —— 驱动原生 macOS 视觉创作工作台 [Picavinci](https://liutianjie.github.io/mlx-het-turbo/)，加速本地文生图、局部精修、电影级音画视频（`MiniMax-H3 33.1B`）与长上下文 LLM Prefill**

[官方网站 & Picavinci](https://liutianjie.github.io/mlx-het-turbo/) · [下载 `.dmg`（v0.6.0）](https://github.com/LiuTianjie/mlx-het-turbo/releases/latest) · [English](README.md) · [简体中文](README.zh-CN.md) · [实测数据](#实测数据与跨代基准) · [底层原理](#底层实现原理) · [论文 (PDF)](paper/mlx_het_turbo_arxiv.pdf) · [博客](https://huggingface.co/blog/Nickname4th/mlx-het-turbo-m3-max)

[![Website](https://img.shields.io/badge/Website-Picavinci%20%C3%97%20mlx--het--turbo-0B0D11?style=flat-square)](https://liutianjie.github.io/mlx-het-turbo/)
[![Release](https://img.shields.io/github/v/release/LiuTianjie/mlx-het-turbo?label=Picavinci&color=1F232A&style=flat-square)](https://github.com/LiuTianjie/mlx-het-turbo/releases/latest)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24894431.svg)](https://doi.org/10.5281/zenodo.24894431)
[![Platform](https://img.shields.io/badge/Apple%20Silicon-M1%20%7C%20M2%20%7C%20M3%20%7C%20M4%20%7C%20M5%20%7C%20M6-141413?style=flat-square)](https://github.com/ml-explore/mlx)
[![Backend](https://img.shields.io/badge/Compute-Metal%20GPU%20%2B%20CoreML%20ANE-2E5B32?style=flat-square)](#底层实现原理)
[![License](https://img.shields.io/badge/License-Apache--2.0-5C5B57?style=flat-square)](LICENSE)

</div>

---

目前 macOS 上主流的 MLX / `mflux` 与本地视频工具只调用 GPU：芯片里的 16–64 核神经网络引擎（ANE）全程闲置；而在 16–36 GB 机器上，4–32B 文本编码器和 6B–33B 扩散主干同时驻留内存会直接触发海量 SSD Swap，速度大幅下滑。

`mlx-het-turbo` 通过统一内存零拷贝，把每一层重计算拆给 **Metal GPU 和 CoreML ANE 同帧并发**；超大规模文本编码器（最高至 `Qwen3-VL-32B`）从 NVMe SSD 按需流式读取（零磁盘写入），跑完即释放；同时内置闭式 Auto-Nash 硬件自适应规划器，从 **`M1–M4` 自动扩展到 `M5 / M5 Ultra / M6 / M6 Ultra`**（GPU-NAX BF16、双 ANE 双流并发、全层常驻与纯 GPU-NAX 旁路），并解决了高分辨率 FP16 VAE 溢出问题。

基于这套底层异构引擎，我们打造了开源项目的旗舰桌面端产物 —— **[Picavinci](https://liutianjie.github.io/mlx-het-turbo/)**（`Picavinci.app`）：纯原生 Swift 6 编写的 macOS 本地图像与有声视频创作工作台，开箱即用、支持一键配置环境与自动更新。同时本仓库提供 Web 工作台、OpenAI 图像/视频兼容接口、8 工具 MCP Server、ComfyUI 节点与可复用 Python SDK（`mlx_het_turbo.core`）。

---

## Picavinci —— 基于 `mlx-het-turbo` 打造的原生 macOS 创作工作台

> **一套底层异构引擎，零云端算力费，将每颗 Apple Silicon 的 GPU 与 ANE 性能压榨到极致。**
> 立即下载已通过 Apple 公证的 **[Picavinci `.dmg`](https://github.com/LiuTianjie/mlx-het-turbo/releases/latest)**，或访问 **[项目官方网站](https://liutianjie.github.io/mlx-het-turbo/)** 了解产品特性与核心算法。

<p align="center">
  <img src="docs/assets/picavinci_studio_dark.png" alt="Picavinci — 基于 mlx-het-turbo 打造的原生 macOS 本地图像与视频创作工作台" width="100%"/>
</p>

<table>
  <tr>
    <td width="50%" align="center">
      <img src="docs/assets/picavinci_cinema_dark.png" alt="Picavinci 音画影院 MiniMax-H3 33.1B" width="100%"/>
      <br/><sub><b>音画影院（MiniMax-H3 33.1B）</b> · 24fps 电影画面 + 32 kHz 立体声直出与实时声波播控</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/assets/picavinci_retouch_dark.png" alt="Picavinci 局部精修 Qwen-Image-2.1" width="100%"/>
      <br/><sub><b>局部精修（Qwen-Image-2.1）</b> · 画笔/框选羽化遮罩、亮度直方图与 1:1 框外零漂移重绘</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="docs/assets/picavinci_silicon_dark.png" alt="Picavinci Apple Silicon 实时算力与 GPU x ANE 平衡监控" width="100%"/>
      <br/><sub><b>实时芯片算力仪表盘</b> · 60 秒 Darwin Mach 内存曲线与 GPU × ANE Auto-Nash 平衡</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/assets/picavinci_engine_dark.png" alt="Picavinci 本地模型画廊与 OpenAI / MCP 运行时" width="100%"/>
      <br/><sub><b>本地模型画廊与引擎运行时</b> · 一键加载/卸载权重、OpenAI <code>/v1</code> 接口与 8 工具 MCP</sub>
    </td>
  </tr>
</table>

<details>
<summary>展开查看浅色阳极氧化冷银模式与瀑布流图库</summary>
<br/>
<table>
  <tr>
    <td width="50%" align="center">
      <img src="docs/assets/picavinci_studio_light.png" alt="Picavinci 浅色工作台" width="100%"/>
      <br/><sub><b>浅色冷银工作台</b> · 极简悬浮提示词胶囊与纯净无边界画布</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/assets/picavinci_gallery_light.png" alt="Picavinci 瀑布流图库" width="100%"/>
      <br/><sub><b>自适应瀑布流图库</b> · 生成时间/耗时角标、密度无级调节与 120Hz 丝滑放大</sub>
    </td>
  </tr>
</table>
</details>

### 核心实测速览

以下均为同机真机实测，生图严格对标原版 `mflux`，LLM Prefill 对标同机纯 GPU MLX，MiniMax-H3 33.1B 对标同机未优化 36L VAE 基线：

| 测试机型与场景 | 基线 | `mlx-het-turbo` | 关键结果 |
|---|---:|---:|---|
| **M5 MacBook Air（`16 GB`，无风扇）** · Z-Image `768²` | `30.15 s` | **`10.22 s`**（`2.95×`） | 比 36 GB 30 核 M3 Max（`11.90 s`）快 14% |
| **M4 Mac mini（`16 GB`）** · Z-Image `768²` | `~58.4 s`（`124 万` 次 Swap） | **`16.66 s`**（`3.47×`） | **`0` Swap**，峰值内存 `10.27 GB` |
| **M3 Max（`36 GB`）** · Qwen-Image-2.1 `512²` | `71.70 s` | **`7.19 s`** Fast / **`13.83 s`** Exact | **`9.97×`** / **`5.18×`**（Exact `0.995` SSIM） |
| **M3 Max（`36 GB`）** · **MiniMax-H3 `33.1B`** `960×544`（`3.0s` 24fps + `32 kHz` 立体声） | `14m 20s`（`859.7 s`，`65.7 万` 次 Swap） | **`~5m 53s`** Fast（4 步 v1.3）/ **`10m 44s`** Exact（8 步 v1.2） | **`2.44×`** / **`1.34×`**，100% Full Attention，`Sol-H3-VAE` 仅 `21.8 s`（`3.9×`） |
| **M4 Mac mini（`16 GB`）** · LLM Prefill（`L=2048`） | `132.77 ms` | **`33.10 ms`**（`4.01×`） | `14.60 TFLOPS`，`cos = 0.999984` |
| **M5 MacBook Air（`16 GB`）** · LLM Prefill（`L=2048`） | `49.45 ms` | **`26.80 ms`**（`1.84×`） | `18.03 TFLOPS`（峰值 `19.03 TF`），`cos = 0.999986` |

---

## 核心结论

1. **基础款芯片上，把 ANE 用起来的收益最大。**
   M4 Mac mini 的 16 核 ANE（`15.60 TFLOPS`）在大矩阵 FFN 上的实测算力是 10 核 GPU（`3.67 TFLOPS`）的 4 倍以上。把 token 拆给 GPU + ANE 并行后，长上下文 LLM Prefill 提速 `4.01×`，文生图提速 `2.89×–3.47×`。
2. **16 GB Mac 零 Swap 稳跑 `1024×1024`。**
   文本编码器按 4 层滑动窗口从原 `.safetensors` 文件只读流式执行（`MADV_SEQUENTIAL`，零磁盘写入），编码完立刻释放，峰值内存从 `21–28 GB` 压到 `8.5–12.8 GB`。16 GB M4 Mac mini 跑 `768²` 的 Swap 换出从 `124 万` 次降到 `0`。
3. **无风扇 16 GB M5 MacBook Air 实测快过 36 GB 30 核 M3 Max。**
   M5 的 Metal 4 GPU-NAX（`11.93 TFLOPS` BF16）加上 CoreML 9 MIL ANE（`16.53 TFLOPS`），让无风扇 Air 在 Z-Image `768²`（`10.22 s`）和 `1024²`（`21.80 s`）上都超过 30 核 M3 Max（`11.90 s` / `22.52 s`）。
4. **高加速比下依然保持高画质。**
   满步数 `Exact` 模式相对原版 `mflux` 仍有 `2.43×–5.18×` 提速（Qwen-Image-2.1 达 `0.994–0.997 SSIM`）；经过指数平移的纯 `FP16` VAE 对标全精度 `FP32` 达 `61.3 dB PSNR / 0.9998 SSIM`。
5. **不同代芯片适用不同 ANE 算子格式，4 秒自动标定。**
   M4/M5 上 CoreML 9 `MIL` 比老版 `NNv7` 快 `1.75×`（`16.53` vs `9.42 TFLOPS`），而 M1–M3 上 SRAM 分块 `NNv7` 更快。运行一次 `mlx-het-turbo calibrate`（约 4 秒）就会在本机测出最合适的格式、精度与 GPU/ANE 切分比例。

---

## 包含内容

### 使用方式

| 入口 | 适用场景 | 启动方式 |
|---|---|---|
| **Picavinci（`Picavinci.app`）** | 基于 `mlx-het-turbo` 打造的旗舰原生 Swift 6 macOS 创作工作台 —— 集文生图、局部精修、音画影院（`AVKit`）、瀑布流图库、实时 Darwin Mach 内存 + GPU/ANE Auto-Nash 监控与 Sparkle 2 自动更新于一体 | [下载 `.dmg`](https://github.com/LiuTianjie/mlx-het-turbo/releases/latest) 或 `make app` |
| **Web 工作台 & OpenAI 接口** | 浏览器访问（`http://127.0.0.1:8088`），支持 `/v1/images/generations` 与 `/v1/videos/generations`，对接 Open WebUI、Cherry Studio、LobeChat 与 `openai` SDK | `make serve-zimage` / `make serve-minimax` |
| **stdio MCP Server** | 供 Claude Code、Cursor、Codex、Antigravity 调用的 8 个本地工具（生图、改图、音画视频、硬件遥测、标定、模型管理） | `mlx-het-turbo mcp` |
| **ComfyUI 自定义节点** | 提供 `MLXHetTurboGenerate` 和 `MLXHetTurboStatus`，ComfyUI 环境无需安装额外依赖 | 软链接 `integrations/comfyui_mlx_het_turbo` |
| **Python SDK**（`mlx_het_turbo.core`） | 可复用的 `HetANEPool`、`select_video_het_policy`、`ChannelShardedVideoFFN`、`HetLLMPrefillBlock`、零重编译 `HetLoRAOverlay` 与 Auto-Nash 标定器 | `import mlx_het_turbo.core` |

*轻量级菜单栏版本也可通过 `make menubar` 启动。*

### 支持的模型与任务

| 模型 / 任务 | 模态与参数量 | 说明 |
|---|---|---|
| **Z-Image-Turbo** | 图像 · 6.0B DiT + Qwen3-4B | 中英双语快速出图（`512²–1024²`），全链路 GPU + ANE 并发 |
| **Qwen-Image-2.1-Turbo** | 生图 / 标注编辑 · 7.0B DiT + Qwen3-VL | 写实质感、中英文排版与遮罩局部编辑，GPU + ANE + `α = 2⁻⁵` FP16 VAE |
| **FLUX.1-schnell-Turbo** | 图像 · 12.0B MMDiT + T5-XXL + CLIP-L | 2 步 Turbo 与 4 步 Fast Rectified-Flow 生成 |
| **MiniMax-H3 (海螺 3.0) Turbo** | **电影音画视频** · 33.1B DiT（`50L`）+ Qwen3-VL-32B + `Sol-H3-VAE` + `BigVGAN` `32 kHz` | 24 fps 画面 + 同步 `32 kHz` 立体声直出（`Fast 4 步 v1.3` / `Exact 8 步 v1.2`），100% Full Attention，通道切分 GPU + ANE 并发，零 Swap 32B 流式文本编码 |
| **LLM SwiGLU Prefill（SDK）** | 任意 MLX SwiGLU 层 | 即插即用 `HetLLMPrefillBlock`（提速 `1.77×–4.01×`，`cos > 0.99996`） |

本地 Hugging Face Hub 缓存或自定义模型目录中的已有权重会自动识别，无需重复下载。

---

## 快速上手

环境要求：**Apple Silicon Mac（`M1–M6+`）**、**16 GB 及以上统一内存**，无需安装 Xcode。

### 方式一：直接下载 Picavinci 桌面端（零命令行开箱即用）

1. 前往 [GitHub Releases](https://github.com/LiuTianjie/mlx-het-turbo/releases/latest) 下载通过 Apple 公证的 **`Picavinci-v0.6.0-macOS-arm64.dmg`**。
2. 将 **`Picavinci.app`** 拖入「应用程序」并打开。
3. 首次打开点击 **「一键配置环境」**，自动初始化 `mlx-het-turbo` 运行时、执行 4 秒本机 Auto-Nash 芯片标定，并在首次加载模型时自动编译适配当前芯片的 CoreML ANE 缓存。

### 方式二：命令行 / Web API / Python SDK 开发者部署

```bash
# 1. 安装（配置 Python 3.13、MLX、CoreMLTools 9、编译 Swift ANE 桥接库并体检）
make install

# 2. 运行 4 秒本机 Auto-Nash 标定与环境检查
make calibrate
make doctor

# 3. 下载模型权重（生图模型或 MiniMax-H3 33.1B 电影音画视频模型）
source .venv/bin/activate
mlx-het-turbo download-model --model z-image-turbo
mlx-het-turbo download-model --model qwen-image-2.1-turbo
mlx-het-turbo download-model --model minimax-h3-turbo

# 4. 编译本地 INT8 CoreML ANE 缓存（M4+ 自动 MIL / M1–M3 自动 NNv7）
make export-ane

# 5. 启动 Picavinci 桌面应用、Web 工作台或运行基准测试
make app            # 编译并打开 Picavinci.app（文生图 + 局部精修 + 音画影院）
make serve-zimage   # 常驻生图 Web 工作台 + OpenAI API（http://127.0.0.1:8088）
make serve-minimax  # 常驻 MiniMax-H3 电影音画视频工作台 + /v1/videos/generations
make bench          # COLD/WARM 生图基准 + vm_stat 零 Swap 检查
make bench-prefill  # GPU + ANE 长上下文 LLM SwiGLU Prefill 基准
make test           # 单元、SDK、API、MCP 与 CLI 测试套件
```

另提供 Homebrew Formula（`packaging/homebrew/mlx-het-turbo.rb`）和独立安装脚本（`bash scripts/install.sh`）。

---

## 实测数据与跨代基准

> 所有端到端生图加速比均严格对标**同机未改动的原版 `mflux`**；LLM Prefill 对标**同机纯 GPU MLX**。原始 JSON 归档在 [benchmarks/results/](benchmarks/results/)。

<p align="center">
  <img src="docs/assets/three_gen_benchmark.png" alt="三代 Apple Silicon 真机异构性能矩阵：M3 Max · M4 Mac mini · 无风扇 M5 MacBook Air" width="100%"/>
</p>

### 1. 跨代硅片算力与长上下文 LLM Prefill（`M3 Max` · `M4` · `M5`）

| 真机型号（架构） | 自动标定耗时 | GPU BF16 / Q8 | ANE 算子格式与峰值 FFN | 自动求解 Nash 配比（QKV / FFN） | LLM Prefill（`L=2048` 纯 GPU → **GPU+ANE**） |
|---|---:|---:|---|---|---|
| **Apple M3 Max**（`applegpu_g15s`，30 核 GPU + 16 核 ANE，36 GB） | `2.28 s` | `8.91 / 7.09 TF` | `nnv7_sram_chunked`（`8.73 TF`） | `45.6% / 53.6%`（BF16） | `67.37 ms`（`9.18 TF`）→ **`38.00 ms`（`16.28 TF`，`1.77×`，`cos=0.999968`）** |
| **Apple M4 Mac mini**（`applegpu_g16g`，10 核 GPU + 38 TOPS ANE，16 GB） | `4.57 s` | `3.67 / 2.95 TF` | `mlprogram_sram_chunked`（**`15.60 TF`**） | `83.5% / 86.2%`（Q8） | `132.77 ms`（`3.64 TF`）→ **`33.10 ms`（`14.60 TF`，`4.01×`，`cos=0.999984`）** |
| **Apple M5 MacBook Air**（`applegpu_g17g`，8 核 Metal 4 NAX + 16 核 ANE，16 GB） | `4.09 s` | **`11.93`** / `7.08 TF` | `mlprogram_sram_chunked`（**`16.53 TF`**） | `57.6% / 62.5%`（BF16）· `69.3% / 73.4%`（Q8） | `49.45 ms`（`9.77 TF`）→ **`26.80 ms`（`18.03 TF`，`1.84×`，`cos=0.999986`）** |

*无风扇 8 核 M5 Air 补充：GPU-NAX BF16 实测 `11.93 TFLOPS`（比 30 核 M3 Max 高 `1.27×`），CoreML 9 `MIL`（`16.53 TF`）比 `NNv7`（`9.42 TF`）快 `1.75×`。同帧并发 SwiGLU（`3840→10240→3840`，`S=2560`）：BF16 纯 GPU `62.55 ms`（`9.66 TF`）→ GPU+ANE `37.44 ms`（`16.13 TF`，`1.67×`）；Q8 纯 GPU `92.79 ms`（`6.51 TF`）→ GPU+ANE `42.67 ms`（`14.15 TF`，`2.17×`）。*

### 2. 入门 16 GB 机型（`M5 MacBook Air` 与 `M4 Mac mini` · Z-Image-Turbo Fast `4/4`）

| 机型与分辨率 | 方案 | 热态总耗时 | 稳态单步 / VAE | 峰值内存 | 相对同机原版 `mflux` 加速比 | PSNR / SSIM | 说明 |
|---|---|---:|---|---:|---:|---:|---|
| **M5 Air** `512×512` | `mlx-het-turbo`（`Q8 + MIL ANE`） | **`6.49 s`** | `1.49 s/步` / `0.35 s` | `8.53 GB` | **`3.05×`**（原版 `19.80 s`） | `28.32 dB` / `0.9450` | 无风扇 8 核 NAX + 16 核 ANE |
| **M5 Air** `768×768` | `mlx-het-turbo`（`Q8 + MIL ANE`） | **`10.22 s`** | `2.31 s/步` / `0.90 s` | `10.27 GB` | **`2.95×`**（原版 `30.15 s`） | `29.60 dB` / `0.9526` | 比 36 GB 30 核 M3 Max 快 14% |
| **M5 Air** `1024×1024` | `mlx-het-turbo`（`Q8 + MIL ANE`） | **`21.80 s`** | `4.48 s/步` / `2.12 s` | `12.50 GB` | **`2.04×`**（原版 `44.37 s`） | `31.22 dB` / `0.9720` | 快于 36 GB 30 核 M3 Max |
| **M4 mini** `512×512` | `mlx-het-turbo`（`Q8 + MIL ANE`） | **`8.52 s`** | `1.90 s/步` / `0.52 s` | `8.53 GB` | **`2.89×`**（原版 `~24.9 s`） | `28.01 dB` / `0.9446` | `0` Swap 换出 |
| **M4 mini** `768×768` | `mlx-het-turbo`（`Q8 + MIL ANE`） | **`16.66 s`** | `3.86 s/步` / `1.10 s` | `10.27 GB` | **`3.47×`**（原版 `~58.4 s`） | `27.37 dB` / `0.9315` | `0` vs 原版 `124 万` 次 Swap |
| **M4 mini** `1024×1024` | `mlx-het-turbo`（`Q8 + MIL ANE`） | **`32.70 s`** | `6.92 s/步` / `2.10 s` | `12.75 GB` | — | — | 全程零 OOM |

### 3. 主力 36 GB 工作站（`M3 Max` · Z-Image-Turbo 与 Qwen-Image-2.1-Turbo）

| 模型与分辨率 | 方案 | 步数 | 热态总耗时 | 稳态单步 / VAE | 峰值内存 | 相对原版 `mflux` 加速比 | PSNR / SSIM |
|---|---|---:|---:|---|---:|---:|---:|
| `Z-Image-Turbo` `512²` | `mlx-het-turbo` Fast（`BF16+ANE`） | 4/4 | **`6.21 s`** | `1.42 s/步` / `0.19 s` | `13.71 GB` | **`3.30×`**（原版 `20.46 s`） | `33.17 dB` / `0.9758` |
| `Z-Image-Turbo` `768²` | `mlx-het-turbo` Fast（`BF16+ANE`） | 4/4 | **`11.90 s`** | `2.71 s/步` / `0.79 s` | `14.86 GB` | **`3.66×`**（原版 `43.63 s`） | `32.44 dB` / `0.9771` |
| `Z-Image-Turbo` `1024²` | `mlx-het-turbo` Fast（`BF16+ANE`） | 4/4 | **`22.52 s`** | `5.15 s/步` / `1.54 s` | `16.77 GB` | **`3.36×`**（原版 `75.57 s`） | `31.92 dB` / `0.9753` |
| `Qwen-Image-2.1` `512²` | `mlx-het-turbo` Fast / Exact | 4/8 · 8/8 | **`7.19 s`** / **`13.83 s`** | `1.67 s/步` / `0.44 s` | `15.94 GB` | **`9.97×`** / **`5.18×`**（原版 `71.70 s`） | `39.65 dB` / `0.9950` *（Exact）* |
| `Qwen-Image-2.1` `768²` | `mlx-het-turbo` Fast / Exact | 4/8 · 8/8 | **`14.29 s`** / **`24.37 s`** | `2.74 s/步` / `1.33 s` | `17.41 GB` | **`7.69×`** / **`4.51×`**（原版 `109.88 s`） | `41.75 dB` / `0.9968` *（Exact）* |
| `Qwen-Image-2.1` `1024²` | `mlx-het-turbo` Fast / Exact | 4/8 · 8/8 | **`36.08 s`** / **`50.88 s`** | `5.77 s/步` / `2.38 s` | `19.47 GB` | **`3.43×`** / **`2.43×`**（原版 `123.73 s`） | `37.79 dB` / `0.9936` *（Exact）* |

*注：10 位尾数 `FP16` VAE 对标全精度 `FP32` 达 `52.31–61.3 dB PSNR / 0.9989–0.9998 SSIM`，M3 Max 全分辨率 `0` Swap 换出。*

### 4. 电影级音画视频（`MiniMax-H3 33.1B` · `960×544`、`73 帧 = 3.04s @ 24 fps` + `32 kHz` 立体声）

在 **36 GB Apple M3 Max** 真机上全程保持 **100% Full Attention**（不做注意力剪枝或画质妥协），结合 4 层 NVMe `Qwen3-VL-32B` 流式编码、`Fast-Q8→BF16` GPU + `16c ANE` 通道切分真并发（`50L`）与 `BigVGAN` `32 kHz` 立体声合成：

| 方案 | 步数 | DiT 耗时 | 视频 VAE（`Sol-H3` vs `36L`） | 端到端总耗时 | 内核 Swap 换出 | 相对基线加速比 |
|---|---:|---:|---:|---:|---:|---:|
| 基线（`8step_v1.2`，36L VAE，串行） | 8 | `724.7 s` | `86.0 s` | `859.7 s`（`14m 20s`） | `656,796` | `1.00×` |
| **`mlx-het-turbo` Exact**（`8step_v1.2` + `Sol-H3-VAE` + GPU/ANE 真并发） | 8 | `574.9 s`（`67–72 s/步`） | **`22.2 s`**（`3.88×`） | **`644.2 s`（`10m 44s`）** | **`35,600`**（`-18.4×`） | **`1.34×`** *（无损原汁原味）* |
| **`mlx-het-turbo` Fast**（`4step_v1.3` + `Sol-H3-VAE` + GPU/ANE 真并发，热态） | 4 | **`~288 s`**（`69.7–74.7 s/步`） | **`21.8 s`**（`3.94×`） | **`~353 s`（`~5m 53s`）** | 极低 | **`2.44×`** |

*首次运行全新编译的 4 步 ANE 缓存会包含一次性的 macOS `aned` E5RT 编译耗时（约 `101 s`，首次冷跑 `454.2 s` → 后续热态 `~353 s`）；`BigVGAN` `32 kHz` 立体声音频解码约 `1.8 s`。*

### 5. 跨芯片与内存规格闭式自适应（`16 GB – 512 GB` · `M1–M6+ Ultra`）

启动时由 `detect_chip_profile()`、`calibrate_host_silicon()` 与 `select_video_het_policy()` 依据本机实测算力与内存预算闭式求解最优均衡（`solve_video_nash_ratios`），面向未来更强芯片自动全速拉满，无需手工改参：

| 芯片与统一内存档位 | 代表机型（`M1–M6+`） | 生图 DiT 自动策略 | 电影音画视频（`MiniMax-H3 33.1B`）自动策略 |
|---|---|---|---|
| **16 GB – 24 GB** | Mac mini（`M1–M4`）、MacBook Air（`M1–M5`） | 4 层 NVMe 文本流 + `Packed Q8` DiT（`24 GB M5+` 启用 NAX `Dense BF16`）+ `win=2..3` ANE + FP16 VAE（`8.5–12.8 GB` 峰值，`0` Swap） | 4 层 NVMe `Qwen3-VL-32B` 流式编码 + `Fast-Q8` DiT（`<=16 GB M1–M3` 启用 SSD 滑动窗）+ M4 38-TOPS MIL ANE `85%` 分担（`win=2`） |
| **32 GB – 48 GB** | MacBook Pro / Mac Studio（`M1–M4 Pro/Max`、`M5 Pro 48G`） | 4 层 NVMe 文本流 + `Dense BF16` DiT + 环形预取 ANE（`win=3..8`） | 4 层 NVMe `Qwen3-VL-32B` 流式编码 + `Fast-Q8`（`48 GB M5+` 自动切换 `GPU-NAX BF16`）+ 通道切分 GPU/ANE 真并发（`win=3`） |
| **64 GB – 128 GB** | **M5 Max（`64–128 GB`）**、**M6 Max（`64–128 GB`）** | 文本编码器全常驻 + `Dense BF16` GPU-NAX + `30/32L` 全常驻 ANE 池 | **`GPU-NAX BF16` + 50 层全常驻 ANE 池（`win=50`）** + M6 自动启用 `32c` 双 ANE 双流 tile 并发 |
| **192 GB – 512 GB** | **M5 Ultra（`192 GB+`）**、**M6 Ultra（`256–512 GB`）**、**M7+ Ultra** | 全栈常驻 + 双槽 ANE + 10 GB Metal 缓冲池 | **`Qwen3-VL-32B` 全常驻 + `GPU-NAX BF16` + `32c/64c` 双 ANE 双流并发（`win=50`）**；若未来 GPU-NAX 算力超过有效 ANE `>= 8×`，自动切换 **纯 GPU-NAX 旁路** |

### 实机出图样例

<p align="center">
  <img src="docs/assets/showcase_grid.png" alt="Apple Silicon 本地实机出图样例" width="90%"/>
</p>

<details>
<summary>展开查看动态概览与 1080p 演示视频</summary>
<br/>
<p align="center">
  <a href="docs/assets/promo_launch.mp4">
    <img src="docs/assets/promo_launch.gif" alt="mlx-het-turbo 异构推理架构与实测总览（点击查看 1080p MP4）" width="100%"/>
  </a>
</p>
</details>

---

## 底层实现原理

```mermaid
flowchart TD
    UI["macOS Swift 6 应用 (生图 · 编辑 · AVKit 视频) · Web 工作台 · OpenAI 图/视接口 · 8 工具 MCP · ComfyUI · SDK"]
    ENG["ResidentEngine + BaseMediaAdapter + 闭式 Auto-Nash 硬件规划器 (M1–M6+ Ultra)"]
    TXT["阶段 1：4 层 NVMe 顺序文本流 (Qwen3-4B / Qwen3-VL-32B · MADV_SEQUENTIAL · 零磁盘写入)"]
    DIT["阶段 2：Token 切分图像/LLM & 通道切分 50L 视频 DiT"]
    subgraph UMA["统一内存零拷贝 (UMA)"]
        GPU["Metal GPU / MLX (Dense BF16 / GPU-NAX / Fast-Q8 · 前缀 / GPU 通道)"]
        ANE["CoreML ANE / Swift 桥接层 (IOSurface + DLPack · 单流或 32c/64c 双 ANE 双流)"]
    end
    VAE["阶段 3：纯 NHWC FP16 图像 VAE (α=2^-5 · 61.3 dB) & Sol-H3-VAE + BigVGAN 32 kHz 立体声"]

    UI --> ENG --> TXT --> DIT
    DIT --> GPU
    DIT --> ANE
    GPU --> VAE
    ANE --> VAE
```

### 1. 零拷贝 `IOSurface` + DLPack：GPU 与 ANE 同帧并发
常规 CoreML `MLMultiArray` 每次推理都要跨 XPC 把张量拷贝给 `aned` 守护进程，M3 Max 单层 ANE 吞吐会被卡在 `5.85 TFLOPS`。原生 Swift 桥接层（[ane_ffn_bridge.swift](src/mlx_het_turbo/native/ane_ffn_bridge.swift)）直接用 `kCVPixelFormatType_OneComponent16Half` 的 `IOSurface` 共享物理页承载输入，通过 `MLPredictionOptions.outputBackings` 绑定输出并经 `mx.from_dlpack` 零拷贝接回 MLX（`0.07 ms` vs `1.82 ms`）。ANE DMA 直接写回锁页统一内存，M3 Max 单层 `Conv1x1` 升至 `7.32 TFLOPS`（`1.45×`），1,101 万个 FP16 元素逐位零误差；M4/M5 上配合 SRAM 分块 CoreML 9 `MIL` 可达 `15.60–16.53 TFLOPS`。

执行时先由 GPU 通过 `mx.async_eval` 异步投递零偏移前缀切片 `x[:, :s_gpu, :]`，再向 ANE 提交后缀切片 `x[:, s_gpu:, :]` 掩盖驱动开销。模 $K$ 环形异步预取池以约 `1.2 GB` 锁页内存轮转全网 60–64 个算子，并预留了 M6 双 16 核 ANE 双槽并发。

### 2. 原地 `Dense BF16`（`simdgroup_matrix` / NAX）矩阵引擎
32 层真实冷缓存 DRAM 扫描显示，长序列（`S = 4096`）下 `QuantizedLinear`（`q8`）由于高频 `uint32` 解包与分组缩放开销，有效算力会从单层缓存的 `8.2 TFLOPS` 跌到 `5.06 TFLOPS`，且无法走 Metal 4 NAX 矩阵单元。内存允许时，引擎将合并后的 `W_qkv`、`W_out`、`W_gate_up`、`W_down` 按层原地展开为稠密 `bfloat16`，用零拷贝 `nn.Linear` 视图替换原模块引用（不留双份权重）。M3 Max 稳定跑到 `8.95 TFLOPS`（`1024²` 跨层提速 `1.77×`），M5 GPU-NAX 达 `11.93 TFLOPS`。

### 3. 四层滑动窗口 NVMe 顺序流式文本编码
`4.3–8.8 GB` 的文本编码器只在首步前执行一次。[ssd_flash.py](src/mlx_het_turbo/optimizations/ssd_flash.py) 和 [fast_text.py](src/mlx_het_turbo/optimizations/fast_text.py) 剥离无效 Padding，重复提示词由 32 条内存 LRU 在 `0.000 s` 内返回；冷提示词对原连续 `.safetensors` 分片施加只读 `madvise(MADV_SEQUENTIAL | MADV_WILLNEED)`（约 `6.5 GB/s` 顺序预读），每次流式执行 4 层 Transformer 并立即回收。文本编码瞬态内存从 `+8.8 GB` 压到 `+0.88 GB`，运行期零磁盘写入（零 TBW 损耗），进入去噪阶段后编码器内存归零。

### 4. 齐次尺度等变（$\alpha = 2^{-5}$）纯 NHWC FP16 VAE
将 VAE 重写为纯 `NHWC`（[qwen21_fast_vae.py](src/mlx_het_turbo/optimizations/qwen21_fast_vae.py)、[zimage_fast.py](src/mlx_het_turbo/optimizations/zimage_fast.py)）并把 `ChannelNorm` 折叠为单算子 `mx.fast.rms_norm` 后，省去了 30+ 次全图维度转置。但 `Qwen21VAE` 在 `1024×1024` 下残差幅值高达 `3.45×10⁵`，超过 `FP16` 上限（`65,504`）导致 `Inf/NaN` 黑斑，而退回 7 位尾数的 `BF16` 会损失约 `10 dB` PSNR。

利用尾层 `norm_out`（`RMSNorm`）的齐次尺度不变性 $\text{RMSNorm}(\alpha x) \equiv \text{RMSNorm}(x)$，在 `up_blocks[3:]` 注入 2 的整数次幂缩放 $\alpha = 2^{-5} = \frac{1}{32}$ —— 只对 IEEE-754 FP16 指数减 5，10 位尾数零舍入误差，将最大激活值压在 `10,792` 以内并在 `norm_out` 精确抵消。最终相对 `FP32` 达 `61.3 dB PSNR / 0.9998 SSIM`，`512²` 解码仅 `0.18–0.35 s`，`1024²` 仅 `1.06–1.49 s`。

<p align="center">
  <img src="docs/assets/pixel_diff_proof.png" alt="齐次尺度等变 alpha=2^-5 FP16 VAE 激活包络与无损 PSNR 对照" width="100%"/>
</p>

### 5. 零重编译动态形状图、末层死算力剪枝与轨迹调度
- 闭包常量捕获消除 `@mx.compile` 显式权重入参的 `+340 ms/步` 损耗，跨注意力启用 `shapeless=True` 实现任意长度提示词 `0.00 ms` 零重编译。
- `Z-Image-Turbo` 第 29 层输出后文本 token 会被直接丢弃；剪除末层无用文本 Query、Attention Out、SwiGLU FFN 与 Head 并融合原生 `BF16 adaLN`，0 bit 数学误差。
- 8 步蒸馏 `Qwen-Image-2.1` 上采用锚点 `(0, 2, 5, 7)` 配合一阶 $\sigma$-Taylor 外推（[taylorseer.py](src/mlx_het_turbo/optimizations/taylorseer.py)），4 次前向达到 `0.9110 SSIM`。

### 被实测证伪的 13 项负向实验

研发过程中我们还实测淘汰了 13 项纸面合理但在 UMA 上负收益的方案（完整记录见 [docs/OPTIMIZATION_METHODOLOGY.zh-CN.md](docs/OPTIMIZATION_METHODOLOGY.zh-CN.md) 与 [论文 PDF](paper/mlx_het_turbo_arxiv.pdf)），挑 3 个典型案例：

- **三路并发（`GPU + ANE + CPU AMX`）净收益仅 `1.01–1.03×`：** AMX 单跑可达 `2.03 TF`，但额外 `~18 W` 功耗和每层 `604 MB` FP32 读取撞上 SoC 功耗/带宽墙，反过来拖低 GPU 频率；双路 `GPU + ANE`（~5 W ANE）更优。
- **多线程并发预取 ANE 模型退化（`0.937 s → 1.534 s`）：** `aned` 守护进程内部有全局模型加载 IPC 锁，并发 `MLModel` 加载会阻塞正在进行的推理，改为每池独立串行队列后恢复正常。
- **按单层微基准定 GPU/ANE 切分比失真：** 单层循环会把 `236 MB` 权重留在 SLC/L2 热缓存里，虚高 GPU 速率约 20%；另外 `@mx.compile` 内对 GPU 做非零行偏移切片会引发每步 `3.84 GB` 拷贝。

---

## 生态集成与 Python SDK

### OpenAI 兼容生图与视频接口
对接 Open WebUI、Cherry Studio、LobeChat 与 `openai` SDK：
- **Base URL：** `http://127.0.0.1:8088/v1`（`GET /v1/models` · `POST /v1/images/generations` · `POST /v1/videos/generations` · `POST /api/generate/video` · `/api/hardware` · `/api/calibrate`）
- **API Key：** `local-no-key-needed`

### 原生 stdio MCP Server（Claude Code、Cursor、Codex、Antigravity）
提供 8 个工具：`list_image_models`、`generate_local_image`、`edit_local_image`、`generate_local_video`、`get_hardware_telemetry`、`calibrate_apple_silicon`、`unload_model`、`list_recent_images`。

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

### ComfyUI 自定义节点
将 [`integrations/comfyui_mlx_het_turbo`](integrations/comfyui_mlx_het_turbo/README.md) 软链接或复制到 `ComfyUI/custom_nodes/`，即可在工作流中使用 `MLXHetTurboGenerate` 和 `MLXHetTurboStatus`。

### Python SDK（`mlx_het_turbo.core`）
- `detect_chip_profile()` — 检测 `M1–M6+` 架构、Metal 4 NAX、CoreML MIL 偏好与 `32c/64c` 双 ANE（`Ultra` 与 `M6+`）。
- `calibrate_host_silicon()` — 运行 4 秒 Auto-Nash 标定并写入 `~/.cache/mlx-het-turbo/chip_profile.json`（`schema_version=2`，同时给出图像与视频纳什配比）。
- `select_video_het_policy()` — 闭式视频 DiT 硬件执行规划器（`GPU-NAX BF16`、`Fast-Q8`、双 ANE 双流并发、`50L` 全常驻与纯 GPU-NAX 旁路）。
- `HetANEPool` — 单流与双 ANE 双流零拷贝 `IOSurface` + DLPack CoreML ANE 执行池。
- `HetLoRAOverlay` — 零重编译 GPU 残差 LoRA 叠加（误差 `< 1e-4`，支持 `.safetensors`）。
- `HetLLMPrefillBlock` — 即插即用的 MLX 长上下文 LLM SwiGLU Prefill 加速器。

---

## 论文与引用

- **英文技术报告（10 页 PDF）：** [paper/mlx_het_turbo_arxiv.pdf](paper/mlx_het_turbo_arxiv.pdf) · DOI [`10.5281/zenodo.24894431`](https://doi.org/10.5281/zenodo.24894431)
- **技术博客：** [Hugging Face Blog](https://huggingface.co/blog/Nickname4th/mlx-het-turbo-m3-max)
- **优化方法论与 13 项证伪实验完整档案：** [docs/OPTIMIZATION_METHODOLOGY.zh-CN.md](docs/OPTIMIZATION_METHODOLOGY.zh-CN.md)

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

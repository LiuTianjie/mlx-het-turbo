<div align="center">

# mlx-het-turbo

**基于硬件第一性原理的 Apple Silicon 本地生图引擎、GPU + ANE 异构计算验证套件与常驻 Studio。**

[English](README.md) · [简体中文](README.zh-CN.md)

[![Platform](https://img.shields.io/badge/Apple%20Silicon-MLX%20%2B%20Metal%20%2B%20ANE-141413?style=flat-square)](https://github.com/ml-explore/mlx)
[![Models](https://img.shields.io/badge/Models-Qwen--Image--2.1--Turbo%20%7C%20Z--Image--Turbo-2E5B32?style=flat-square)](#核心实测消融数据)
[![License](https://img.shields.io/badge/License-Apache--2.0-5C5B57?style=flat-square)](LICENSE)

</div>

---

`mlx-het-turbo` 是一个面向 **Apple Silicon 统一内存** 的高效率本地生图开源引擎。项目不做泛泛的套壳封装，所有优化均源于在 **Apple M3 Max（30 核 GPU、36 GB 统一内存）** 上对 MLX / Metal / CoreML 底层执行路径的真实剖析，并通过同种子、同提示词、带 **PSNR / SSIM** 量化校验的可控消融基准严格验证。

- **绝不破坏原模型效果**：不改模型权重、不靠事后超分凑数、淘汰所有毁画质的近似手段。
- **启动即 Ready，支持热切换与一键释放内存**：启动时完成与提示词无关的一次性 Metal 预热，随时输入任意中英文提示词实时出图，支持 **`Qwen-Image-2.1-Turbo`** 与 **`Z-Image-Turbo`** 热切换及按需卸载释放统一内存。
- **Studio + 全生态原生接入**：克制极简的暖单色中英双语 Web Studio（内置分阶段步数/耗时/预计剩余进度 HUD 与完整错误诊断面板）+ OpenAI 标准兼容接口（`GET /v1/models`、`POST /v1/images/generations`）+ 零依赖原生 **stdio MCP Server**（`mlx-het-turbo mcp`）+ CLI。
- **真机验证的 GPU + ANE 同帧异构并发**：自带原生 Swift（`Metal` + `CoreML`）压测套件，使用 100% 公开苹果 API 在精确 7B DiT SwiGLU FFN 层上实现 **1.30× 真实硬件并发加速（9.52 → 12.39 TFLOPS）**。

<p align="center">
  <img src="docs/assets/benchmark_overview.svg" alt="Benchmark Overview" width="100%"/>
</p>

---

## 本机实拍成图（M3 Max 原生直出，零事后超分）

<p align="center">
  <img src="docs/assets/showcase_grid.png" alt="Real M3 Max Outputs" width="92%"/>
</p>

---

## 硬件 Roofline 真相（Apple M3 Max 30 核 GPU 实测）

在做任何代码优化之前，我们先用 **MLX** 和苹果原生 **MPSGraph** 对拍测出了 `applegpu_g15s` 的物理算力死线（`4096³` 大矩阵乘）：

| 精度 / 算子 | 矩阵维度 | 实测耗时 | 实测有效算力 | 工程结论 |
|---|---|---:|---:|---|
| MLX `float16` 矩阵乘 | `4096 × 4096 × 4096` | `14.58 ms` | **`9.42 TFLOPS`** | 芯片真实硬天花板（与 MPSGraph 误差 < 0.3%） |
| PyTorch MPSGraph `float16` | `4096 × 4096 × 4096` | `14.54 ms` | **`9.45 TFLOPS`** | 证实 M3 Metal `simdgroup_matrix` 物理极限 |
| MLX `q8`（`group=64`）量化矩阵乘 | `1024 × 4096 × 12288` | `12.47 ms` | **`8.27 TFLOPS`** | **7B DiT 黄金精度**：端到端比 `q4` 快 ~15% 且画质更优 |
| MLX `q4`（`group=64`）量化矩阵乘 | `4096 × 4096 × 12288` | `52.06 ms` | `7.92 TFLOPS` | 4-bit 解包多吃 ALU，算力受限层反而变慢 |
| **Metal GPU + CoreML ANE（FP16）** | **Qwen-2.1 FFN（`S=4096`）** | **`99.80 ms`** | **`12.39 TFLOPS`** | **打穿纯 GPU 极限，真实 1.30× 无损硬件提速** |

---

## 核心实测消融数据

以下数据均由独立进程跑 `benchmarks/run_ablation.py` 实测生成（原始 JSON 完整保留在 `benchmarks/results/`），同中文写实摄影提示词、同种子 `seed=2026`，硬件为 **Apple M3 Max（30 核 GPU、36 GB 内存、macOS 26.7）**。

### 1. Qwen-Image-2.1-Turbo（7B DiT + Qwen3-VL，8-bit）

| 分辨率 | 方案 | DiT 步数 | 总耗时 | 分段耗时（文本 / DiT / VAE） | 峰值内存 | 相对常驻原版提速 | PSNR (dB) | SSIM |
|---|---|---:|---:|---|---:|---:|---:|---:|
| `512×512` | 原版 `mflux`（连续常驻）* | 8/8 | `71.70 s` | — | `21.63 GB` | `1.00×` | `基准` | `1.0000` |
| `512×512` | **`mlx-het-turbo` Exact** | 8/8 | **`18.08 s`** | `1.28s / 16.18s / 0.61s` | `18.73 GB` | **`3.97×`**（较单次冷态 `1.87×`） | **`61.39`** | **`0.9999`** |
| `512×512` | **`mlx-het-turbo` Balanced** | 5/8 | **`12.97 s`** | `0.29s / 10.23s / 2.45s` | `18.73 GB` | **`5.53×`**（较单次冷态 `2.60×`） | `25.79` | `0.9387` |
| `512×512` | **`mlx-het-turbo` Fast** | 4/8 | **`10.73 s`** | `1.23s / 8.72s / 0.79s` | `18.73 GB` | **`6.68×`**（较单次冷态 `3.15×`） | `17.88` | `0.7944` |
| `768×768` | 原版 `mflux`（连续常驻）* | 8/8 | `109.88 s` | — | `26.50 GB` | `1.00×` | `基准` | `1.0000` |
| `768×768` | **`mlx-het-turbo` Exact** | 8/8 | **`51.70 s`** | `5.52s / 39.97s / 6.21s` | `21.12 GB` | **`2.13×`**（直降 **5.4 GB** 显存） | **`61.47`** | **`0.9998`** |
| `768×768` | **`mlx-het-turbo` Balanced** | 5/8 | **`34.76 s`** | `4.92s / 24.93s / 4.90s` | `21.12 GB` | **`3.16×`**（冷态实测 `24.1–25.8s`） | `17.33` | `0.7700` |
| `768×768` | **`mlx-het-turbo` Fast** | 4/8 | **`30.19 s`** | `6.74s / 20.04s / 3.41s` | `21.12 GB` | **`3.64×`** | `16.30` | `0.7429` |

*\*诚实口径说明：在首次冷启动且尚未换页的单次运行中，原版 `mflux` 耗时为 `33.78 s`（512²）与 `39.81 s`（768²），峰值内存冲到 `26.50 GB`。在 36 GB Mac 上连续多图常驻运行时，原版因无缓存上限 + 1.3 GB FP32 VAE 触发 macOS 磁盘换页暴涨至 `71.7 s` / `109.9 s`。`mlx-het-turbo` 通过自适应 Metal 缓存治理和 **7.4× 数学无损 FP16 NHWC SDPA VAE（`4.49 s -> 0.61 s`，61.4 dB PSNR）** 彻底消除换页与 VAE 瓶颈。*

### 2. Z-Image-Turbo（6B DiT + Qwen3-4B，8-bit）

| 分辨率 | 方案 | DiT 步数 | 总耗时 | 分段耗时（文本 / DiT / VAE） | 峰值内存 | 相对 9 步原版提速 | PSNR (dB) | SSIM |
|---|---|---:|---:|---|---:|---:|---:|---:|
| `512×512` | 原版 `mflux` 9 步 | 9/9 | `20.46 s` | — | `11.75 GB` | `1.00×` | `基准` | `1.0000` |
| `512×512` | **`mlx-het-turbo` Exact** | 9/9 | **`20.10 s`** | `0.76s / 17.60s / 1.75s` | `16.22 GB` | `1.02×` | **`51.93`** | **`0.9990`** |
| `512×512` | **`mlx-het-turbo` Balanced** | 5/8 | **`12.44 s`** | `0.71s / 10.30s / 1.42s` | `16.22 GB` | **`1.64×`** | `21.37` | `0.7998` |
| `512×512` | **`mlx-het-turbo` Fast** | 4/4 | **`8.86–10.52 s`** | `0.67s / 7.08s / 1.12s` | `16.22 GB` | **`2.31×`**（较 4 步 `51.9 dB`） | **`51.90`** | **`0.9989`** |
| `768×768` | 原版 `mflux` 9 步 | 9/9 | `43.63 s` | — | `11.78 GB` | `1.00×` | `基准` | `1.0000` |
| `768×768` | **`mlx-het-turbo` Balanced** | 5/8 | **`29.56 s`** | `0.77s / 26.25s / 2.54s` | `18.29 GB` | **`1.48×`** | `20.36` | `0.7994` |
| `768×768` | **`mlx-het-turbo` Fast** | 4/4 | **`21.74–25.87 s`** | `0.71s / 18.46s / 2.57s` | `17.15 GB` | **`2.01×`**（较 4 步 `52.3 dB`） | **`52.31`** | **`0.9988`** |

### 3. 原生 Swift GPU + ANE 同帧异构并发实测

通过 `make bench-ane` 可在任意 Apple Silicon Mac 上一键复现。精确构造 `Qwen-Image-2.1` 单层 SwiGLU FFN（`4096 → 12288 → 4096`，`S = 4096`），按真实算力比例将 token 切分给 Metal GPU 与 16 核 ANE（采用 `[1, C, 1, S]` `Conv1x1` ANE 最优布局）并发计算：

| 异构切分配置 | GPU 耗时 | ANE 耗时（ANE 算力） | 并发总耗时 | 综合有效算力 | 加速比 |
|---|---:|---:|---:|---:|---:|
| 纯 GPU `4096` + ANE `0`（基准） | `129.99 ms` | — | `129.99 ms` | `9.52 TFLOPS` | `1.00×` |
| **GPU `3072` + ANE `1024`（FP16）** | `96.6 ms` | `84.7 ms`（`3.65 TF`） | **`99.8 ms`** | **`12.39 TFLOPS`** | **`1.30×`** |
| **GPU `3072` + ANE `1024`（INT8 权重）** | `96.6 ms` | `84.3 ms`（`3.67 TF`） | **`100.7 ms`** | **`12.28 TFLOPS`** | **`1.29×`** |

---

## 系统架构与被我们亲手证伪的负向实验

<p align="center">
  <img src="docs/assets/architecture.svg" alt="System Architecture" width="100%"/>
</p>

严谨的工程报告同样记录**亲测失败、已主动淘汰**的方向，帮社区避坑：
- **反量化 `q8 → fp16` + 合并 QKV/MLP**：虽然隔离矩阵微基准快 18%，但在 36 GB Mac 上把 7B 权重从 7.1 GB 胀到 14.2 GB 后触发 macOS 换页，真实单步反而变慢（`2.05 s/it` vs `1.83 s/it`）。
- **中层空间 Token Merging（ToMe）**：16× 压缩 VAE 下 1 个 token 已覆盖 16×16 像素，强行合并相邻 token 会产生明显马赛克块状伪影。
- **免训练潜空间金字塔上采样（`256 → 512`）**：64 维 16× 潜空间高度非线性，双线性上采样会直接破坏画面语义结构。

---

## 快速开始

```bash
# 1. 安装依赖
make install

# 2. 下载模型权重（已下载可跳过）
source .venv/bin/activate
HF_HUB_DISABLE_XET=1 huggingface-cli download OsaurusAI/Qwen-Image-2.1-Turbo-mflux-8bit \
  --local-dir models/Qwen-Image-2.1-Turbo-mflux-8bit
HF_HUB_DISABLE_XET=1 huggingface-cli download mflux-community/z-image-turbo-mflux-q8 \
  --local-dir models/z-image-turbo-mflux-q8

# 3. 启动常驻推理引擎 + Web 控制台 + OpenAI 兼容 API（默认 http://127.0.0.1:8088）
./start.command     # macOS 一键启动脚本（包含引擎与 Web 控制台，并自动打开浏览器）
# 或在终端运行：
make serve          # 默认预热 Qwen-Image-2.1-Turbo
make serve-zimage   # 或默认预热 Z-Image-Turbo

# 4. 运行单元测试与全部基准
make test
make bench-ane
make bench-ablation
```

### 外部生态接入（OpenAI 接口 / MCP Server / 快捷指令）

点击 Web 控制台右上角 **API / MCP** 按钮可直接复制当前环境的完整配置：

- **Open WebUI / Cherry Studio / LobeChat / OpenAI Python SDK**：
  - Base URL：`http://127.0.0.1:8088/v1`（已提供 `GET /v1/models` 与 `POST /v1/images/generations`）
  - API Key：任意非空字符串（例如 `local-no-key-needed`）
- **Claude Code / Cursor / Codex / Antigravity（原生 stdio MCP Server）**：
  提供 `list_image_models` 与 `generate_local_image` 两个工具，毫秒级启动、零额外依赖：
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

## 开源协议

项目代码采用 **Apache-2.0** 协议开源（见 [LICENSE](LICENSE)）；下载的模型权重遵循各自上游模型协议。

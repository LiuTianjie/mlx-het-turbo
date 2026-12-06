# Apple Silicon 扩散变换器（DiT）异构推理优化方法论与实验归档

本文档系统归档 `mlx-het-turbo` 在 Apple Silicon 统一内存架构（UMA）上实现**数学零损（Zero-Degradation）极致提速**的完整工程方法论、微架构突破原理、跨芯片自适应扩展机制，以及研发过程中被定量证伪的全部历史探索实验。

---

## 一、核心工程方法论：五步硬件第一性原理闭环

针对本地大模型与高分辨率扩散模型优化，盲目套用 CUDA 经验（如盲目算子融合、激进低比特量化或静态整图编译）在 Apple Silicon 上往往适得其反。本项目的全部优化严格遵循以下五步闭环：

1. **硅片物理标定（Silicon Roofline Profiling）**
   在改动任何业务代码前，使用独立微基准标定目标芯片上各计算单元（Metal GPU `simdgroup_matrix`、16/32 核 ANE `Conv1x1`、CPU AMX）的真实算力上限、算术强度拐点（Ridge Point）与跨加速器并发争用开销。
2. **全链路分段归因与动态范围测绘（Stage & Dynamic-Range Telemetry）**
   将单次推理严格拆解为 `Text Conditioning`、`DiT Denoising（逐层 QKV / Attention / FFN / 同步开销）` 与 `VAE Decoding`，并测绘每一层激活张量的真实动态范围（如 `Z-Image` 第 0 层 FFN `1.08×10⁶` 与 `Qwen21VAE` 尾层 `3.45×10⁵`），从源头杜绝盲目降精度引发的 `FP16` 溢出与 `NaN`。
3. **代数恒等变换优先（Algebraic Equivalence Before Approximation）**
   坚持不修改模型权重分布、不做有损空间下采样：优先采用齐次尺度不变变换（Homogeneous Scale Equivariance）、精确反量化重排（`q8 → Dense BF16`）、零拷贝内存布局重映射（`NCHW → 纯 NHWC`、`IOSurface` 共享帧缓冲）获取确定性加速。
4. **XNU 虚拟内存与存储层次协同治理（UMA & NVMe Lifecycle Governance）**
   在统一内存架构下，显存峰值不仅决定“能否运行”，更直接决定 macOS 内核是否触发 `VM Compressor` 压缩与 `swapfile` 换页，以及操作系统文件页缓存（Page Cache）能否留住 `.mlmodelc` 权重。必须将大体积低频组件（4B–8B 文本编码器）与高频去噪主干（DiT + ANE）在时间轴上错峰驻留。
5. **物理进程隔离与同种子画质审计（Isolated Harness & PSNR/SSIM Audit）**
   每一项优化均在独立干净进程中（杜绝参考模型残留与跨分辨率缓冲池叠加污染），以相同随机种子对标原生 `mflux` 参考图，同时记录端到端耗时、`vm_stat` 换页增量与 `PSNR / SSIM` 保真度。

---

## 二、六大底层架构突破

### 1. 零拷贝 `IOSurface`（`CVPixelBuffer` + `outputBackings`）GPU + ANE 同帧并发
- **痛点**：常规 `CoreML` `MLMultiArray` 推理通过 XPC 向 `aned` 守护进程拷贝输入输出缓冲区，在高频逐层调用下带宽与序列化开销显著。
- **突破**：在原生 Swift 桥接层 [ane_ffn_bridge.swift](../src/mlx_het_turbo/native/ane_ffn_bridge.swift) 中，使用 `kCVPixelFormatType_OneComponent16Half` 格式的 `CVPixelBuffer`（底层由内核 `IOSurface` 共享物理页支撑）绑定输入，并配合 `MLPredictionOptions.outputBackings` 让 16 核 ANE 通过 DMA 直接写回统一内存锁页指针，Python 端零拷贝构造 `mx.array`。
- **收益**：单层 ANE `Conv1x1` QKV 有效吞吐从 `5.85 TFLOPS` 跃升至 **`7.32 TFLOPS`（`1.45×`）**，且与原版 `MLMultiArray` 逐位比对 **11,010,048 个 FP16 元素实现 0 bit 误差**；配合 **GPU 先行异步投递（`mx.async_eval` 先于 ANE 提交）**，彻底掩盖 CPU 调度延迟。

### 2. `Dense BF16`（`simdgroup_matrix`）解锁与 `q8` 反量化 ALU 瓶颈消除
- **痛点**：在 32 层真实跨层 DRAM 流式扫描中，MLX 的 `QuantizedLinear`（`q8, group_size=64`）随序列长度增长（`S = 1024 → 4096`），因每个线程块需高频解包 `uint32` 并乘加 `scales/biases`，寄存器压力导致实测吞吐从 `8.2 TFLOPS` 下滑至 `~5.0 TFLOPS`。
- **突破**：利用 `q8` 权重的精确仿射数学定义 $W_{\text{bf16}} = \text{dequantize}(W_{q8}, s, b)$，在内存预算允许时按层原地展开为合并的 `Dense BF16` 矩阵（`W_qkv`、`W_out`、`W_gate_up`、`W_down`），直接驱动 Apple GPU 硬件 `simdgroup_matrix` 矩阵乘单元持续跑满 **`8.8–9.1 TFLOPS`**，并同步用 `nn.Linear` 零拷贝切片视图替换原模块引用，做到 **0 字节重复权重驻留**。
- **收益**：跨层流式扫描在 `512²` 提速 **`1.17×`**、`768²` 提速 **`1.38×`**、`1024²` 提速高达 **`1.77×`**（单步节省 3.0–4.5 秒），同时与 ANE 的 `704 / 960 / 1216` 分片精确达成毫秒级纳什均衡。

### 3. 类 *LLM in a Flash* 四层滑动窗口顺序流式卸载（零磁盘写入损耗）
- **痛点**：若在 36 GB 机器上同时常驻 `14 GB` `Dense BF16` DiT、`8.8 GB` `Qwen3-VL` 文本编码器与 `1.5 GB` ANE 池，静态工作集将突破可用物理内存并触发剧烈的内核内存压缩与 SSD 交换写入。
- **突破**：在 [ssd_flash.py](../src/mlx_het_turbo/optimizations/ssd_flash.py) 中构建零写入损耗的流式文本编码管线：
  1. **零碎文件、零运行期写入**：直接对模型目录已有的多 GB 连续 `.safetensors` 分片只读调用 `mmap.madvise(MADV_SEQUENTIAL | MADV_WILLNEED)`，触发 XNU 内核 NVMe 硬件顺序预取（M3 Max 实测带宽 `~6.5 GB/s`），运行期 **0 字节磁盘写入（零 TBW 寿命损耗）、0 额外磁盘空间占用**。
  2. **4 层滑动窗口（Sliding-Window Execution）**：惰性挂载（仅需 `20–25 ms`）后，每执行完 4 层 Transformer 立即 `mx.eval(h)` 并释放该 4 层权重缓存，将 `8.8 GB` 文本编码器的瞬态显存峰值压低至 **`+0.88 GB`**，编码结束后去噪阶段文本编码器显存占用严格为 **`0.00 GB`**。
  3. **错峰预热与 32 条内存 LRU 缓存**：在初始化阶段先完成预热提示词编码并清空文本编码器，再展开 `BF16` DiT 与 ANE 池，彻底消除初始化双峰值重叠；重复提示词直接命中内存 LRU（`0.000s`）。

### 4. 齐次尺度等变（$\alpha = 1/32$）纯 NHWC FP16 VAE 解码器
- **痛点**：
  - 原生 VAE 在 MLX `NHWC` 卷积与 PyTorch `NCHW` 归一化之间存在 30+ 次全图转置与 FP32 往返拷贝；
  - 实测测绘发现 `Qwen21VAE` 的 `up_blocks[3..4]` 残差主干幅值高达 **`345,351`**，在 `1024×1024` 下远超 `FP16` 上限（`65,504`）导致溢出黑斑；若简单改用 `BF16`（仅 7 位尾数），PSNR 会下降约 `10 dB`。
- **突破**：
  1. 证明 `Qwen21VAE` 的 `ChannelNorm` 在数学上严格恒等于单算子 `mx.fast.rms_norm(x, gamma, 1e-12)`；
  2. 利用尾层 `norm_out`（RMSNorm）的齐次尺度不变性 $\text{RMSNorm}(\alpha x) \equiv \text{RMSNorm}(x)$，在进入 `up_block[3]` 时施加精确恒等缩放 $\alpha = \frac{1}{32}$（同步缩放后续残差分支输出权重与偏置），将全网最大激活值严格约束在 `< 11,000` 内，既彻底根除 `1024×1024` 溢出，又完整保留 10 位尾数 `FP16` 的 **`~61.3 dB PSNR / 0.9998 SSIM`**；
  3. 对 `ZImageVAE` 在 `1024×1024`（中间层 `S = 16,384`）采用 4 路 Query 分块 FP32 缩放注意力，将注意力工作区从 `1.6 GB` 压缩至 `268 MB`。

### 5. 常量捕获动态形状编译、末层死算力剪枝与缓冲治理
- **突破**：
  - 消除将权重张量作为 `@mx.compile` 显式入参导致的常量折叠失效（立省 `340 ms/步`）；
  - 对跨注意力算子启用 `mx.compile(..., shapeless=True)`，使任意长度的新提示词在全分辨率下均实现 **`0.00 ms` 零重编译**；
  - **末层（Layer 29）冗余条件 Token 零误差剪枝 + 全量 `BF16` 调制堆叠**：在 `Z-Image-Turbo` 的图像+文本联合注意力序列中，第 29 层输出后 `cap_emb` 分段直接被 `_unpatchify` 丢弃。通过在末层 SDPA 前仅截取 `qh[:, :, :x_len, :]`（图像 Query 仍完整关注全部图像与文本 Key/Value），以 **0 bit 数学误差** 直接消除末层全部冗余文本 Query 注意力、`to_out`、`RMSNorm`、`SwiGLU FFN` 及 `FinalLayer` 计算；配合全部 30 层 `adaLN` 与头尾层原地 `BF16` 融合，将 `768×768` 单步压进 **`2.80 s`**（Fast 挺进 **`12.12 s`**，`SSIM` 从 `0.9602` 升至 **`0.9771`**；9 步满血 `SSIM` 从 `0.9377` 升至 **`0.9590`**）；
  - 在生产级 Adapter 内置跨分辨率切换自动回收与内存分级感知缓冲保留（32 GB+ 机型在 `Z-Image` DiT→VAE 间保持缓冲池热态，单次立省 `0.30–0.49 s` 重分配耗时）。

### 6. 蒸馏轨迹感知稀疏跳步（Trajectory-Aware `SigmaTaylorSeer`）
- 针对 `Qwen-Image-2.1-Turbo` 的 8 步蒸馏轨迹，将 `Fast (4/8)` 从截断式 4 步改为完整 8 步 `sample_sigmas` 轨迹上的锚点子序列 `(0, 2, 5, 7)` 配合一阶 $\sigma$-Taylor 零耗时外推，在完全相同的 4 次 DiT 计算开销下，将 `SSIM` 从 `0.8272` 显著提升至 **`0.9110–0.9131`**。

---

## 三、全系 Apple Silicon 通用性与自适应硬件扩展矩阵

本项目的全部优化**均建立在 Apple Silicon 通用架构特性（UMA 统一内存、`simdgroup_matrix`、CoreML ANE `IOSurface`、NVMe 顺序页缓存）之上，绝不绑定单一芯片型号**。运行时引擎通过 `mx.device_info()` 自动探测设备规格并路由至对应最优档位：

| 硬件梯队 | 代表机型 | 自动激活的运行时策略 | 预期收益特征 |
|---|---|---|---|
| **入门紧凑级（16–24 GB UMA）** | Mac mini（M1 / M2 / M4）、MacBook Air | 4 层滑动窗口 NVMe 文本卸载 + `Packed Q8` DiT + 紧凑 `win=2..3` IOSurface ANE + 纯 NHWC FP16 VAE | **收益幅度最大**：原版在 16/24 GB 上极易触发数十秒 Swap 假死；本引擎将常驻工作集压至 `7–9 GB` 彻底消除换页，且在基础款 **M4 Mac mini**（10 核 GPU + 高达 **38 TOPS** 的 16 核 ANE）上，ANE 分担比甚至高于 Max 芯片，异构提速尤为显著 |
| **主力工作站级（32–48 GB UMA）** | MacBook Pro / Mac Studio（M1/M2/M3/M4 Pro & Max）、高配 Mac mini（M4 Pro） | 4 层滑动窗口 NVMe 文本卸载 + **全量 `Dense BF16` DiT** + `win=3` 环形预取 IOSurface ANE | 完美兼顾零换页与满血 `simdgroup_matrix` BF16 吞吐 + 16 核 ANE 同帧并发（`512²` 6–7s 级、`768²` 12–29s 级） |
| **旗舰算力级（64–512 GB UMA）** | Mac Studio / Mac Pro（**M1 / M2 / M3 Ultra**，64 GB+ Max） | **文本编码器全常驻（冷提示词 `< 0.1s`）** + **全量 `Dense BF16` DiT** + **30/32 层全常驻 ANE 池（`win=30/32`，零模型轮换开销）** + 10 GB Metal 缓冲池 | **随核数超线性释放红利**：`Dense BF16` 线性吃满 Ultra 芯片 60–80 核 GPU（`20–28 TFLOPS`）与 800 GB/s 带宽，同时全常驻 `win=32` ANE 池直接调度 32 核双 Die ANE，彻底消除每层 `MLModel` 预取开销（单步额外再省 `150–180 ms`） |

*注：高级用户亦可通过环境变量 `MLX_HET_BF16_DIT=0|1`、`MLX_HET_STREAM_TEXT=0|1`、`MLX_HET_ANE_WINDOW=<N>` 手动覆写任意档位策略。*

---

## 四、历史探索与负向实验完整归档（Falsified Hypotheses）

以下方案均在本项目研发过程中完成了原型编码与真机实测，并因实测收益为负或破坏画质被正式淘汰，特此完整归档供社区参考：

| 探索方向 | 实测现象与定量数据 | 根本原因剖析与最终决策 |
|---|---|---|
| **1. 三路异构并发（`GPU + ANE + CPU AMX`）** | 尽管 10 核 P-Core + 2× AMX 独立运行可达 `2.03 TFLOPS`，但三路同开相对双路 `GPU + ANE` 仅快 `1.01–1.03×`（`88.7 ms` vs `89.5 ms` @ `S=2304`） | 额外 `~18W` CPU/AMX 功耗与每层 `604 MB` FP32 内存读取撞上整机 SoC 功耗/UMA 带宽墙，反过来拉低 GPU 频率；**双路 `GPU + ANE`（~5W ANE + INT8）才是帕累托最优解** |
| **2. 将整颗 36 层文本编码器做多桶 `@mx.compile`** | 预热耗时暴涨至 `42.5s`，额外锁死 `+10.6 GB` Metal 图追踪状态（总驻留达 `28.17 GB`） | 短文本提示词（`15–90` token）下编译图开销远大于收益；改用**去 Padding 原生 C++ 因果 GQA + 4 层滑动流式执行**后零额外显存且更快 |
| **3. 将 `ANEFFNPool` 的 `prefetchQueue` 改为多线程并发（`.concurrent`）** | `Z-Image` 512² 30 层 ANE 扫描从串行队列的 `0.937s` 退化至 `1.534s` | macOS `aned` 守护进程内部持有全局模型加载 IPC 锁；多线程并发调用 `MLModel(contentsOf:)` 会阻塞正在执行的 `model.prediction` 推理线程；**每池独立串行预取队列最优** |
| **4. 尝试在单一共享队列串行预取 QKV 与 FFN 两池** | 512² ANE 扫描退化至 `1.736s` | 单队列使 QKV 池与 FFN 池互相排队等待对方加载完成，预取提前量减半；恢复双池各自独立串行预取队列解决 |
| **5. 删除 `mx.async_eval` 后的显式流同步点** | `Z-Image` 768² 单步从 `2.98s` 退化至 `4.08s` | MLX 异步求值流若不通过显式 `mx.eval` 与默认计算流握手，后续拼接核会退化为等待 ANE 完成后再串行启动 |
| **6. 在 `512×512`（`S=1024`）强开 GPU + ANE 切分** | `Z-Image` 512² 单步为 `1.97s`，慢于纯 `Dense BF16` GPU 的 `1.475s` | 小序列下纯 `BF16` GPU 单层仅需 `48 ms`，跨 30 层 60 次 CPU↔ANE 同步边界的固定开销超过了 ANE 分担收益；因此 `S < 1536` 自动路由至纯 GPU 融合路径 |
| **7. 将 `attn.to_out`（`4096→4096`）一并拆给 ANE** | `Qwen-2.1` 768² DiT 耗时 `31.54s` vs `31.41s`（零净收益），PSNR 从 `40.4 dB` 降至 `36.1 dB` | 多引入每层一次额外同步与量化边界得不偿失；保留在 GPU `Dense BF16` 最优 |
| **8. 在 `Qwen21VAE` 中间层（`C=384`）调用编译态 `scaled_dot_product_attention`** | 输出产生 `NaN` | MLX Metal SDPA 编译路径对非 2 的幂头维度（`384`）不兼容，且 `Qwen21VAE` 为 16× 下采样（`1024²` 下仅 `64×64=4096` token），直接采用 FP32 缩放矩阵乘仅占 `64 MB`、耗时 `6 ms` 且零误差 |
| **9. 移除高分辨率 VAE 各 ResBlock 间的 `mx.eval`** | `Qwen21VAE` 768² 从 `0.77s` 暴涨至 `3.33s` | `1024²` 单张特征图达 `256–512 MB`，不逐块求值会导致计算图同时挂起数 GB 中间张量突破 Metal 缓存池上限，引发内核 IOMMU 页表抖动 |
| **10. 未卸载文本编码器直接在 36 GB 机器展开 `BF16` DiT / 预热双峰值叠加** | 预热期 `compressor` 飙至 `14 GB`，拖慢后续 VAE `1.2s` | 通过“先完成预热提示词编码并清空编码器，再展开 `BF16` DiT + 逐分辨率 `release_memory()`”彻底根除 |
| **11. 空间 Token Merging（ToMe）与免训练潜空间上采样** | 出现明显网格马赛克与语义结构崩塌 | 16× 压缩潜空间每个 token 已承载 `16×16` 像素高频信息，违背零画质妥协原则，直接废弃 |
| **12. 在 36 GB 机器 `1024²` 下将 ANE 截断为 22 层 + 后 10 层纯 `BF16` GPU** | `Qwen-2.1` 1024² 8 步耗时从全 32 层异构的 `55.37s` 增至 `59.87s`（单步 `7.00s` vs `6.23–6.85s`） | 后 10 层纯 GPU 单层耗时较 `BF16 + ANE` 多出约 `65 ms/层`（单步损失 `0.65s`），大于省下的页缓存轮转收益；保持**全 32 层 `BF16 + ANE`** 最优 |
| **13. 依据单层热缓存微基准下调 `Z-Image` ANE 分片（`704 → 448`）并改为非零偏移 GPU 切片** | `Z-Image` 768² 真实 30 层单步从 `(896, 704)` 零偏移切片的 **`2.80–2.88s`** 退化至 `3.15–3.68s` | 两个硬件级原因叠加：① 单层循环测速时 `236 MB` BF16 权重驻留在 SLC/L2 热缓存中虚高了 GPU 速率，而真实 30 层每步冷流式读取 `9.8 GB` DRAM 权重使 GPU 速率回落 ~20%，反观 ANE 从自有 SRAM 读取 4× 更小的 INT8 权重且不争抢 GPU 带宽，`(896, 704)` 才是真实跨层纳什均衡点；② 在多输出 `@mx.compile` 内对 GPU 输入做非零行偏移切片 `ain[:, s_ane:, :]` 会迫使 MLX 每步额外物化 `3.84 GB` 拷贝，而零偏移前缀切片 `ain[:, :s_gpu, :]` 可直接复用首地址视图 |

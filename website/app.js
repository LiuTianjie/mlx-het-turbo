(() => {
  "use strict";

  const VIEWS = ["picavinci", "tech", "benchmarks"];

  const TITLES = {
    zh: {
      picavinci: "Picavinci — Mac 本地图像与有声视频创作工具",
      tech: "核心技术 | Picavinci × mlx-het-turbo",
      benchmarks: "实测数据 | Picavinci × mlx-het-turbo",
    },
    en: {
      picavinci: "Picavinci — Local Image & Sound-Synced Video Studio for Mac",
      tech: "Technology | Picavinci × mlx-het-turbo",
      benchmarks: "Benchmarks | Picavinci × mlx-het-turbo",
    },
  };

  const SHOTS = {
    studio: { dark: "assets/studio-dark.webp", light: "assets/studio-light.webp" },
    cinema: { dark: "assets/cinema-dark.webp", light: null },
    retouch: { dark: "assets/retouch-dark.webp", light: null },
    gallery: { dark: "assets/gallery-dark.webp", light: "assets/gallery-light.webp" },
    silicon: { dark: "assets/silicon-dark.webp", light: null },
    engine: { dark: "assets/engine-dark.webp", light: null },
  };

  const CHIPS = {
    m3max: {
      qkv: 54.4,
      ffn: 46.4,
      chip: "M3 Max · 30c GPU + 16c ANE · 36 GB",
      chipEn: "M3 Max · 30c GPU + 16c ANE · 36 GB",
      gpu: "8.91 TFLOPS · Dense BF16",
      ane: "NNv7 SRAM-Chunked · 8.73 TFLOPS",
      txtZh: "4 层 NVMe 只读流式",
      txtEn: "4-Layer NVMe Read-Only Stream",
      vid: "Fast-Q8→BF16 · Ring (w=3)",
      noteZh: "实测结果：GPU 与 16 核 ANE 吞吐接近 1:1，双路并行下长上下文 Prefill 达 16.28 TFLOPS（1.77×）。",
      noteEn: "Measured: 30-core GPU and 16-core ANE reach near 1:1 balance, hitting 16.28 TFLOPS (1.77×) on L=2048 prefill.",
    },
    m4mini: {
      qkv: 16.5,
      ffn: 13.8,
      chip: "M4 mini · 10c GPU + 16c ANE · 16 GB",
      chipEn: "M4 Mac mini · 10c GPU + 16c ANE · 16 GB",
      gpu: "3.67 TFLOPS · Packed Q8",
      ane: "CoreML 9 MIL · 15.60 TFLOPS",
      txtZh: "4 层 NVMe 流式（0 Swap）",
      txtEn: "4-Layer NVMe Stream (0 Swap)",
      vid: "Fast-Q8 + 85% MIL ANE (w=2)",
      noteZh: "实测结果：基础款 M4 的 MIL ANE 算力超 GPU 四倍，自动将约 85% 负载分配给 ANE，Prefill 提速 4.01×。",
      noteEn: "Measured: M4 MIL ANE outperforms the 10-core GPU by 4×; auto-balancing routes ~85% to ANE for 4.01× prefill.",
    },
    m5air: {
      qkv: 42.4,
      ffn: 37.5,
      chip: "M5 Air · 8c NAX + 16c ANE · 16 GB",
      chipEn: "M5 MacBook Air · 8c NAX + 16c ANE · 16 GB",
      gpu: "11.93 TFLOPS · Metal 4 GPU-NAX",
      ane: "CoreML 9 MIL · 16.53 TFLOPS",
      txtZh: "4 层 NVMe 流式（峰值 10.3 GB）",
      txtEn: "4-Layer NVMe Stream (10.3 GB peak)",
      vid: "Fast-Q8 / NAX BF16 · Ring (w=2)",
      noteZh: "实测结果：无风扇 8 核 NAX 叠加 MIL ANE 达到 18.03 TFLOPS Prefill，Z-Image 768² 仅 10.22 秒。",
      noteEn: "Measured: Fanless 8-core NAX + MIL ANE reaches 18.03 TFLOPS prefill and 10.22s on Z-Image 768².",
    },
  };

  const DIFFUSION_ROWS = [
    { host: "M5 Air (16 GB) · Z-Image-Turbo", res: "512²", base: "19.80 s", turbo: "6.49 s", mem: "8.53 GB", gain: "3.05×", noteZh: "无风扇 · SSIM 0.945", noteEn: "Fanless · SSIM 0.945" },
    { host: "M5 Air (16 GB) · Z-Image-Turbo", res: "768²", base: "30.15 s", turbo: "10.22 s", mem: "10.27 GB", gain: "2.95×", noteZh: "比 36 GB M3 Max 快 14%", noteEn: "14% faster than 36 GB M3 Max" },
    { host: "M5 Air (16 GB) · Z-Image-Turbo", res: "1024²", base: "44.37 s", turbo: "21.80 s", mem: "12.50 GB", gain: "2.04×", noteZh: "快于 M3 Max · SSIM 0.972", noteEn: "Faster than M3 Max · SSIM 0.972" },
    { host: "M4 mini (16 GB) · Z-Image-Turbo", res: "768²", base: "58.4 s", turbo: "16.66 s", mem: "10.27 GB", gain: "3.47×", noteZh: "124 万次 Swap → 0", noteEn: "1.24M swapouts → 0" },
    { host: "M4 mini (16 GB) · Z-Image-Turbo", res: "1024²", base: "OOM / Swap", turbo: "32.70 s", mem: "12.75 GB", gain: "0 OOM", noteZh: "16 GB 零换页稳跑", noteEn: "Zero swap on 16 GB" },
    { host: "M3 Max (36 GB) · Z-Image-Turbo", res: "768²", base: "43.63 s", turbo: "11.90 s", mem: "14.86 GB", gain: "3.66×", noteZh: "Dense BF16 + ANE · SSIM 0.977", noteEn: "Dense BF16 + ANE · SSIM 0.977" },
    { host: "M3 Max (36 GB) · Qwen-Image-2.1 (Fast)", res: "512²", base: "71.70 s", turbo: "7.19 s", mem: "15.94 GB", gain: "9.97×", noteZh: "4 步锚点外推", noteEn: "4-step Taylor schedule" },
    { host: "M3 Max (36 GB) · Qwen-Image-2.1 (Exact)", res: "768²", base: "109.88 s", turbo: "24.37 s", mem: "17.41 GB", gain: "4.51×", noteZh: "满步无损 · SSIM 0.9968", noteEn: "Full-step exact · SSIM 0.9968" },
    { host: "M3 Max (36 GB) · Qwen-Image-2.1 (Exact)", res: "1024²", base: "123.73 s", turbo: "50.88 s", mem: "19.47 GB", gain: "2.43×", noteZh: "FP16 VAE 61.3 dB PSNR", noteEn: "FP16 VAE 61.3 dB PSNR" },
  ];

  const VIDEO_ROWS = [
    { modeZh: "基线（8 步 v1.2 · 36L VAE · 串行）", modeEn: "Baseline (8-step v1.2 · 36L VAE · Serial)", steps: "8", dit: "724.7 s", vae: "86.0 s", total: "14m 20s", swap: "656,796", gain: "1.00×", win: false },
    { modeZh: "mlx-het-turbo Exact（8 步 v1.2 · 并发）", modeEn: "mlx-het-turbo Exact (8-step v1.2 · Co-Exec)", steps: "8", dit: "574.9 s", vae: "22.2 s", total: "10m 44s", swap: "35,600", gain: "1.34×", win: true },
    { modeZh: "mlx-het-turbo Fast（4 步 v1.3 · 热态）", modeEn: "mlx-het-turbo Fast (4-step v1.3 · Warm)", steps: "4", dit: "~288 s", vae: "21.8 s", total: "~5m 53s", swapZh: "极低", swapEn: "Low", gain: "2.44×", win: true },
  ];

  const LLM_ROWS = [
    { chip: "Apple M4 Mac mini (10c GPU + 16c ANE · 16 GB)", gpu: "132.77 ms", het: "33.10 ms", tf: "14.60 TFLOPS", cos: "0.999984", gain: "4.01×" },
    { chip: "Apple M5 MacBook Air (8c NAX + 16c ANE · 16 GB)", gpu: "49.45 ms", het: "26.80 ms", tf: "18.03 TFLOPS", cos: "0.999986", gain: "1.84×" },
    { chip: "Apple M3 Max (30c GPU + 16c ANE · 36 GB)", gpu: "67.37 ms", het: "38.00 ms", tf: "16.28 TFLOPS", cos: "0.999968", gain: "1.77×" },
  ];

  const SCALE_ROWS = [
    {
      tier: "16 – 24 GB",
      macs: "Mac mini (M1–M4) · MacBook Air (M1–M5)",
      imgZh: "4 层 NVMe 流式 + Packed Q8 / NAX BF16 + ANE 滑窗 (w=2..3)",
      imgEn: "4L NVMe stream + Packed Q8 / NAX BF16 + ANE ring (w=2..3)",
      vidZh: "32B 文本流式 + Fast-Q8 + M4 85% MIL ANE 分担",
      vidEn: "32B NVMe stream + Fast-Q8 + M4 85% MIL ANE offload",
    },
    {
      tier: "32 – 48 GB",
      macs: "MacBook Pro / Studio (M1–M4 Pro/Max · M5 Pro)",
      imgZh: "4 层 NVMe 流式 + Dense BF16 + 环形预取 ANE (w=3..8)",
      imgEn: "4L NVMe stream + Dense BF16 + Ring ANE (w=3..8)",
      vidZh: "32B 文本流式 + Fast-Q8 / NAX BF16 + 通道切分并发",
      vidEn: "32B NVMe stream + Fast-Q8 / NAX BF16 + channel-sharded co-exec",
    },
    {
      tier: "64 – 128 GB",
      macs: "MacBook Pro / Studio (M2–M4 Max)",
      imgZh: "文本编码器全常驻 + Dense BF16 + 全层常驻 ANE",
      imgEn: "Resident text encoder + Dense BF16 + full resident ANE",
      vidZh: "Dense BF16 + 50 层全常驻 ANE (w=50)",
      vidEn: "Dense BF16 + 50L resident ANE (w=50)",
    },
    {
      tier: "192 – 512 GB",
      macs: "Mac Studio (M2 Ultra · M3 Ultra)",
      imgZh: "全栈常驻 + 32 核双路 ANE + 10 GB Metal 缓冲池",
      imgEn: "Full-stack resident + 32c Dual-ANE + 10 GB Metal pool",
      vidZh: "32B 编码器全常驻 + 32 核双路 ANE 并发",
      vidEn: "32B resident + 32-core Dual-ANE co-execution",
    },
  ];

  const OPS_ROWS = [
    {
      op: "fused_ane_qkv_rope_v",
      descZh: "手写 Metal 融合内核：利用 16.5 KB 对齐 threadgroup SRAM 直读 ANE IOSurface 通道优先缓冲，单次派发完成合并访存、FP16→BF16 提升、逐头 RMSNorm、FP32 RoPE 与 V 头优先转置。",
      descEn: "Custom Metal kernel reading ANE IOSurface buffers through 16.5 KB padded threadgroup SRAM to fuse FP16→BF16 promotion, per-head RMSNorm, FP32 RoPE, and head-major V transpose in one dispatch.",
      gainZh: "消除中间 DRAM 往返",
      gainEn: "Zero extra DRAM pass",
    },
    {
      op: "fused_nhwc_groupnorm32",
      descZh: "面向 ZImageVAE 手写两遍 100% 合并访存的纯 NHWC GroupNorm(32) + SiLU Metal 内核，彻底干掉 NCHW/分组转置瓶颈。",
      descEn: "Two-pass 100%-coalesced pure-NHWC GroupNorm(32) + SiLU Metal kernel for ZImageVAE, removing full-frame NCHW layout transposes.",
      gainZh: "省 29 次转置 · >5 GB 带宽",
      gainEn: "-29 transposes · >5 GB BW",
    },
    {
      op: "α = 2⁻⁵ FP16 VAE + RMSNorm",
      descZh: "将 ChannelNorm 折叠为单算子 mx.fast.rms_norm，在 up_blocks[3:] 注入精确 1/32 指数平移（零尾数舍入），将 3.45×10⁵ 峰值激活压至 10,792 并在尾层 RMSNorm 精确抵消。",
      descEn: "Folds ChannelNorm into mx.fast.rms_norm and shifts FP16 exponents by -5 (α = 1/32) across up_blocks[3:], capping 3.45×10⁵ activations at 10,792 with zero mantissa rounding.",
      gainZh: "61.3 dB PSNR · 0.18 s",
      gainEn: "61.3 dB PSNR · 0.18 s",
    },
    {
      op: "原地 Dense BF16 + 零偏移切片",
      opEn: "In-Place Dense BF16 + Zero-Offset Slice",
      descZh: "按层原地将 Q8 权重反量化为稠密 bfloat16 零拷贝视图，解锁 simdgroup_matrix 与 Metal 4 NAX；GPU 输入采用零偏移前缀切片 ain[:, :s_gpu, :] 避免编译图隐式拷贝。",
      descEn: "Unpacks Q8 weights in-place into zero-copy dense BF16 views for simdgroup_matrix & Metal 4 NAX; zero-offset prefix slicing avoids implicit @mx.compile copies.",
      gainZh: "1024² +1.77× · 省 3.84 GB/步",
      gainEn: "1024² +1.77× · -3.84 GB/step",
    },
    {
      op: "末层死 Token 剪枝 + shapeless 编译",
      opEn: "Layer-29 Pruning + shapeless Compile",
      descZh: "在 Z-Image 末层（Layer 29）注意力前仅截取图像 Query，以 0 bit 误差剪除全部被丢弃的文本分支 FFN/Norm/Head 计算；闭包常量捕获配合 shapeless=True 消除新提示词重编译。",
      descEn: "Prunes discarded Layer-29 caption Query/FFN/Head with 0 bit error; closure-captured weights + shapeless=True cross-attention eliminate prompt recompilation.",
      gainZh: "立省 340 ms/步 · 0 ms 重编译",
      gainEn: "-340 ms/step · 0 ms recompile",
    },
    {
      op: "ROI 前缀 KV 缓存 + SigmaTaylorSeer",
      opEn: "ROI Prefix KV Cache + SigmaTaylorSeer",
      descZh: "局部编辑按 1:1 选区裁剪并复用位精确 VL/DiT 图像前缀 KV 缓存；8 步蒸馏轨迹采用锚点 (0, 2, 5, 7) 一阶 σ-Taylor 外推，4 次前向即可保持高结构保真。",
      descEn: "1:1 ROI crop with bit-exact VL/DiT image-prefix KV caching for edits, plus anchor (0, 2, 5, 7) first-order σ-Taylor extrapolation on 8-step distilled schedules.",
      gainZh: "重绘 4×–9× · 0.911+ SSIM",
      gainEn: "4×–9× edit · 0.911+ SSIM",
    },
  ];

  const I18N_EN = {
    skip: "Skip to content",
    "nav.picavinci": "Picavinci",
    "nav.tech": "Technology",
    "nav.benchmarks": "Benchmarks",
    "hero.title": "GPU & Neural Engine, driving local creation in lockstep.",
    "hero.sub": "Powered by open-source mlx-het-turbo for fast offline image generation, local retouch, and sound-synced video on Mac.",
    "hero.dl": "Download for Mac",
    "hero.tech": "Explore technology ›",
    "hero.compat": "For Mac with Apple M1 or later · v0.6.3",
    "shot.studio": "Images",
    "shot.cinema": "Video",
    "shot.retouch": "Retouch",
    "shot.gallery": "Gallery",
    "shot.silicon": "Performance",
    "shot.engine": "Models",
    "shot.dark": "Dark",
    "shot.light": "Light",
    "k.1": "Peak speedup over standard local tools",
    "k.2": "Smooth 1024×1024 generation with zero swap",
    "k.3": "Local 24fps film video + 32 kHz stereo audio",
    "c1.t": "Sound-synced video, rendered locally.",
    "c1.d": "Built-in MiniMax-H3 33.1B turns your visual and audio prompts into 24fps video with stereo sound — right on your Mac.",
    "c2.t": "Brush what changes. Keep everything else.",
    "c2.d": "Mask any area to regenerate only what you select — 4× to 9× faster with zero drift outside the selection.",
    "c3.t": "Switch open models in one click.",
    "c3.d": "Manage Qwen-Image-2.1, MiniMax-H3, Z-Image, and FLUX.1 visually, loading or freeing memory whenever you like.",
    "end.t": "Powered by open-source mlx-het-turbo",
    "end.d": "Picavinci is the desktop app built from our open-source heterogeneous inference project. All code, paper, and benchmarks are open.",
    "end.b1": "Read core technology ›",
    "end.b2": "View benchmarks ›",
    "tech.h1": "Use both GPU and Neural Engine together.",
    "tech.lead": "Most local AI tools on Mac run exclusively on the GPU, leaving the 16–64-core Neural Engine idle while pushing 16–36 GB Macs into heavy SSD swap. mlx-het-turbo solves both bottlenecks from the ground up.",
    "nash.h2": "Automatic Cross-Generation Load Balancing (4s Calibration)",
    "nash.qkv": "Attention QKV projection split",
    "nash.ffn": "SwiGLU FFN projection split",
    "kv.chip": "Hardware",
    "kv.gpu": "GPU path",
    "kv.ane": "ANE backend & peak",
    "kv.txt": "Text encoder policy",
    "kv.vid": "33.1B video policy",
    "p1.t": "Zero-Copy GPU × Neural Engine Co-Execution",
    "p1.d": "Standard CoreML copies tensors across processes on every call, capping ANE throughput at 5.85 TFLOPS. Our Swift bridge shares locked IOSurface memory directly with MLX via DLPack, cutting overhead to 0.07 ms and running GPU and CoreML 9 MIL ANE (up to 16.53 TFLOPS) in parallel on every layer.",
    "p1.s": "Bridge overhead 1.82 ms → 0.07 ms",
    "p2.t": "4-Layer Read-Only Streaming, Zero Swap on 16 GB",
    "p2.d": "4B–32B text encoders run only once before generation, yet keeping them in memory forces millions of swapouts on 16–36 GB Macs. We stream weights read-only 4 layers at a time and release them immediately — zero SSD writes and 8.5–12.8 GB peak memory at 1024×1024.",
    "p2.s": "Transient encoder RAM +8.8 GB → +0.88 GB",
    "p3.t": "In-Place Dense BF16 & Lossless FP16 Decoding",
    "p3.d": "Unpacking quantized weights stalls long-sequence GPU throughput; when RAM allows, weights unpack in-place into dense BF16 views for Metal 4 matrix units. Pure-NHWC decoding applies an exact α = 2⁻⁵ exponent shift before RMSNorm to prevent 1024² FP16 overflow while matching FP32 fidelity.",
    "p3.s": "0.9998 SSIM vs full FP32",
    "p4.t": "1:1 Local Retouch & 33.1B Channel-Sharded Video",
    "p4.d": "Local edits crop a 1:1 region around your mask and reuse bit-exact image-prefix KV caches for 4×–9× faster edits with zero outside drift. For 50-layer MiniMax-H3 33.1B, full attention is preserved via channel-sharded GPU/ANE co-execution, cutting total video time by 2.44×.",
    "p4.s": "Zero-drift edits · Video VAE 21.8 s",
    "ops.h2": "Custom Metal Kernels & Operator Optimizations",
    "ops.sub": "Implemented in src/mlx_het_turbo/optimizations/ and the native Swift bridge",
    "ops.th1": "Kernel / Operator",
    "ops.th2": "Engineering Mechanism",
    "ops.th3": "Measured Gain",
    "tech.paperNote": "Full mathematical derivations and ablations are published in our 10-page paper (DOI: 10.5281/zenodo.24894431).",
    "tech.paperLink": "Read technical paper PDF ↗",
    "bench.h1": "Verified Benchmarks.",
    "bench.lead": "Measured live on real Macs against unmodified stock mflux, GPU-only MLX, and the standard 36L VAE baseline. Raw JSON logs are published in benchmarks/results/.",
    "tb1.t": "End-to-End Image Generation",
    "tb1.s": "Z-Image-Turbo & Qwen-Image-2.1 · Warm runs on 16 GB & 36 GB Macs",
    "tb2.t": "Sound-Synced Video (MiniMax-H3 33.1B)",
    "tb2.s": "M3 Max 36 GB · 960×544 · 3.0s 24fps + 32 kHz Stereo",
    "tb3.t": "Long-Context LLM Prefill (L = 2048)",
    "tb3.s": "Same-host GPU-only MLX vs GPU + ANE",
    "tb4.t": "Auto-Scaling Across Memory Tiers (16 GB – 512 GB)",
    "tb4.s": "Solved automatically from measured throughput and RAM",
    "th.host": "Host & Model",
    "th.res": "Size",
    "th.base": "Stock mflux",
    "th.mem": "Peak RAM",
    "th.gain": "Speedup",
    "th.note": "Key Result",
    "th.mode": "Configuration",
    "th.steps": "Steps",
    "th.dit": "DiT Time",
    "th.vae": "Video VAE",
    "th.total": "Total",
    "th.swap": "Swapouts",
    "th.chip": "Apple Silicon Host",
    "th.gpuOnly": "GPU-Only MLX",
    "th.tf": "Throughput",
    "th.cos": "Cosine Sim",
    "th.tier": "Memory",
    "th.macs": "Representative Macs",
    "th.imgPol": "Image Policy",
    "th.vidPol": "MiniMax-H3 33.1B Policy",
    "bench.foot": "All benchmark scripts and machine JSON logs are open-source and reproducible.",
    "bench.logs": "Browse raw JSON logs ↗",
    "contrib.t": "Contribute Your Mac Benchmark",
    "contrib.d": "Have another Apple Silicon chip or memory configuration? Run this one-line benchmark to generate <code>mlx-het-turbo-bench.json</code> on your Desktop, then email it to us for inclusion.",
    "contrib.copy": "Copy command",
    "contrib.mail": "Email report to liu28719976@gmail.com ›",
    "footer.copy": "Powered by open-source mlx-het-turbo · Apache-2.0 · Tao Liu",
  };

  const I18N_ZH = {};
  document.querySelectorAll("[data-i18n]").forEach((el) => {
    I18N_ZH[el.dataset.i18n] = el.innerHTML;
  });

  let lang = "zh";
  let view = "picavinci";
  let shot = "studio";
  let shotTheme = "dark";
  let chip = "m3max";

  function applyView(next) {
    view = VIEWS.includes(next) ? next : "picavinci";
    document.querySelectorAll(".nav-link").forEach((a) => {
      if (a.dataset.nav === view) {
        a.setAttribute("aria-current", "page");
      } else {
        a.removeAttribute("aria-current");
      }
    });
    VIEWS.forEach((v) => {
      const el = document.getElementById(`view-${v}`);
      if (el) el.hidden = v !== view;
    });
    document.title = TITLES[lang][view];
  }

  function navigate(next, updateHash = true) {
    const target = VIEWS.includes(next) ? next : "picavinci";
    if (updateHash && window.location.hash !== `#${target}`) {
      history.replaceState(null, "", `#${target}`);
    }
    const finish = () => {
      const h = document.getElementById(`heading-${target}`);
      if (h) h.focus({ preventScroll: true });
      window.scrollTo({ top: 0, behavior: "instant" });
    };
    if (!document.startViewTransition || window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      applyView(target);
      finish();
      return;
    }
    document.startViewTransition(() => applyView(target)).finished.finally(finish);
  }

  function renderStage() {
    const cfg = SHOTS[shot];
    const hasLight = Boolean(cfg.light);
    if (!hasLight && shotTheme === "light") shotTheme = "dark";
    const src = shotTheme === "light" && hasLight ? cfg.light : cfg.dark;
    const img = document.getElementById("stage-img");

    if (img && img.getAttribute("src") !== src) {
      if (document.startViewTransition && !window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
        document.startViewTransition(() => {
          img.src = src;
        });
      } else {
        img.src = src;
      }
    }

    document.querySelectorAll("[data-shot]").forEach((btn) => {
      btn.setAttribute("aria-selected", String(btn.dataset.shot === shot));
    });
    document.getElementById("shot-dark").setAttribute("aria-pressed", String(shotTheme === "dark"));
    const lightBtn = document.getElementById("shot-light");
    lightBtn.setAttribute("aria-pressed", String(shotTheme === "light"));
    lightBtn.disabled = !hasLight;
  }

  function renderChip() {
    const c = CHIPS[chip];
    const L = lang === "zh";
    const qkvAne = (100 - c.qkv).toFixed(1);
    const ffnAne = (100 - c.ffn).toFixed(1);

    document.querySelectorAll("[data-chip]").forEach((btn) => {
      btn.setAttribute("aria-selected", String(btn.dataset.chip === chip));
    });

    document.getElementById("nash-qkv-txt").textContent = `GPU ${c.qkv.toFixed(1)}% · ANE ${qkvAne}%`;
    document.getElementById("nash-qkv-gpu").style.inlineSize = `${c.qkv}%`;
    document.getElementById("nash-qkv-ane").style.inlineSize = `${qkvAne}%`;

    document.getElementById("nash-ffn-txt").textContent = `GPU ${c.ffn.toFixed(1)}% · ANE ${ffnAne}%`;
    document.getElementById("nash-ffn-gpu").style.inlineSize = `${c.ffn}%`;
    document.getElementById("nash-ffn-ane").style.inlineSize = `${ffnAne}%`;

    document.getElementById("nash-note").textContent = L ? c.noteZh : c.noteEn;
    document.getElementById("kv-chip").textContent = L ? c.chip : c.chipEn;
    document.getElementById("kv-gpu").textContent = L ? c.gpu : (c.gpuEn || c.gpu);
    document.getElementById("kv-ane").textContent = L ? c.ane : (c.aneEn || c.ane);
    document.getElementById("kv-txt").textContent = L ? c.txtZh : c.txtEn;
    document.getElementById("kv-vid").textContent = c.vid;
  }

  function renderTables() {
    const L = lang === "zh";

    const dL = L
      ? ["分辨率", "原版 mflux", "mlx-het-turbo", "峰值内存", "加速比", "关键结果"]
      : ["Size", "Stock mflux", "mlx-het-turbo", "Peak RAM", "Speedup", "Key Result"];

    document.getElementById("tbody-diffusion").innerHTML = DIFFUSION_ROWS.map(
      (r) => `<tr>
        <th scope="row">${r.host}</th>
        <td class="mono end" data-label="${dL[0]}">${r.res}</td>
        <td class="base end" data-label="${dL[1]}">${r.base}</td>
        <td class="win end" data-label="${dL[2]}">${r.turbo}</td>
        <td class="mono end" data-label="${dL[3]}">${r.mem}</td>
        <td class="win end" data-label="${dL[4]}">${r.gain}</td>
        <td class="note" data-label="${dL[5]}">${L ? r.noteZh : r.noteEn}</td>
      </tr>`
    ).join("");

    const vL = L
      ? ["步数", "DiT 耗时", "视频 VAE", "总耗时", "Swap 换出", "加速比"]
      : ["Steps", "DiT Time", "Video VAE", "Total", "Swapouts", "Speedup"];

    document.getElementById("tbody-video").innerHTML = VIDEO_ROWS.map(
      (r) => `<tr>
        <th scope="row">${L ? r.modeZh : r.modeEn}</th>
        <td class="mono end" data-label="${vL[0]}">${r.steps}</td>
        <td class="${r.win ? "mono" : "base"} end" data-label="${vL[1]}">${r.dit}</td>
        <td class="${r.win ? "win" : "base"} end" data-label="${vL[2]}">${r.vae}</td>
        <td class="${r.win ? "win" : "base"} end" data-label="${vL[3]}">${r.total}</td>
        <td class="mono end" data-label="${vL[4]}">${r.swap || (L ? r.swapZh : r.swapEn)}</td>
        <td class="${r.win ? "win" : "base"} end" data-label="${vL[5]}">${r.gain}</td>
      </tr>`
    ).join("");

    const lL = L
      ? ["纯 GPU MLX", "GPU + ANE", "实测算力", "余弦相似度", "加速比"]
      : ["GPU-Only MLX", "GPU + ANE", "Throughput", "Cosine Sim", "Speedup"];

    document.getElementById("tbody-llm").innerHTML = LLM_ROWS.map(
      (r) => `<tr>
        <th scope="row">${r.chip}</th>
        <td class="base end" data-label="${lL[0]}">${r.gpu}</td>
        <td class="win end" data-label="${lL[1]}">${r.het}</td>
        <td class="mono end" data-label="${lL[2]}">${r.tf}</td>
        <td class="mono end" data-label="${lL[3]}">${r.cos}</td>
        <td class="win end" data-label="${lL[4]}">${r.gain}</td>
      </tr>`
    ).join("");

    const sL = L
      ? ["代表机型", "文生图策略", "MiniMax-H3 33.1B 策略"]
      : ["Representative Macs", "Image Policy", "MiniMax-H3 33.1B Policy"];

    document.getElementById("tbody-scale").innerHTML = SCALE_ROWS.map(
      (r) => `<tr>
        <th scope="row" class="num">${r.tier}</th>
        <td class="note" data-label="${sL[0]}">${r.macs}</td>
        <td class="note" data-label="${sL[1]}">${L ? r.imgZh : r.imgEn}</td>
        <td class="note" data-label="${sL[2]}">${L ? r.vidZh : r.vidEn}</td>
      </tr>`
    ).join("");

    const oL = L ? ["底层实现要点", "实测收益"] : ["Engineering Mechanism", "Measured Gain"];
    const opsEl = document.getElementById("tbody-ops");
    if (opsEl) {
      opsEl.innerHTML = OPS_ROWS.map(
        (r) => `<tr>
          <th scope="row" class="num">${L ? r.op : (r.opEn || r.op)}</th>
          <td class="note" data-label="${oL[0]}">${L ? r.descZh : r.descEn}</td>
          <td class="win end" data-label="${oL[1]}">${L ? r.gainZh : r.gainEn}</td>
        </tr>`
      ).join("");
    }
  }

  function applyLang(next) {
    lang = next;
    document.documentElement.lang = lang === "zh" ? "zh-CN" : "en";
    const dict = lang === "zh" ? I18N_ZH : I18N_EN;
    document.querySelectorAll("[data-i18n]").forEach((el) => {
      const k = el.dataset.i18n;
      if (dict[k] !== undefined) el.innerHTML = dict[k];
    });
    document.getElementById("lang-toggle").textContent = lang === "zh" ? "EN" : "中文";
    document.title = TITLES[lang][view];
    renderChip();
    renderTables();
  }

  document.querySelectorAll("[data-nav]").forEach((a) => {
    a.addEventListener("click", (e) => {
      e.preventDefault();
      navigate(a.dataset.nav);
    });
  });

  document.querySelectorAll("[data-shot]").forEach((btn) => {
    btn.addEventListener("click", () => {
      shot = btn.dataset.shot;
      renderStage();
    });
  });

  document.querySelectorAll("[data-shot-theme]").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (btn.disabled) return;
      shotTheme = btn.dataset.shotTheme;
      renderStage();
    });
  });

  document.querySelectorAll("[data-chip]").forEach((btn) => {
    btn.addEventListener("click", () => {
      chip = btn.dataset.chip;
      renderChip();
    });
  });

  document.getElementById("lang-toggle").addEventListener("click", () => {
    applyLang(lang === "zh" ? "en" : "zh");
  });

  const copyBenchBtn = document.getElementById("copy-bench-cmd");
  if (copyBenchBtn) {
    copyBenchBtn.addEventListener("click", async () => {
      const cmd = document.getElementById("bench-cmd")?.textContent?.trim();
      if (!cmd) return;
      try {
        await navigator.clipboard.writeText(cmd);
        copyBenchBtn.textContent = lang === "zh" ? "已复制 ✓" : "Copied ✓";
        setTimeout(() => {
          copyBenchBtn.textContent = lang === "zh" ? "复制命令" : "Copy command";
        }, 1600);
      } catch {
        // Ignore clipboard errors in restricted contexts
      }
    });
  }

  document.querySelectorAll('[role="tablist"]').forEach((list) => {
    list.addEventListener("keydown", (e) => {
      if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(e.key)) return;
      const tabs = Array.from(list.querySelectorAll('[role="tab"]'));
      const i = tabs.indexOf(document.activeElement);
      if (i === -1) return;
      e.preventDefault();
      let next = i;
      if (e.key === "ArrowRight") next = (i + 1) % tabs.length;
      if (e.key === "ArrowLeft") next = (i - 1 + tabs.length) % tabs.length;
      if (e.key === "Home") next = 0;
      if (e.key === "End") next = tabs.length - 1;
      tabs[next].focus();
      tabs[next].click();
    });
  });

  window.addEventListener("hashchange", () => {
    const h = window.location.hash.replace("#", "");
    if (VIEWS.includes(h)) navigate(h, false);
  });

  const initial = window.location.hash.replace("#", "");
  if (VIEWS.includes(initial)) applyView(initial);
  renderStage();
  renderChip();
  renderTables();

  // Progressive scroll-reveal fallback when native CSS view() timeline is unsupported
  if (
    !CSS.supports("(animation-timeline: view()) and (animation-range: entry)") &&
    window.matchMedia("(prefers-reduced-motion: no-preference)").matches
  ) {
    document.documentElement.classList.add("js-scroll-fallback");
    const io = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          if (entry.isIntersecting) {
            entry.target.classList.add("is-visible");
            io.unobserve(entry.target);
          }
        }
      },
      { threshold: 0.12 }
    );
    document.querySelectorAll(".scroll-reveal, .scroll-media").forEach((el) => io.observe(el));
  }
})();

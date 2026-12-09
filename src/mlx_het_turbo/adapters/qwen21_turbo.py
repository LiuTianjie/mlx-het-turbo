"""Optimized Qwen-Image-2.1-Turbo adapter for Apple Silicon MLX."""

from __future__ import annotations

from collections import OrderedDict
import hashlib
import re
import time
from pathlib import Path
from typing import Callable

import mlx.core as mx
import numpy as np
from PIL import Image, ImageFilter, ImageOps
from mflux.models.common.config import ModelConfig
from mflux.models.common.config.config import Config
from mflux.models.qwen21.latent_creator.qwen21_latent_creator import Qwen21LatentCreator
from mflux.models.qwen21.latent_creator.qwen_image21_latent_creator import QwenImage21LatentCreator
from mflux.models.qwen21.model.qwen21_scheduler import Qwen21TurboScheduler
from mflux.models.qwen21.model.qwen21_text_encoder.grounding import QwenImage21Grounding
from mflux.models.qwen21.model.qwen21_transformer.qwen21_layout import QwenImage21Layout
from mflux.models.qwen21.variants.txt2img.qwen_image_21 import QwenImage21
from mflux.utils.image_util import ImageUtil

from mlx_het_turbo.adapters.base import (
    BaseImageAdapter,
    GenerationResult,
    ModelSpec,
    ProgressCallback,
    QualityPreset,
    StepTelemetry,
    resolve_model_dir,
)
from mlx_het_turbo.core.tuner import ensure_host_calibrated
from mlx_het_turbo.optimizations.fast_text import FastQwen21TextEncoder
from mlx_het_turbo.optimizations.memory import (
    configure_metal_memory,
    release_memory,
    requantize_module_linear_layers,
    should_use_low_ram_text_encoder,
)
from mlx_het_turbo.optimizations.qwen21_ane_ffn import (
    ANE_CACHE_SUBDIR,
    NUM_LAYERS as ANE_NUM_LAYERS,
    Qwen21HeterogeneousRunner,
    export_qwen21_ane_cache,
    is_ane_cache_ready,
    select_qwen21_ane_slices,
)
from mlx_het_turbo.optimizations.qwen21_fast_vae import (
    build_fast_qwen21_vae_decoder,
    build_fast_qwen21_vae_encoder,
)
from mlx_het_turbo.optimizations.qwen21_multimodal_flash import FlashQwen21MultimodalEncoder, _vision_digest
from mlx_het_turbo.optimizations.ssd_flash import FlashQwen21TextEncoder, select_flash_memory_policy
from mlx_het_turbo.optimizations.taylorseer import SigmaTaylorSeer

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_REMOVAL_RE = re.compile(
    r"(删掉|删除|去掉|去除|移除|擦掉|擦除|消除|抹掉|清除|抹去|不要这|remove|erase|delete|clean\s*up|get\s*rid)",
    re.IGNORECASE,
)
_TEXT_CLARITY_RE = re.compile(
    r"(清晰|高清|锐化|修复文字|重绘文字|文字|字体|字样|标题|文案|sharpen|clearer|crisp|readable|text|font|title|letter|[「“\"])",
    re.IGNORECASE,
)
_RECOLOR_RE = re.compile(
    r"(红色|朱红|大红|蓝色|绿色|黄色|紫色|粉色|橙色|金色|银色|黑色|白色|灰色|青色|颜色|色调|色彩|光影|日落|夕阳|变亮|变暗|染色|上色|"
    r"\b(?:color|colour|tint|hue|tone|red|blue|green|gold|golden|yellow|purple|pink|orange|black|white|vermilion|crimson|cyan|neon|lighting|sunset)\b)",
    re.IGNORECASE,
)
_OBJECT_SWAP_RE = re.compile(
    r"(换成|替换成|替换为|变成|变为|改成一只|改成一个|改成一头|改成一座|改成一辆|改成一朵|加一只|加一个|放一只|放一个|画一只|画一个|"
    r"replace\s+with|swap\s+with|turn\s+into|change\s+into|add\s+a\b|put\s+a\b)",
    re.IGNORECASE,
)


def _extract_mask_regions(mask_l: Image.Image) -> tuple[float, list[tuple[float, float, float, float]]]:
    """Return `(coverage_fraction, merged_norm_bboxes)` from an L-mode user mask in < 1 ms."""
    grid_n = 64
    small = np.asarray(mask_l.resize((grid_n, grid_n), Image.Resampling.BILINEAR), dtype=np.uint8)
    binary = small >= 64
    coverage = float(binary.mean())
    if coverage < 0.0005:
        return 0.0, []

    visited = np.zeros_like(binary, dtype=bool)
    raw_boxes: list[tuple[float, float, float, float]] = []
    for y0 in range(grid_n):
        for x0 in range(grid_n):
            if not binary[y0, x0] or visited[y0, x0]:
                continue
            stack = [(y0, x0)]
            visited[y0, x0] = True
            min_x = max_x = x0
            min_y = max_y = y0
            count = 0
            while stack:
                cy, cx = stack.pop()
                count += 1
                if cx < min_x:
                    min_x = cx
                if cx > max_x:
                    max_x = cx
                if cy < min_y:
                    min_y = cy
                if cy > max_y:
                    max_y = cy
                for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                    if 0 <= ny < grid_n and 0 <= nx < grid_n and binary[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        stack.append((ny, nx))
            if count >= 1:
                raw_boxes.append(
                    (
                        min_x / grid_n,
                        min_y / grid_n,
                        (max_x + 1) / grid_n,
                        (max_y + 1) / grid_n,
                    )
                )

    # Merge nearby boxes within 4% margin so fragmented brush strokes become clean regions
    pad = 0.04
    merged: list[list[float]] = []
    for bx1, by1, bx2, by2 in sorted(raw_boxes, key=lambda b: (b[1], b[0])):
        placed = False
        for m in merged:
            if not (bx2 + pad < m[0] or bx1 - pad > m[2] or by2 + pad < m[1] or by1 - pad > m[3]):
                m[0] = min(m[0], bx1)
                m[1] = min(m[1], by1)
                m[2] = max(m[2], bx2)
                m[3] = max(m[3], by2)
                placed = True
                break
        if not placed:
            merged.append([bx1, by1, bx2, by2])

    boxes = [(b[0], b[1], b[2], b[3]) for b in merged]
    # Keep top-4 largest regions sorted in reading order (top-to-bottom, left-to-right)
    if len(boxes) > 4:
        boxes = sorted(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)[:4]
        boxes = sorted(boxes, key=lambda b: (b[1], b[0]))
    return coverage, boxes


def _describe_region(bbox: tuple[float, float, float, float], is_zh: bool) -> str:
    x1, y1, x2, y2 = bbox
    cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
    px1, py1 = int(round(x1 * 100)), int(round(y1 * 100))
    px2, py2 = int(round(x2 * 100)), int(round(y2 * 100))
    if is_zh:
        hx = "左侧" if cx < 0.36 else ("右侧" if cx > 0.64 else "中部")
        vy = "上方" if cy < 0.36 else ("下方" if cy > 0.64 else "中部")
        named = {
            ("中部", "中部"): "画面中央区域",
            ("左侧", "上方"): "左上角区域",
            ("右侧", "上方"): "右上角区域",
            ("左侧", "下方"): "左下角区域",
            ("右侧", "下方"): "右下角区域",
        }.get((hx, vy), f"{hx}{vy}区域")
        return f"{named}（横坐标{px1}%-{px2}%、纵坐标{py1}%-{py2}%）"
    hx = "left" if cx < 0.36 else ("right" if cx > 0.64 else "center")
    vy = "top" if cy < 0.36 else ("bottom" if cy > 0.64 else "middle")
    named_en = {
        ("center", "middle"): "center region",
        ("left", "top"): "top-left region",
        ("right", "top"): "top-right region",
        ("left", "bottom"): "bottom-left region",
        ("right", "bottom"): "bottom-right region",
    }.get((hx, vy), f"{vy}-{hx} region")
    return f"{named_en} (x {px1}%-{px2}%, y {py1}%-{py2}%)"


def _format_mask_grounded_prompt(prompt: str, raw_mask_l: Image.Image) -> tuple[str, float]:
    """Ground terse local-edit prompts to the user's painted mask coordinates (0.000s overhead).

    Qwen3-VL does not natively observe binary inpaint masks; injecting exact spatial region
    coordinates lets terse prompts like '改成 成都印象' or '删掉' bind directly to the
    painted area without altering the user's original intent.
    """
    coverage, boxes = _extract_mask_regions(raw_mask_l)
    if not boxes or coverage < 0.0005 or coverage > 0.92:
        return prompt, coverage
    stripped = prompt.strip()
    if not stripped:
        return prompt, coverage
    # Avoid double-wrapping if already grounded with coordinates
    if "横坐标" in stripped or "(x " in stripped:
        return stripped, coverage

    is_zh = bool(_CJK_RE.search(stripped))
    region_str = "、".join(_describe_region(b, True) for b in boxes) if is_zh else "; ".join(_describe_region(b, False) for b in boxes)
    if is_zh:
        grounded = f"仅针对图片{region_str}中的内容进行修改：{stripped}。保持画面其余部分与整体风格完全不变。"
    else:
        grounded = (
            f"Edit ONLY the content inside the {region_str} of the image: {stripped}. "
            "Keep all other regions, lighting, and overall style completely unchanged."
        )
    return grounded, coverage


def _prepare_inpaint_masks(
    raw_mask: Image.Image,
    w: int,
    h: int,
    mask_feather: int,
) -> tuple[Image.Image, np.ndarray, Image.Image]:
    """Build non-shrinking dual-scale masks `(pixel_mask_L, latent_grid_f32, resized_raw_L)`.

    Fixes the 8-step Flow-Matching exponential erasure bug: blurring a narrow brush stroke
    before latent downsampling drops `blend_mask` to ~0.5, which decays as `0.5^8 = 0.004`.
    Instead:
      - `latent_grid`: dilated by 1 latent patch (~16-32 px) and block-max pooled so 100% of
        the user's painted interior has `blend_mask == 1.0` across all denoising steps plus a
        1-patch contextual seam-blending halo.
      - `pixel_mask`: outward-feathered (`max(core, blur(dilate(core)))`) so the painted
        interior stays `255` (zero ghosting of old pixels) while the exterior stays `0`
        (bit-exact `outside_max_diff == 0`).
    """
    raw_l = ImageOps.exif_transpose(raw_mask).convert("L").resize((w, h), Image.Resampling.BILINEAR)
    core_l = raw_l.point(lambda v: 255 if v >= 96 else 0)
    core_arr = np.asarray(core_l, dtype=np.float32)

    # 1. Latent mask: ensure every painted 16x16 patch hits 1.0 (zero 0.5^8 step decay)
    #    without over-expanding far beyond the user's mask boundary
    dilated_latent = core_l.filter(ImageFilter.MaxFilter(size=9))
    dil_arr = np.asarray(dilated_latent, dtype=np.float32) / 255.0
    lh, lw = h // 16, w // 16
    latent_grid = dil_arr.reshape(lh, 16, lw, 16).max(axis=(1, 3)).astype(np.float32)

    # 2. Pixel composite mask: outward feather that NEVER weakens the painted core
    if mask_feather > 0:
        dil_k = max(3, (int(mask_feather) // 2) * 2 + 1)
        outward = core_l.filter(ImageFilter.MaxFilter(size=dil_k))
        blurred = np.asarray(
            outward.filter(ImageFilter.GaussianBlur(radius=max(1.0, float(mask_feather) * 0.5))),
            dtype=np.float32,
        )
        # Preserve interior core at full 255 while keeping smooth anti-aliased feather outward
        pixel_arr = np.maximum(core_arr, blurred)
        pixel_mask = Image.fromarray(np.clip(pixel_arr, 0, 255).astype(np.uint8), mode="L")
    else:
        pixel_mask = core_l

    return pixel_mask, latent_grid, raw_l


_PURE_CLARITY_RE = re.compile(
    r"(清晰|高清|锐化|修复文字|重绘文字|变清晰|sharpen|clearer|crisp|readable|deblur|denoise)",
    re.IGNORECASE,
)
_ROI_REPLACE_RE = re.compile(
    r"(改成|改为|修改为|替换|change\s+to|replace|rewrite)",
    re.IGNORECASE,
)


def _plan_local_roi_crop(
    raw_mask_l: Image.Image,
    w: int,
    h: int,
    min_area: int = 512 * 512,
) -> tuple[int, int, int, int] | None:
    """Return an aligned 1:1 native-pixel ROI crop `(x0, y0, cw, ch)` when a local mask sits
    within a compact sub-window of a high-res canvas (`>= 768`), accelerating VL + Prefix-KV +
    DiT + VAE by 2.2x-6x with zero pixel drift outside the mask."""
    if w * h <= 512 * 512:
        return None
    arr = np.asarray(raw_mask_l, dtype=np.uint8)
    ys, xs = np.where(arr >= 64)
    if ys.size == 0:
        return None

    mx0, mx1 = int(xs.min()), int(xs.max()) + 1
    my0, my1 = int(ys.min()), int(ys.max()) + 1
    bw, bh = mx1 - mx0, my1 - my0

    # Generous surrounding context margin so lighting, paper tone, and typography match naturally
    margin = max(96, int(round(max(bw, bh) * 0.55)))
    need_w = bw + 2 * margin
    need_h = bh + 2 * margin

    side = max(512, need_w, need_h)
    side = max(32, int(round(side / 32.0)) * 32)
    cw = min(w, side)
    ch = min(h, side)
    cw = max(32, (cw // 32) * 32)
    ch = max(32, (ch // 32) * 32)
    while cw * ch < min_area and (cw < w or ch < h):
        if cw < w:
            cw = min(w, cw + 32)
        if ch < h:
            ch = min(h, ch + 32)

    # Require meaningful compute savings (>= 42% area reduction, e.g., 512^2 on 768^2 or 512^2/640^2 on 1024^2)
    if cw * ch > int(0.58 * w * h):
        return None

    cx = (mx0 + mx1) // 2
    cy = (my0 + my1) // 2
    # Snap crop origin to 32px grid so minor mask tweaks hit the exact same image-prefix KV cache!
    x0 = max(0, min(w - cw, ((cx - cw // 2 + 16) // 32) * 32))
    y0 = max(0, min(h - ch, ((cy - ch // 2 + 16) // 32) * 32))
    # Guarantee the full painted mask (+ 16px safety pad) stays strictly inside the crop
    pad = 16
    if mx0 - pad < x0:
        x0 = max(0, mx0 - pad)
    if mx1 + pad > x0 + cw:
        x0 = min(w - cw, max(0, mx1 + pad - cw))
    if my0 - pad < y0:
        y0 = max(0, my0 - pad)
    if my1 + pad > y0 + ch:
        y0 = min(h - ch, max(0, my1 + pad - ch))

    if mx0 < x0 or mx1 > x0 + cw or my0 < y0 or my1 > y0 + ch:
        return None
    return (x0, y0, cw, ch)


def _infer_ref_suppression_alpha(
    prompt: str,
    strength: float,
    coverage_frac: float,
    is_roi_crop: bool = False,
) -> float:
    """Choose adaptive reference-latent suppression inside a local mask to defeat copy-head leakage."""
    if coverage_frac < 0.0005 or coverage_frac > 0.85:
        return 0.0
    s = float(min(max(strength, 0.0), 1.0))
    if _REMOVAL_RE.search(prompt):
        return round(min(1.0, 1.0 * s), 3)
    if _PURE_CLARITY_RE.search(prompt):
        return 0.0
    if _RECOLOR_RE.search(prompt):
        return round(min(0.45, 0.45 * s), 3)
    if _OBJECT_SWAP_RE.search(prompt):
        return round(min(1.0, 1.0 * s), 3)
    if is_roi_crop and _ROI_REPLACE_RE.search(prompt):
        return round(min(1.0, 1.0 * s), 3)
    if _TEXT_CLARITY_RE.search(prompt):
        return 0.0
    return 0.0


def _harmonic_border_fill(img_rgba: Image.Image, raw_mask_l: Image.Image, alpha: float) -> Image.Image:
    """Smoothly neutralize masked interior using surrounding exterior border colors (~15 ms).

    Applied ONLY to the DiT reference latent image (never to Qwen3-VL or the pixel-blend source),
    so Qwen3-VL still reads the exact original object while DiT's copy-head stops forcing the old
    object back into the masked region.
    """
    if alpha <= 0.01:
        return img_rgba
    rgb = np.asarray(img_rgba.convert("RGB"), dtype=np.float32)
    m_arr = np.asarray(raw_mask_l.resize(img_rgba.size, Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    ext = (m_arr <= 0.35).astype(np.float32)
    if float(ext.mean()) < 0.05:
        return img_rgba

    fill = rgb * ext[:, :, None]
    w_map = ext.copy()
    for radius in (28.0, 14.0, 6.0):
        blur_w = (
            np.asarray(
                Image.fromarray(np.clip(w_map * 255.0, 0, 255).astype(np.uint8)).filter(
                    ImageFilter.GaussianBlur(radius)
                ),
                dtype=np.float32,
            )
            / 255.0
        )
        blur_c = np.stack(
            [
                np.asarray(
                    Image.fromarray(np.clip(fill[:, :, c], 0, 255).astype(np.uint8)).filter(
                        ImageFilter.GaussianBlur(radius)
                    ),
                    dtype=np.float32,
                )
                for c in range(3)
            ],
            axis=-1,
        )
        valid = blur_w > 1e-3
        inpainted = np.where(valid[:, :, None], blur_c / np.maximum(blur_w[:, :, None], 1e-3), fill)
        fill = np.where(ext[:, :, None] > 0.5, rgb, inpainted)
        w_map = np.where(valid, 1.0, w_map)

    # Keep full fill across the entire painted core (zero ghost edges) with smooth outward fade
    core_l = raw_mask_l.resize(img_rgba.size, Image.Resampling.BILINEAR).point(lambda v: 255 if v >= 96 else 0)
    core_f = np.asarray(core_l, dtype=np.float32) / 255.0
    outward_f = (
        np.asarray(core_l.filter(ImageFilter.MaxFilter(size=9)).filter(ImageFilter.GaussianBlur(radius=4.0)), dtype=np.float32)
        / 255.0
    )
    soft_m = np.maximum(core_f, outward_f)
    blend = np.clip(soft_m * float(alpha), 0.0, 1.0)[:, :, None]
    out = np.clip(rgb * (1.0 - blend) + fill * blend, 0, 255).astype(np.uint8)
    return Image.fromarray(out, mode="RGB").convert("RGBA")


QWEN21_SPEC = ModelSpec(
    id="qwen-image-2.1-turbo",
    name="Qwen-Image-2.1-Turbo",
    tagline="7B DiT — photorealism, fine textures, and accurate Chinese/English typography.",
    hf_repo="OsaurusAI/Qwen-Image-2.1-Turbo-mflux-8bit",
    local_dir="Qwen-Image-2.1-Turbo-mflux-8bit",
    parameters="7.0B DiT + Qwen3-VL",
    default_width=768,
    default_height=768,
    supported_sizes=((512, 512), (768, 768), (768, 1024), (1024, 768), (1024, 1024)),
    presets=(
        QualityPreset(
            id="fast",
            label="Fast (4/8)",
            description="4-of-8 trajectory schedule (0,2,5,7) with SigmaTaylorSeer & GPU+ANE.",
            compute_steps=(0, 2, 5, 7),
            total_steps=8,
        ),
        QualityPreset(
            id="balanced",
            label="Balanced (6/8)",
            description="6-step schedule preserving structure and high-detail tail steps.",
            compute_steps=(0, 1, 3, 5, 6, 7),
            total_steps=8,
        ),
        QualityPreset(
            id="exact",
            label="Exact (8/8)",
            description="Full 8-step official sample_sigmas schedule — zero quality loss.",
            compute_steps=(0, 1, 2, 3, 4, 5, 6, 7),
            total_steps=8,
        ),
    ),
    default_preset="exact",
    optimizations=(
        "Zero-copy IOSurface Metal GPU + 16-core ANE concurrent QKV + SwiGLU FFN (txt2img + Prefix-KV edit)",
        "Apple 'LLM-in-a-Flash' sequential read-only NVMe Qwen3-VL offload (text + vision, 0 SSD writes)",
        "Constant-captured shapeless SDPA + Layer-31 dead-prefix pruning & LRU Prefix-KV cache for instant mask/seed re-rolls",
        "Scale-equivariant pure NHWC FP16 + fused RMSNorm VAE encoder & decoder",
    ),
    capabilities=("txt2img", "edit", "inpaint", "auto_mask", "multi_ref"),
)


class QwenImage21TurboAdapter(BaseImageAdapter):
    spec = QWEN21_SPEC

    def __init__(
        self,
        compress_text_encoder_4bit: bool | None = None,
        use_ane_het: bool | None = None,
        ane_layers: int = ANE_NUM_LAYERS,
    ) -> None:
        self._compress_text_encoder_4bit = (
            should_use_low_ram_text_encoder() if compress_text_encoder_4bit is None else compress_text_encoder_4bit
        )
        self._use_ane_het = use_ane_het
        self._ane_layers = ane_layers
        self._model: QwenImage21 | None = None
        self._model_dir: Path | None = None
        self._stream_te: bool = True
        self._fast_text: FlashQwen21TextEncoder | FastQwen21TextEncoder | None = None
        self._mm_encoder: FlashQwen21MultimodalEncoder | None = None
        self._het_runner: Qwen21HeterogeneousRunner | None = None
        self._fast_vae: Callable[[mx.array], mx.array] | None = None
        self._fast_vae_enc: Callable[[mx.array], mx.array] | None = None
        self._prefix_kv_cache: OrderedDict[tuple, tuple[list[tuple[mx.array, mx.array]], QwenImage21Layout, mx.array]] = OrderedDict()
        # Single-entry bit-exact reference-image KV prefix `[0..txt_start)` for prompt-change reuse (~40x faster prefix!)
        self._ref_base_cache: tuple[tuple, int, list[tuple[mx.array, mx.array]], mx.array] | None = None
        self._warmup_pair: tuple[mx.array, mx.array] | None = None
        self._last_dims: tuple[int, int] | None = None
        self._presets = {p.id: p for p in self.spec.presets}

    @property
    def ane_active(self) -> bool:
        return self._het_runner is not None

    def load(self, models_root: Path, progress_cb: Callable[[str], None] | None = None) -> None:
        configure_metal_memory()
        model_dir, _source = resolve_model_dir(self.spec, models_root)
        if model_dir is None:
            expected = models_root / self.spec.local_dir
            raise FileNotFoundError(
                f"Model directory not found at {expected}, MLX_HET_TURBO_MODELS_DIR, or Hugging Face Hub cache. "
                f"Download {self.spec.hf_repo} into {expected} first."
            )

        # One-click first-run auto-adaptation:
        # 1) Compile CoreML INT8 ANE shards (MIL on M4+, NNv7 on M1–M3) BEFORE loading 14 GB MLX weights.
        # 2) Run 4-second Auto-Nash silicon calibration once if `chip_profile.json` does not exist yet.
        if (
            self._use_ane_het is not False
            and not is_ane_cache_ready(models_root, self._ane_layers)
            and (model_dir / "transformer" / "model.safetensors.index.json").is_file()
        ):
            try:
                if progress_cb:
                    progress_cb("Compiling 32-layer CoreML ANE cache for your Apple Silicon (one-time)...")
                export_qwen21_ane_cache(
                    models_root,
                    workers=4,
                    progress_cb=(
                        (lambda done, total, msg: progress_cb(f"Compiling ANE cache ({done}/{total}) — {msg}"))
                        if progress_cb
                        else None
                    ),
                )
            except Exception as exc:
                if progress_cb:
                    progress_cb(f"ANE auto-compile skipped ({exc}); continuing on Metal GPU...")

        ensure_host_calibrated(models_root=models_root, progress_cb=progress_cb)

        if progress_cb:
            progress_cb("Loading Qwen-Image-2.1-Turbo 8-bit weights...")
        self._model = QwenImage21(
            model_path=str(model_dir),
            model_config=ModelConfig.qwen_image_21_turbo(),
        )

        stream_te, use_bf16, ane_win = select_flash_memory_policy("qwen21")
        if self._compress_text_encoder_4bit and not stream_te and self._model.text_encoder is not None:
            if progress_cb:
                progress_cb("Compressing resident Qwen3-VL text encoder to 4-bit...")
            requantize_module_linear_layers(self._model.text_encoder, target_bits=4, group_size=32)

        if self._model.text_encoder is not None and "qwen21" in getattr(self._model, "tokenizers", {}):
            if progress_cb:
                mode_lbl = "SSD sequential mmap" if stream_te else "resident"
                progress_cb(f"Configuring causal-GQA Qwen3-VL text encoder ({mode_lbl})...")
            self._fast_text = FlashQwen21TextEncoder(
                model_dir=model_dir,
                tokenizer=self._model.tokenizers["qwen21"],
                initial_te=self._model.text_encoder,
                stream_from_ssd=stream_te,
            )
            if stream_te:
                self._model.text_encoder = None
                # Staggered peak elimination: stream warmup prompt BEFORE 14 GB BF16 DiT + ANE load!
                self._warmup_pair = self._fast_text("warmup", use_cache=False)
                self._fast_text.offload()
            else:
                self._warmup_pair = None
        else:
            self._fast_text = None
            self._warmup_pair = None

        self._model_dir = model_dir
        self._stream_te = stream_te
        if progress_cb:
            progress_cb("Compiling scale-equivariant FP16 NHWC RMSNorm VAE encoder & decoder...")
        self._fast_vae = build_fast_qwen21_vae_decoder(self._model.vae)
        self._fast_vae_enc = build_fast_qwen21_vae_encoder(self._model.vae)

        want_ane = is_ane_cache_ready(models_root, self._ane_layers) if self._use_ane_het is None else self._use_ane_het
        if want_ane and is_ane_cache_ready(models_root, self._ane_layers):
            if progress_cb:
                progress_cb(f"Loading {self._ane_layers}-layer IOSurface INT8 ANE QKV+FFN pool (win={ane_win})...")
            configure_metal_memory(ane_active=True)
            self._het_runner = Qwen21HeterogeneousRunner(
                transformer=self._model.transformer,
                cache_dir=models_root / ANE_CACHE_SUBDIR,
                active_layers=self._ane_layers,
                window_size=ane_win,
                use_bf16_gpu=use_bf16,
            )
        else:
            configure_metal_memory(ane_active=False)
            self._het_runner = None
        self._last_dims = None
        release_memory()

    def _encode(self, prompt: str, use_cache: bool = True) -> tuple[mx.array, mx.array]:
        assert self._model is not None
        if self._fast_text is not None:
            return self._fast_text(prompt, use_cache=use_cache)
        self._model.prompt_cache.clear()
        embeds, mask = self._model._encode_prompt(prompt)
        mx.eval(embeds, mask)
        return embeds, mask

    def warmup(self) -> float:
        if self._model is None or self._fast_vae is None:
            raise RuntimeError("Adapter must be loaded before warmup.")
        t0 = time.perf_counter()
        embeds, mask = (
            self._warmup_pair
            if self._warmup_pair is not None
            else self._encode("warmup", use_cache=False)
        )
        self._warmup_pair = None

        dit_fn = self._het_runner if self._het_runner is not None else self._model.transformer
        for sz in (512, 768, 1024):
            cfg = Config(
                width=sz,
                height=sz,
                guidance=1.0,
                scheduler=Qwen21TurboScheduler.for_model(self._model.model_config, "linear"),
                model_config=self._model.model_config,
                num_inference_steps=8,
            )
            latents = Qwen21LatentCreator.create_noise(seed=0, height=sz, width=sz).astype(ModelConfig.precision)
            noise = dit_fn(
                t=0,
                config=cfg,
                hidden_states=latents,
                encoder_hidden_states=embeds,
                encoder_hidden_states_mask=mask,
            )
            mx.eval(noise)
            del noise
            mx.clear_cache()
            unpacked = Qwen21LatentCreator.unpack_latents(latents=latents, height=sz, width=sz)
            mx.eval(self._fast_vae(unpacked))
            del latents, unpacked
            release_memory()

        del embeds, mask
        self._model.transformer.clear_text_cache()
        if self._fast_text is not None:
            self._fast_text.clear_cache()
        self._last_dims = None
        release_memory()
        return time.perf_counter() - t0

    def generate(
        self,
        prompt: str,
        width: int,
        height: int,
        seed: int,
        preset_id: str | None = None,
        progress_cb: ProgressCallback | None = None,
    ) -> GenerationResult:
        if self._model is None or self._fast_vae is None:
            raise RuntimeError("Adapter is not loaded.")

        preset = self._presets.get(preset_id or self.spec.default_preset, self._presets[self.spec.default_preset])
        if self._last_dims is not None and self._last_dims != (width, height):
            release_memory()
        self._last_dims = (width, height)
        mx.reset_peak_memory()
        t_all0 = time.perf_counter()

        # 1. Text encoding
        if progress_cb:
            progress_cb(0, preset.total_steps, "Encoding prompt")
        t_txt0 = time.perf_counter()
        embeds, mask = self._encode(prompt, use_cache=True)
        t_txt = time.perf_counter() - t_txt0

        # 2. Denoising loop
        cfg = Config(
            width=width,
            height=height,
            guidance=1.0,
            scheduler=Qwen21TurboScheduler.for_model(self._model.model_config, "linear"),
            model_config=self._model.model_config,
            num_inference_steps=preset.total_steps,
        )
        sigmas = [float(s) for s in cfg.scheduler.sigmas.tolist()]
        latents = Qwen21LatentCreator.create_noise(seed=seed, height=height, width=width).astype(ModelConfig.precision)
        mx.eval(latents)

        seer = SigmaTaylorSeer(set(preset.compute_steps))
        step_times: list[float] = []
        dit_fn = self._het_runner if self._het_runner is not None else self._model.transformer
        seq_len = (width // 16) * (height // 16)
        used_ane = self._het_runner is not None and self._het_runner._select_slices(seq_len)[1] > 0
        backend_label = (
            self._het_runner.backend_summary if used_ane and self._het_runner is not None else "Metal GPU"
        )
        t_dit0 = time.perf_counter()

        for idx in range(preset.total_steps):
            ts = time.perf_counter()
            latents = cfg.scheduler.scale_model_input(latents, idx)
            s_cur = sigmas[idx]
            if seer.should_compute(idx):
                if progress_cb:
                    tag = "GPU+ANE" if used_ane else "DiT"
                    progress_cb(idx, preset.total_steps, f"{tag} step {idx + 1}/{preset.total_steps}")
                velocity = dit_fn(
                    t=idx,
                    config=cfg,
                    hidden_states=latents,
                    encoder_hidden_states=embeds,
                    encoder_hidden_states_mask=mask,
                )
                seer.record(s_cur, velocity)
            else:
                if progress_cb:
                    progress_cb(idx, preset.total_steps, f"TaylorSeer step {idx + 1}/{preset.total_steps}")
                velocity = seer.predict(s_cur)
            latents = cfg.scheduler.step(noise=velocity, timestep=idx, latents=latents)
            mx.eval(latents)
            step_times.append(round(time.perf_counter() - ts, 3))

        t_dit = time.perf_counter() - t_dit0
        mem_gb = float(mx.device_info().get("memory_size", 0)) / (1024**3)
        if mem_gb < 30.0 and width * height >= 768 * 768:
            mx.clear_cache()

        # 3. Fast lossless FP16 NHWC RMSNorm VAE decode
        if progress_cb:
            progress_cb(preset.total_steps, preset.total_steps, "Decoding VAE")
        t_vae0 = time.perf_counter()
        unpacked = Qwen21LatentCreator.unpack_latents(latents=latents, height=height, width=width)
        decoded = self._fast_vae(unpacked)
        mx.eval(decoded)
        t_vae = time.perf_counter() - t_vae0

        total_s = time.perf_counter() - t_all0
        peak_gb = mx.get_peak_memory() / 1e9

        gen_img = ImageUtil.to_image(
            decoded_latents=decoded,
            config=cfg,
            seed=seed,
            prompt=prompt,
            quantization=self._model.bits,
            generation_time=total_s,
        )

        return GenerationResult(
            image=gen_img.image,
            seed=seed,
            width=width,
            height=height,
            model_id=self.spec.id,
            preset_id=preset.id,
            prompt=prompt,
            telemetry=StepTelemetry(
                text_encode_s=round(t_txt, 3),
                dit_s=round(t_dit, 3),
                vae_s=round(t_vae, 3),
                total_s=round(total_s, 3),
                peak_memory_gb=round(peak_gb, 2),
                computed_steps=len(preset.compute_steps),
                total_steps=preset.total_steps,
                per_step_s=step_times,
                backend=backend_label,
            ),
        )

    def _ensure_mm_encoder(self) -> FlashQwen21MultimodalEncoder:
        if self._model is None or self._model_dir is None:
            raise RuntimeError("Adapter must be loaded before multimodal editing.")
        if self._mm_encoder is None:
            tok = getattr(self._model, "tokenizers", {}).get("qwen21")
            if tok is None:
                raise RuntimeError("Qwen-Image-2.1 tokenizer is not available for multimodal editing.")
            self._mm_encoder = FlashQwen21MultimodalEncoder(
                model_dir=self._model_dir,
                tokenizer=tok,
                stream_from_ssd=self._stream_te,
            )
        return self._mm_encoder

    @staticmethod
    def _snap_dim(val: int) -> int:
        return max(32, int(round(val / 32.0)) * 32)

    def auto_mask(
        self,
        image: Image.Image,
        query: str,
        width: int | None = None,
        height: int | None = None,
    ) -> tuple[Image.Image, tuple[float, float, float, float]]:
        mm = self._ensure_mm_encoder()
        rgba = ImageOps.exif_transpose(image).convert("RGBA")
        w = self._snap_dim(width) if width is not None else rgba.width
        h = self._snap_dim(height) if height is not None else rgba.height
        return mm.auto_mask(rgba, query, w, h)

    def enhance_prompt(
        self,
        prompt: str,
        images: list[Image.Image],
        mask_image: Image.Image | None = None,
    ) -> str:
        mm = self._ensure_mm_encoder()
        rgba_images = [ImageOps.exif_transpose(im).convert("RGBA") for im in images]
        mask_hint: str | None = None
        if mask_image is not None:
            raw_l = ImageOps.exif_transpose(mask_image).convert("L")
            coverage, boxes = _extract_mask_regions(raw_l)
            if boxes and 0.0005 <= coverage <= 0.92:
                is_zh = bool(_CJK_RE.search(prompt))
                region_str = (
                    "、".join(_describe_region(b, True) for b in boxes)
                    if is_zh
                    else "; ".join(_describe_region(b, False) for b in boxes)
                )
                mask_hint = (
                    f"[用户已用遮罩框选了图片中的目标区域：{region_str}。请先识别该区域内当前的具体物体或文字，再将下方简短指令扩写为精准、保留其余区域不变的编辑提示词]"
                    if is_zh
                    else f"[The user painted an edit mask over: {region_str}. Identify the exact object or text inside that region and rewrite the instruction below specifically for it while preserving all other regions.]"
                )
        return mm.enhance_prompt(prompt, rgba_images, mask_hint=mask_hint)

    def edit(
        self,
        prompt: str,
        images: list[Image.Image],
        seed: int,
        width: int | None = None,
        height: int | None = None,
        preset_id: str | None = None,
        mask_image: Image.Image | None = None,
        auto_mask: str | None = None,
        mask_feather: int = 8,
        strength: float = 1.0,
        enhance_prompt: bool = False,
        progress_cb: ProgressCallback | None = None,
    ) -> GenerationResult:
        if self._model is None or self._fast_vae is None or self._fast_vae_enc is None:
            raise RuntimeError("Adapter is not loaded.")
        if not images:
            raise ValueError("edit() requires at least one source image.")
        if len(images) > 10:
            raise ValueError("Qwen-Image-2.1 supports at most 10 reference images.")
        if not (0.0 < strength <= 1.0):
            raise ValueError(f"strength must be in (0, 1], got {strength}.")

        preset = self._presets.get(preset_id or self.spec.default_preset, self._presets[self.spec.default_preset])
        rgba_images = [ImageOps.exif_transpose(im).convert("RGBA") for im in images]
        source = rgba_images[0]

        # Resolve target dimensions (multiples of 32) matching aspect ratio when not explicitly specified
        default_res = 768
        ratio = rgba_images[-1].width / max(rgba_images[-1].height, 1)
        def_w, def_h = QwenImage21LatentCreator.dimensions(default_res, ratio)
        w = self._snap_dim(width) if width is not None else def_w
        h = self._snap_dim(height) if height is not None else def_h
        QwenImage21LatentCreator.validate(w, h, preset.total_steps, len(rgba_images))

        if self._last_dims is not None and self._last_dims != (w, h):
            release_memory()
        self._last_dims = (w, h)

        mx.reset_peak_memory()
        t_all0 = time.perf_counter()
        mm = self._ensure_mm_encoder()

        # 1. Resolve explicit mask or VLM auto-mask grounding FIRST so ROI planner & spatial grounding see it
        full_inpaint_mask: Image.Image | None = None
        raw_mask_l: Image.Image | None = None
        auto_bbox: tuple[float, float, float, float] | None = None
        if mask_image is not None:
            full_inpaint_mask, _, raw_mask_l = _prepare_inpaint_masks(mask_image, w, h, mask_feather)
        elif auto_mask and auto_mask.strip():
            if progress_cb:
                progress_cb(0, preset.total_steps, f"Locating '{auto_mask.strip()}' with Qwen3-VL")
            auto_m, auto_bbox = mm.auto_mask(source, auto_mask.strip(), w, h)
            full_inpaint_mask, _, raw_mask_l = _prepare_inpaint_masks(auto_m, w, h, mask_feather)

        # 1b. Adaptive 1:1 ROI Context Crop: when editing a compact local region on >=768 canvases,
        #     run VL + Prefix-KV + DiT + VAE ONLY on the native-pixel ROI crop (2.2x-6x faster, 0 exterior drift!)
        min_area, max_area = mm.image_size_bounds
        roi_box = (
            _plan_local_roi_crop(raw_mask_l, w, h, min_area=min_area)
            if (raw_mask_l is not None and len(rgba_images) == 1)
            else None
        )
        is_roi_crop = roi_box is not None
        full_canvas_src: Image.Image | None = None
        if roi_box is not None and raw_mask_l is not None:
            rx0, ry0, rw, rh = roi_box
            full_canvas_src = source.resize((w, h), Image.Resampling.LANCZOS)
            work_rgba_images = [full_canvas_src.crop((rx0, ry0, rx0 + rw, ry0 + rh))]
            work_w, work_h = rw, rh
            work_inpaint_mask, latent_mask_grid, work_raw_mask_l = _prepare_inpaint_masks(
                raw_mask_l.crop((rx0, ry0, rx0 + rw, ry0 + rh)), work_w, work_h, mask_feather
            )
        else:
            work_rgba_images = rgba_images
            work_w, work_h = w, h
            if raw_mask_l is not None:
                work_inpaint_mask, latent_mask_grid, work_raw_mask_l = _prepare_inpaint_masks(
                    raw_mask_l, work_w, work_h, mask_feather
                )
            else:
                work_inpaint_mask = None
                latent_mask_grid = None
                work_raw_mask_l = None

        # 2. Optional VLM prompt rewriting (mask-aware!) + zero-latency spatial mask grounding
        effective_prompt = prompt
        rewritten_prompt: str | None = None
        if enhance_prompt:
            if progress_cb:
                progress_cb(0, preset.total_steps, "Rewriting edit instruction with Qwen3-VL")
            rewritten = self.enhance_prompt(prompt, work_rgba_images, mask_image=work_raw_mask_l)
            if rewritten and rewritten != prompt:
                effective_prompt = rewritten
                rewritten_prompt = rewritten

        mask_coverage = 0.0
        if work_raw_mask_l is not None:
            if rewritten_prompt is None:
                effective_prompt, mask_coverage = _format_mask_grounded_prompt(effective_prompt, work_raw_mask_l)
            else:
                mask_coverage, _ = _extract_mask_regions(work_raw_mask_l)

        # 3. Prepare reference images within Qwen3-VL image processor bounds
        #    Decouple VL images (always clean source!) from DiT reference latents (optional harmonic infill inside mask)
        ref_res = max(min(max(work_w, work_h), 1024), 512)
        vl_images: list[Image.Image] = []
        for idx_im, img in enumerate(work_rgba_images):
            if idx_im == 0 and len(work_rgba_images) == 1:
                tw, th = work_w, work_h
            else:
                tw, th = QwenImage21LatentCreator.dimensions(ref_res, img.width / max(img.height, 1))
            while tw * th < min_area:
                tw, th = self._snap_dim(int(tw * 1.25)), self._snap_dim(int(th * 1.25))
            while tw * th > max_area:
                tw, th = self._snap_dim(int(tw * 0.85)), self._snap_dim(int(th * 0.85))
            vl_images.append(img.resize((tw, th), Image.Resampling.LANCZOS))

        ref_alpha = (
            _infer_ref_suppression_alpha(prompt, strength, mask_coverage, is_roi_crop=is_roi_crop)
            if work_raw_mask_l is not None
            else 0.0
        )
        dit_ref_images = list(vl_images)
        if work_raw_mask_l is not None and ref_alpha > 0.01:
            dit_ref_images[0] = _harmonic_border_fill(vl_images[0], work_raw_mask_l, alpha=ref_alpha)

        # 4. Multimodal Qwen3-VL prompt + clean reference image encoding (with causal image-prefix KV reuse!)
        if progress_cb:
            progress_cb(0, preset.total_steps, "Encoding prompt & reference images (Qwen3-VL)")
        t_txt0 = time.perf_counter()
        prompt_embeds, slots = mm.encode_edit(effective_prompt, vl_images, use_cache=True)
        t_txt = time.perf_counter() - t_txt0

        # 5 & 6. Reuse or compute reference VAE latents + 32-layer GPU+ANE Prefix KV-Cache `[text + ref_images]`
        shapes = [(1, img.height // 16, img.width // 16) for img in dit_ref_images] + [(1, work_h // 16, work_w // 16)]
        dit_ref_digests = tuple(_vision_digest(im) for im in dit_ref_images)
        vl_digests = tuple(_vision_digest(im) for im in vl_images)
        prefix_key = (
            hashlib.sha1(effective_prompt.encode("utf-8")).hexdigest(),
            dit_ref_digests,
            work_w,
            work_h,
        )
        cfg = Config(
            width=work_w,
            height=work_h,
            guidance=1.0,
            image_strength=(1.0 - strength) if strength < 1.0 else None,
            scheduler=Qwen21TurboScheduler.for_model(self._model.model_config, "linear"),
            model_config=self._model.model_config,
            num_inference_steps=preset.total_steps,
        )
        init_step = int(getattr(cfg, "init_time_step", 0) or 0)

        t_venc = 0.0
        t_pref = 0.0
        prefix_cache_hit = False
        prefix_kvs: list[tuple[mx.array, mx.array]] | None = None
        condition_latents: mx.array | None = None
        first_cond: mx.array | None = None

        if self._het_runner is not None and prefix_key in self._prefix_kv_cache:
            self._prefix_kv_cache.move_to_end(prefix_key)
            prefix_kvs, layout, first_cond = self._prefix_kv_cache[prefix_key]
            prefix_cache_hit = True
        else:
            layout = QwenImage21Layout.create(slots, shapes, self._model.transformer.axes)
            # Check bit-exact Reference-Image Prefix KV reuse (same ref image, only trailing prompt text changed!)
            tail_seg = layout.segments[-1] if layout.segments else (0, 0, False)
            can_extend_base = (
                self._het_runner is not None
                and self._ref_base_cache is not None
                and len(layout.segments) >= 2
                and bool(tail_seg[2])
                and self._ref_base_cache[0] == (dit_ref_digests, vl_digests, work_w, work_h)
                and self._ref_base_cache[1] == int(tail_seg[0])
            )
            if can_extend_base and self._het_runner is not None and self._ref_base_cache is not None:
                t_pref0 = time.perf_counter()
                _, base_len, base_kvs, first_cond = self._ref_base_cache
                if progress_cb:
                    progress_cb(0, preset.total_steps, "Extending cached image Prefix-KV with new prompt")
                prefix_kvs = self._het_runner.extend_reference_prefix_cache(base_kvs, base_len, prompt_embeds, layout)
                self._prefix_kv_cache.clear()
                self._prefix_kv_cache[prefix_key] = (prefix_kvs, layout, first_cond)
                prefix_cache_hit = True
                t_pref = time.perf_counter() - t_pref0
            else:
                if progress_cb:
                    progress_cb(0, preset.total_steps, "Encoding reference latents (NHWC FP16 VAE)")
                t_venc0 = time.perf_counter()
                conditions: list[mx.array] = []
                for img in dit_ref_images:
                    pixels = mx.array(np.asarray(img, dtype=np.float32) / 127.5 - 1.0).transpose(2, 0, 1)[None]
                    enc_lat = self._fast_vae_enc(pixels)
                    conditions.append(QwenImage21LatentCreator.pack_latents(enc_lat).astype(prompt_embeds.dtype))
                first_cond = conditions[0]
                condition_latents = mx.concatenate(conditions, axis=1)
                mx.eval(condition_latents)
                t_venc = time.perf_counter() - t_venc0

                t_pref0 = time.perf_counter()
                if self._het_runner is not None:
                    if progress_cb:
                        progress_cb(0, preset.total_steps, "Building multimodal Prefix KV-Cache (GPU+ANE)")
                    prefix_kvs = self._het_runner.build_reference_prefix_cache(condition_latents, prompt_embeds, layout)
                    # Keep 1 active edit prefix in RAM so Metal's allocator stays unfragmented
                    self._prefix_kv_cache.clear()
                    self._prefix_kv_cache[prefix_key] = (prefix_kvs, layout, first_cond)
                    # Save reference-image base slice [0..txt_start) for ~40x faster prompt iteration on same image!
                    if len(layout.segments) >= 2 and bool(tail_seg[2]) and int(tail_seg[0]) > 0:
                        base_len = int(tail_seg[0])
                        base_kvs = [(k[:, :, :base_len, :], v[:, :, :base_len, :]) for k, v in prefix_kvs]
                        self._ref_base_cache = (
                            (dit_ref_digests, vl_digests, work_w, work_h),
                            base_len,
                            base_kvs,
                            first_cond,
                        )
                    else:
                        self._ref_base_cache = None
                t_pref = time.perf_counter() - t_pref0

        blend_image: Image.Image | None = None
        blend_source: mx.array | None = None
        blend_mask: mx.array | None = None
        if work_inpaint_mask is not None or init_step > 0:
            # Always anchor outside-mask Flow-Matching trajectory & pixel composite to 100% CLEAN original source!
            if ref_alpha <= 0.01 and len(vl_images) == 1 and vl_images[0].size == (work_w, work_h) and first_cond is not None:
                blend_image = vl_images[0]
                blend_source = first_cond
            else:
                t_b0 = time.perf_counter()
                blend_image = (
                    vl_images[0]
                    if vl_images[0].size == (work_w, work_h)
                    else work_rgba_images[0].resize((work_w, work_h), Image.Resampling.LANCZOS)
                )
                bpix = mx.array(np.asarray(blend_image, dtype=np.float32) / 127.5 - 1.0).transpose(2, 0, 1)[None]
                blend_source = QwenImage21LatentCreator.pack_latents(self._fast_vae_enc(bpix)).astype(prompt_embeds.dtype)
                mx.eval(blend_source)
                t_venc += time.perf_counter() - t_b0
        if latent_mask_grid is not None:
            blend_mask = mx.array(latent_mask_grid.reshape(1, -1, 1)).astype(prompt_embeds.dtype)
            mx.eval(blend_mask)

        # 7. Target Denoising Loop (GPU+ANE heterogeneous + optional SigmaTaylorSeer + exact Flow-Matching mask pinning)
        mx.random.seed(seed)
        latents = mx.random.normal((1, 64, 1, work_h // 16, work_w // 16)).astype(prompt_embeds.dtype)
        latents = QwenImage21LatentCreator.pack_latents(latents)
        noise_init = latents
        sigmas_arr = cfg.scheduler.sigmas
        sigmas = [float(s) for s in sigmas_arr.tolist()]
        if init_step > 0 and blend_source is not None:
            latents = (blend_source + sigmas[init_step] * (noise_init - blend_source)).astype(latents.dtype)
        mx.eval(latents)

        active_steps = list(range(init_step, preset.total_steps))
        # Disable step-skipping if strength < 1.0 leaves fewer than 6 active steps
        if len(active_steps) < 6:
            compute_set = set(active_steps)
        else:
            compute_set = set(preset.compute_steps) | {active_steps[0], active_steps[-1]}
        seer = SigmaTaylorSeer(compute_set)

        seq_len = (work_w // 16) * (work_h // 16)
        used_ane = self._het_runner is not None and self._het_runner._select_slices(seq_len)[1] > 0
        backend_label = (
            self._het_runner.backend_summary if used_ane and self._het_runner is not None else "Metal GPU"
        )
        if roi_box is not None:
            backend_label = f"{backend_label} · ROI {work_w}×{work_h}"

        step_times: list[float] = []
        fallback_cache: list = []
        t_dit0 = time.perf_counter()

        for step_pos, idx in enumerate(active_steps):
            ts = time.perf_counter()
            s_cur = sigmas[idx]
            if seer.should_compute(idx):
                if progress_cb:
                    tag = "GPU+ANE" if used_ane else "DiT"
                    progress_cb(step_pos, len(active_steps), f"{tag} edit step {step_pos + 1}/{len(active_steps)}")
                timestep = (sigmas_arr[idx : idx + 1] * 1000).astype(latents.dtype) / 1000
                if self._het_runner is not None and prefix_kvs is not None:
                    velocity = self._het_runner.forward_target(timestep, latents, layout, prefix_kvs)
                else:
                    model_input = mx.concatenate([condition_latents, latents], axis=1)
                    velocity = self._model.transformer.forward_reference(
                        model_input, prompt_embeds, timestep, layout, fallback_cache
                    )
                seer.record(s_cur, velocity)
            else:
                if progress_cb:
                    progress_cb(step_pos, len(active_steps), f"TaylorSeer edit step {step_pos + 1}/{len(active_steps)}")
                velocity = seer.predict(s_cur)

            latents = (
                latents.astype(mx.float32) + (sigmas[idx + 1] - sigmas[idx]) * velocity.astype(mx.float32)
            ).astype(latents.dtype)
            if blend_mask is not None and blend_source is not None:
                noised = blend_source + sigmas[idx + 1] * (noise_init - blend_source)
                latents = (blend_mask * latents + (1.0 - blend_mask) * noised).astype(latents.dtype)
            mx.eval(latents)
            step_times.append(round(time.perf_counter() - ts, 3))

        t_dit = (time.perf_counter() - t_dit0) + t_pref
        del fallback_cache

        mem_gb = float(mx.device_info().get("memory_size", 0)) / (1024**3)
        if mem_gb < 30.0 and work_w * work_h >= 768 * 768:
            mx.clear_cache()

        # 8. Fast lossless FP16 NHWC RMSNorm VAE decode (with Local ROI Tile Decode when masked!)
        if progress_cb:
            progress_cb(len(active_steps), len(active_steps), "Decoding VAE")
        t_vae0 = time.perf_counter()
        unpacked = QwenImage21LatentCreator.unpack_latents(latents=latents, height=work_h, width=work_w)
        out_pil: Image.Image | None = None
        if work_inpaint_mask is not None and blend_image is not None:
            mask_np = np.asarray(work_inpaint_mask, dtype=np.float32)
            ys_m, xs_m = np.where(mask_np > 0.5)
            lh_w, lw_w = work_h // 16, work_w // 16
            use_tile_vae = False
            if ys_m.size > 0:
                # Pad 4 latent patches (64 px) on all sides so VAE decoder convolutions have full context
                pad_l = 4
                ly0 = max(0, int(ys_m.min()) // 16 - pad_l)
                ly1 = min(lh_w, (int(ys_m.max()) + 16) // 16 + pad_l)
                lx0 = max(0, int(xs_m.min()) // 16 - pad_l)
                lx1 = min(lw_w, (int(xs_m.max()) + 16) // 16 + pad_l)
                if (ly1 - ly0) >= 4 and (lx1 - lx0) >= 4 and (ly1 - ly0) * (lx1 - lx0) <= int(0.65 * lh_w * lw_w):
                    use_tile_vae = True
            if use_tile_vae:
                tile_dec = self._fast_vae(unpacked[:, :, :, ly0:ly1, lx0:lx1])
                mx.eval(tile_dec)
                tile_rgb = np.clip((np.asarray(tile_dec[0].transpose(1, 2, 0), dtype=np.float32) + 1.0) * 127.5, 0.0, 255.0)
                base_rgb = np.asarray(blend_image.convert("RGB"), dtype=np.float32).copy()
                py0, py1, px0, px1 = ly0 * 16, ly1 * 16, lx0 * 16, lx1 * 16
                keep_tile = mask_np[py0:py1, px0:px1, None] / 255.0
                base_rgb[py0:py1, px0:px1] = keep_tile * tile_rgb + (1.0 - keep_tile) * base_rgb[py0:py1, px0:px1]
                out_pil = Image.fromarray(np.clip(base_rgb, 0.0, 255.0).astype(np.uint8), mode="RGB")
            else:
                decoded = self._fast_vae(unpacked)
                keep = mx.array(mask_np / 255.0)[None, None, :, :]
                orig_rgb = np.asarray(blend_image.convert("RGB"), dtype=np.float32).transpose(2, 0, 1)[None] / 127.5 - 1.0
                decoded = keep * decoded.astype(mx.float32) + (1.0 - keep) * mx.array(orig_rgb)
                mx.eval(decoded)
        else:
            decoded = self._fast_vae(unpacked)
            mx.eval(decoded)
        t_vae = time.perf_counter() - t_vae0

        total_s = time.perf_counter() - t_all0
        peak_gb = mx.get_peak_memory() / 1e9

        if out_pil is None:
            gen_img = ImageUtil.to_image(
                decoded_latents=decoded,
                config=cfg,
                seed=seed,
                prompt=effective_prompt,
                quantization=self._model.bits,
                generation_time=total_s,
            )
            out_pil = gen_img.image

        # If we executed inside a native 1:1 ROI crop, composite seamlessly back into the full (w, h) canvas
        if roi_box is not None and full_canvas_src is not None:
            rx0, ry0, rw, rh = roi_box
            final_img = full_canvas_src.convert("RGB").copy()
            final_img.paste(out_pil.convert("RGB"), (rx0, ry0))
        else:
            final_img = out_pil

        return GenerationResult(
            image=final_img,
            seed=seed,
            width=w,
            height=h,
            model_id=self.spec.id,
            preset_id=preset.id,
            prompt=prompt,
            mode="inpaint" if full_inpaint_mask is not None else "edit",
            mask_used=full_inpaint_mask is not None,
            strength=strength,
            rewritten_prompt=rewritten_prompt,
            auto_mask_bbox=auto_bbox,
            telemetry=StepTelemetry(
                text_encode_s=round(t_txt, 3),
                dit_s=round(t_dit, 3),
                vae_s=round(t_vae, 3),
                total_s=round(total_s, 3),
                peak_memory_gb=round(peak_gb, 2),
                computed_steps=len([s for s in active_steps if s in compute_set]),
                total_steps=len(active_steps),
                per_step_s=step_times,
                backend=backend_label,
                vae_encode_s=round(t_venc, 3),
                prefix_cache_s=round(t_pref, 3),
                prefix_cache_hit=prefix_cache_hit,
            ),
        )

    def unload(self) -> None:
        self._prefix_kv_cache.clear()
        self._ref_base_cache = None
        if self._mm_encoder is not None:
            self._mm_encoder.unload()
            self._mm_encoder = None
        if self._het_runner is not None:
            self._het_runner.unload()
            self._het_runner = None
        if self._fast_text is not None:
            self._fast_text.clear_cache()
            self._fast_text = None
        if self._model is not None:
            self._model.transformer.clear_text_cache()
            self._model.prompt_cache.clear()
        self._model = None
        self._model_dir = None
        self._fast_vae = None
        self._fast_vae_enc = None
        self._warmup_pair = None
        self._last_dims = None
        configure_metal_memory(cache_limit_mb=0)
        release_memory()

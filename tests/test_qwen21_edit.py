"""Unit tests for Qwen-Image-2.1-Turbo heterogeneous image-editing primitives."""

from __future__ import annotations

import mlx.core as mx
import numpy as np

from PIL import Image, ImageDraw
from mflux.models.common_models.qwen3_vl.qwen3_vl_language_model import Qwen3VLTextRMSNorm
from mflux.models.qwen21.model.qwen21_vae.qwen21_avg_down import Qwen21AvgDown
from mlx_het_turbo.adapters.qwen21_turbo import (
    QWEN21_SPEC,
    QwenImage21TurboAdapter,
    _extract_mask_regions,
    _format_mask_grounded_prompt,
    _harmonic_border_fill,
    _infer_ref_suppression_alpha,
    _plan_local_roi_crop,
    _prepare_inpaint_masks,
)
from mlx_het_turbo.optimizations.qwen21_fast_vae import _avg_down_nhwc
from mlx_het_turbo.optimizations.qwen21_multimodal_flash import _infer_quant_params, _qwen3_vl_rms_norm
from mlx_het_turbo.server.app import _parse_multipart_stdlib


def test_avg_down_nhwc_matches_reference_for_temporal_1_and_2():
    mx.random.seed(7)
    for factor_t, in_c, out_c in ((1, 96, 192), (2, 192, 384), (2, 384, 384)):
        mod = Qwen21AvgDown(in_channels=in_c, out_channels=out_c, factor_t=factor_t, factor_s=2)
        x_nhwc = mx.random.normal((1, 16, 16, in_c)).astype(mx.float32)
        ref = mod(x_nhwc.transpose(0, 3, 1, 2)).transpose(0, 2, 3, 1)
        got = _avg_down_nhwc(mod, x_nhwc)
        mx.eval(ref, got)
        diff = float(mx.max(mx.abs(ref - got)).item())
        assert diff < 1e-6, f"factor_t={factor_t} mismatch: max_abs={diff}"


def test_qwen3_vl_rms_norm_bit_exact():
    mx.random.seed(11)
    dim = 128
    ref_mod = Qwen3VLTextRMSNorm(dim, eps=1e-6)
    ref_mod.weight = mx.random.normal((dim,)).astype(mx.bfloat16)
    x = mx.random.normal((1, 17, dim)).astype(mx.bfloat16)
    ref = ref_mod(x)
    got = _qwen3_vl_rms_norm(x, ref_mod.weight, eps=1e-6)
    mx.eval(ref, got)
    assert float(mx.max(mx.abs(ref.astype(mx.float32) - got.astype(mx.float32))).item()) == 0.0


def test_infer_quant_params_8bit_and_4bit():
    w8 = mx.zeros((3456, 288), dtype=mx.uint32)
    s8 = mx.zeros((3456, 18), dtype=mx.bfloat16)
    assert _infer_quant_params(w8, s8, default_bits=8) == (8, 64)

    w4 = mx.zeros((4096, 512), dtype=mx.uint32)
    s4 = mx.zeros((4096, 64), dtype=mx.bfloat16)
    assert _infer_quant_params(w4, s4, default_bits=4) == (4, 64)


def test_multipart_stdlib_parser():
    boundary = "----TestBoundary123"
    ct = f"multipart/form-data; boundary={boundary}"
    body = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="prompt"\r\n\r\n'
        "replace jacket with leather\r\n"
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="image"; filename="src.png"\r\n'
        "Content-Type: image/png\r\n\r\n"
        "PNGDATA\r\n"
        f"--{boundary}--\r\n"
    ).encode("utf-8")
    fields, files = _parse_multipart_stdlib(ct, body)
    assert fields["prompt"] == "replace jacket with leather"
    assert files["image"] == [b"PNGDATA"]


def test_qwen21_spec_declares_edit_capabilities():
    assert {"txt2img", "edit", "inpaint", "auto_mask", "multi_ref"}.issubset(set(QWEN21_SPEC.capabilities))
    assert QwenImage21TurboAdapter._snap_dim(760) == 768
    assert QwenImage21TurboAdapter._snap_dim(10) == 32


def test_mask_region_grounding_and_multiregion_prompt():
    m = Image.new("L", (256, 256), 0)
    draw = ImageDraw.Draw(m)
    draw.rectangle([8, 24, 56, 48], fill=255)  # top-left title region
    cov, boxes = _extract_mask_regions(m)
    assert 0.01 < cov < 0.05
    assert len(boxes) == 1
    grounded_zh, _ = _format_mask_grounded_prompt("改成 成都印象", m)
    assert "左上角区域" in grounded_zh and "改成 成都印象" in grounded_zh and "横坐标" in grounded_zh

    grounded_en, _ = _format_mask_grounded_prompt("change to red", m)
    assert "top-left region" in grounded_en and "change to red" in grounded_en

    # Full-canvas mask should NOT wrap with local coordinates
    full = Image.new("L", (128, 128), 255)
    unchanged, full_cov = _format_mask_grounded_prompt("make it sunset", full)
    assert full_cov > 0.95 and unchanged == "make it sunset"


def test_non_shrinking_dual_scale_inpaint_masks():
    # Thin 28px horizontal text stroke on 768x768 must retain 1.0 in latent grid AND 255 in pixel core
    m = Image.new("L", (768, 768), 0)
    ImageDraw.Draw(m).rectangle([32, 100, 180, 128], fill=255)
    pixel_mask, latent_grid, _ = _prepare_inpaint_masks(m, 768, 768, mask_feather=8)

    assert latent_grid.shape == (48, 48)
    # Center of painted stroke at (x=100, y=114) -> latent patch (7, 6) must be exact 1.0 (zero decay!)
    assert float(latent_grid[7, 6]) == 1.0
    # Far exterior must stay exact 0.0
    assert float(latent_grid[40, 40]) == 0.0

    pm_arr = np.asarray(pixel_mask)
    assert int(pm_arr[114, 100]) == 255  # painted core stays 100% full replacement
    assert int(pm_arr[700, 700]) == 0    # outside mask stays 0 (zero pixel drift)


def test_intent_adaptive_ref_suppression_and_harmonic_fill():
    assert _infer_ref_suppression_alpha("删掉", 1.0, 0.02) >= 0.9
    assert _infer_ref_suppression_alpha("换成一只可爱的大熊猫", 1.0, 0.04) >= 0.7
    assert 0.4 <= _infer_ref_suppression_alpha("把这座宝塔改成鲜艳的朱红色", 1.0, 0.04) <= 0.5
    assert _infer_ref_suppression_alpha("改成 成都印象", 1.0, 0.02) == 0.0
    assert _infer_ref_suppression_alpha("这些地方文字太不清晰了，要清晰一点", 1.0, 0.03) == 0.0

    # Harmonic border fill must fill a black object on a warm cream paper with warm cream, leaving exterior untouched
    img = Image.new("RGBA", (256, 256), (240, 235, 220, 255))
    ImageDraw.Draw(img).rectangle([96, 96, 160, 160], fill=(10, 10, 10, 255))
    mask = Image.new("L", (256, 256), 0)
    ImageDraw.Draw(mask).rectangle([90, 90, 166, 166], fill=255)

    filled = _harmonic_border_fill(img, mask, alpha=1.0)
    arr = np.asarray(filled.convert("RGB"))
    # Center should now match warm cream surround (>210), not black (10)
    assert arr[128, 128].mean() > 210
    # Far exterior must remain exact original color
    assert tuple(arr[10, 10].tolist()) == (240, 235, 220)


def test_local_roi_crop_planner_and_roi_alpha():
    # Small title mask on 1024x1024 should crop to a compact 512x512 native-1:1 window
    m = Image.new("L", (1024, 1024), 0)
    ImageDraw.Draw(m).rectangle([16, 94, 215, 179], fill=255)
    roi = _plan_local_roi_crop(m, 1024, 1024)
    assert roi is not None
    x0, y0, cw, ch = roi
    assert cw == 512 and ch == 512
    assert x0 <= 16 and x0 + cw >= 215 and y0 <= 94 and y0 + ch >= 179

    # Large mask covering >65% of canvas must NOT crop (falls back to full canvas)
    big = Image.new("L", (1024, 1024), 0)
    ImageDraw.Draw(big).rectangle([50, 50, 960, 960], fill=255)
    assert _plan_local_roi_crop(big, 1024, 1024) is None

    # Already-small 512x512 canvas must NOT crop
    small = Image.new("L", (512, 512), 0)
    ImageDraw.Draw(small).rectangle([20, 20, 100, 100], fill=255)
    assert _plan_local_roi_crop(small, 512, 512) is None

    # ROI crop text replacement should suppress old text copy-head, while clarity keeps 0.0
    assert _infer_ref_suppression_alpha("改成 成都印象", 1.0, 0.07, is_roi_crop=True) == 1.0
    assert _infer_ref_suppression_alpha("这些文字变清晰一点", 1.0, 0.07, is_roi_crop=True) == 0.0
    assert 0.4 <= _infer_ref_suppression_alpha("把这座宝塔改成朱红色", 1.0, 0.07, is_roi_crop=True) <= 0.5

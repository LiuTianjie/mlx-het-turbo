"""Unit tests for MiniMax-H3 Zero-Swap Heterogeneous Audio-Video Engine."""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import numpy as np

from mlx_het_turbo.core.video_het import convrot_hadamard_matrix
from mlx_het_turbo.optimizations.minimax_h3_het import (
    _anti_aliased_snake_mlx,
    _apply_h3_partial_split_half_rope,
    _eval_pdd_head,
    _h3_pack_audio,
    _h3_patchify_video,
    _h3_unpack_audio,
    _h3_unpatchify_video,
    _kaiser_sinc_filter1d_np,
    build_h3_t2va_layout,
    pdd_grid,
    read_convrot_linear_f32,
    time_shift_sigma,
)
from mlx_het_turbo.core.video_het import NVMeShardWindowReader


def test_h3_patchify_and_audio_pack_roundtrip() -> None:
    rng = np.random.default_rng(7)
    v = mx.array(rng.standard_normal((1, 24, 5, 16, 16)).astype(np.float32))
    rows = _h3_patchify_video(v)
    assert tuple(rows.shape) == (5 * 8 * 8, 96)
    v_rec = _h3_unpatchify_video(rows, 5, 8, 8, 24)
    mx.eval(v_rec)
    assert np.max(np.abs(np.array(v) - np.array(v_rec))) < 1e-6

    a = mx.array(rng.standard_normal((1, 32, 2, 160)).astype(np.float32))
    a_rows = _h3_pack_audio(a)
    assert tuple(a_rows.shape) == (320, 32)
    a_rec = _h3_unpack_audio(a_rows, ch=2)
    mx.eval(a_rec)
    assert np.max(np.abs(np.array(a) - np.array(a_rec))) < 1e-6


def test_h3_t2va_layout_and_partial_split_half_rope() -> None:
    layout = build_h3_t2va_layout(text_len=12, latent_t=20, latent_h=32, latent_w=32, audio_t=160)
    assert layout["text_seg"] == (0, 12)
    assert layout["audio_seg"] == (12, 332)
    assert layout["video_seg"] == (332, 332 + 20 * 16 * 16)
    assert layout["seq_len"] == 332 + 5120
    assert layout["position_ids"].shape == (layout["seq_len"], 3)

    # Verify partial split-half RoPE preserves vector norm & leaves trailing unrotated dims untouched
    rng = np.random.default_rng(19)
    x = mx.array(rng.standard_normal((1, 4, 32, 128)).astype(np.float32))
    ang = rng.standard_normal((1, 1, 32, 48)).astype(np.float32)
    cos_f = mx.array(np.cos(ang))
    sin_f = mx.array(np.sin(ang))
    y = _apply_h3_partial_split_half_rope(x, cos_f, sin_f)
    mx.eval(y)
    xn, yn = np.array(x), np.array(y)
    # Trailing dims 96:128 untouched
    assert np.max(np.abs(xn[..., 96:] - yn[..., 96:])) < 1e-6
    # Rotated 0:96 norm preserved
    assert np.max(np.abs(np.linalg.norm(xn[..., :96], axis=-1) - np.linalg.norm(yn[..., :96], axis=-1))) < 1e-4


def test_h3_convrot_int8_safetensors_derotate_roundtrip(tmp_path: Path) -> None:
    """Verify `read_convrot_linear_f32` parses `comfy_quant` JSON and inverts Hadamard ConvRot exactly."""
    import json

    rng = np.random.default_rng(123)
    w_orig = (rng.standard_normal((64, 128)) * 0.2).astype(np.float32)
    h64 = convrot_hadamard_matrix(64)
    # Forward ConvRot rotates W -> W @ H^T (= W @ H since H is symmetric orthogonal!)
    w_rot = (w_orig.reshape(-1, 64) @ h64).reshape(64, 128)
    row_scale = np.maximum(np.max(np.abs(w_rot), axis=1, keepdims=True) / 127.0, 1e-6).astype(np.float32)
    w_i8 = np.clip(np.round(w_rot / row_scale), -127, 127).astype(np.int8)

    q_json = json.dumps({"format": "int8", "convrot": True, "convrot_groupsize": 64}).encode("utf-8")
    sf_path = tmp_path / "convrot_test.safetensors"
    mx.save_safetensors(str(sf_path), {
        "blocks.0.mlp.fc1.weight": mx.array(w_i8),
        "blocks.0.mlp.fc1.weight_scale": mx.array(row_scale[:, 0]),
        "blocks.0.mlp.fc1.comfy_quant": mx.array(np.frombuffer(q_json, dtype=np.uint8)),
    })

    with NVMeShardWindowReader(sf_path, nocache=False) as r:
        w_rec, b_rec = read_convrot_linear_f32(r, "blocks.0.mlp.fc1")
        mx.eval(w_rec)
        assert b_rec is None
        w_rec_np = np.array(w_rec)
        cos = float(np.dot(w_orig.ravel(), w_rec_np.ravel()) / (np.linalg.norm(w_orig) * np.linalg.norm(w_rec_np)))
        assert cos > 0.9995, f"ConvRot INT8 derotate cos too low: {cos}"


def test_h3_pdd_grid_and_head_and_audio_activation() -> None:
    gv = pdd_grid(4, 12.0)
    ga = pdd_grid(4, 3.0)
    assert len(gv) == 5 and gv[0] == 1.0 and gv[-1] == 0.0
    assert abs(time_shift_sigma(gv[2], 12.0, 3.0) - ga[2]) < 1e-6

    rng = np.random.default_rng(55)
    w = mx.array(rng.standard_normal((4 * 16, 32)).astype(np.float32))
    b = mx.array(rng.standard_normal((4 * 16,)).astype(np.float32))
    h = mx.array(rng.standard_normal((10, 32)).astype(np.float32))
    # Step 0->1 uses base head rows[0] directly
    y0 = _eval_pdd_head(w, b, h, gv, 0, 1)
    y0_ref = h @ w[:16].T + b[:16]
    # Step 1->2 uses rows[0] + rows[1]
    y1 = _eval_pdd_head(w, b, h, gv, 1, 2)
    y1_ref = h @ (w[:16] + w[16:32]).T + (b[:16] + b[16:32])
    mx.eval(y0, y0_ref, y1, y1_ref)
    assert np.max(np.abs(np.array(y0) - np.array(y0_ref))) < 1e-5
    assert np.max(np.abs(np.array(y1) - np.array(y1_ref))) < 1e-5

    # Anti-aliased SnakeBeta shape preservation
    f = mx.array(_kaiser_sinc_filter1d_np(0.25, 0.3, 12)[None, :, None])
    x_aud = mx.array(rng.standard_normal((2, 40, 16)).astype(np.float32))
    la = mx.zeros((16,), dtype=mx.float32)
    lb = mx.zeros((16,), dtype=mx.float32)
    y_aud = _anti_aliased_snake_mlx(x_aud, la, lb, f, f)
    mx.eval(y_aud)
    assert tuple(y_aud.shape) == (2, 40, 16)


def test_h3_lora_ab_merge_and_vae_tiling_math(tmp_path: Path) -> None:
    """Verify `.lora_A/.lora_B` ComfyUI LoRA merging, 768p shift detection, and exact VAE tiling/frame math."""
    from mlx_het_turbo.optimizations.minimax_h3_het import (
        MiniMaxH3VideoVAEDecoder,
        MiniMaxH3WeightLoader,
        _default_video_shift_for_lora,
    )

    # 1. 768p Turbo LoRA uses video shift 6.0; base/544p uses 12.0
    assert _default_video_shift_for_lora(Path("minimax_h3_fl2v_turbo_8step_v1.2_768p_comfyui_bf16.safetensors")) == 6.0
    assert _default_video_shift_for_lora(Path("minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors")) == 12.0
    assert _default_video_shift_for_lora(None) == 12.0

    # 2. Exact .lora_A / .lora_B merge math
    rng = np.random.default_rng(99)
    w_base = rng.standard_normal((32, 64)).astype(np.float32)
    la = rng.standard_normal((8, 64)).astype(np.float32)
    lb = rng.standard_normal((32, 8)).astype(np.float32)
    base_p = tmp_path / "base.safetensors"
    lora_p = tmp_path / "lora.safetensors"
    mx.save_safetensors(str(base_p), {"blocks.0.attn.out_proj.weight": mx.array(w_base)})
    mx.save_safetensors(str(lora_p), {
        "diffusion_model.blocks.0.attn.out_proj.lora_A.weight": mx.array(la),
        "diffusion_model.blocks.0.attn.out_proj.lora_B.weight": mx.array(lb),
        "diffusion_model.blocks.0.attn.out_proj.alpha": mx.array(16.0, dtype=mx.float32),
    })
    with MiniMaxH3WeightLoader(base_p, lora_p, lora_strength=0.5, nocache=False) as ld:
        w_m, _ = ld.get_merged_weight_and_bias("blocks.0.attn.out_proj", dtype=mx.float32)
        mx.eval(w_m)
        # scale = (16 / 8) * 0.5 = 1.0
        w_ref = w_base + (lb @ la)
        assert np.max(np.abs(np.array(w_m) - w_ref)) < 1e-4

    # 3. Exact VAE temporal frame plan & spatial linear blend
    dec = MiniMaxH3VideoVAEDecoder(tmp_path / "dummy_vae.safetensors")
    # latent_t=22 -> pseudo=25 -> pad=0, num_chunks=4 -> exact 73 frames!
    assert dec._decode_temporal_frame_plan(22, 4, 0) == 73
    # latent_t=37 -> pseudo=40 -> pad=0, num_chunks=7 -> exact 124 frames!
    assert dec._decode_temporal_frame_plan(37, 7, 0) == 124
    # Constant field stays constant under linear tile blending
    a = np.ones((1, 3, 2, 128, 256), dtype=np.float32) * 0.75
    b = np.ones((1, 3, 2, 128, 256), dtype=np.float32) * 0.75
    blended = dec._linear_blend(a, b, 64, axis=-1)
    assert blended.shape == b.shape
    assert np.max(np.abs(blended - 0.75)) < 1e-6


def test_h3_sol_vae_geometry_and_fused_qknorm_rope() -> None:
    """Verify Sol-H3-VAE NonCausalViT3DDecoder geometry bijection and compiled BF16 QK-Norm+RoPE parity."""
    from mlx_het_turbo.optimizations.minimax_h3_het import (
        MiniMaxH3VideoVAEDecoder,
        _fused_qknorm_rope_h3,
    )

    # 1. Sol-H3-VAE geometry: latent_t=22, lh=34, lw=60 (960x544, 73f)
    geo = MiniMaxH3VideoVAEDecoder._build_sol_geometry(22, 34, 60)
    total_rows = geo["total_rows"]
    # 5 blocks (5+5+5+5+2 = 22 latents) * 5 global tokens = 25 global rows
    assert total_rows == 22 * 34 * 60 + 5 * 5
    assert len(geo["rows"]) == 5
    # Verify both shifts cover EVERY single row exactly once (exact bijection!)
    for sh in geo["shifts"]:
        inv_perm = np.array(sh["inv_perm"])
        assert inv_perm.shape == (total_rows,)
        assert np.array_equal(np.sort(inv_perm), np.arange(total_rows, dtype=np.int32))
        # Verify global rows have zero rotation (cos=1, sin=0)
        cos_np = np.array(sh["cos"])[0, 0]
        sin_np = np.array(sh["sin"])[0, 0]
        glob_np = np.array(geo["glob"])
        assert np.max(np.abs(cos_np[glob_np] - 1.0)) < 1e-3
        assert np.max(np.abs(sin_np[glob_np])) < 1e-3

    # 2. Compiled BF16 _fused_qknorm_rope_h3 matches FP32 reference
    rng = np.random.default_rng(77)
    s, h, dh = 64, 4, 128
    qkv = mx.array((rng.standard_normal((s, h * 3 * dh)) * 0.5).astype(np.float32)).astype(mx.bfloat16)
    qw = mx.array((1.0 + 0.1 * rng.standard_normal((dh,))).astype(np.float32)).astype(mx.bfloat16)
    kw = mx.array((1.0 + 0.1 * rng.standard_normal((dh,))).astype(np.float32)).astype(mx.bfloat16)
    ang = rng.standard_normal((1, 1, s, 48)).astype(np.float32)
    cf_f32 = mx.array(np.cos(ang))
    sf_f32 = mx.array(np.sin(ang))
    cf_bf16 = cf_f32.astype(mx.bfloat16)
    sf_bf16 = sf_f32.astype(mx.bfloat16)

    q_f, k_f, v_f = _fused_qknorm_rope_h3(qkv, qw, kw, cf_bf16, sf_bf16)
    q_r, k_r, v_r = mx.split(qkv, 3, axis=-1)
    q_r = _apply_h3_partial_split_half_rope(mx.fast.rms_norm(q_r.reshape(s, h, dh), qw, 1e-5).transpose(1, 0, 2)[None], cf_f32, sf_f32)
    k_r = _apply_h3_partial_split_half_rope(mx.fast.rms_norm(k_r.reshape(s, h, dh), kw, 1e-5).transpose(1, 0, 2)[None], cf_f32, sf_f32)
    mx.eval(q_f, k_f, v_f, q_r, k_r, v_r)
    qf_np, qr_np = np.array(q_f.astype(mx.float32)).ravel(), np.array(q_r.astype(mx.float32)).ravel()
    kf_np, kr_np = np.array(k_f.astype(mx.float32)).ravel(), np.array(k_r.astype(mx.float32)).ravel()
    cos_q = float(np.dot(qf_np, qr_np) / (np.linalg.norm(qf_np) * np.linalg.norm(qr_np)))
    cos_k = float(np.dot(kf_np, kr_np) / (np.linalg.norm(kf_np) * np.linalg.norm(kr_np)))
    assert cos_q > 0.9999 and cos_k > 0.9999, f"Fused QKNorm+RoPE parity mismatch: q={cos_q}, k={cos_k}"


def test_minimax_h3_adapter_registration_and_helpers() -> None:
    """Verify MiniMaxH3TurboAdapter registration, frame-to-latent alignment, and prompt composition."""
    from mlx_het_turbo.adapters import ADAPTER_REGISTRY, MODEL_SPECS
    from mlx_het_turbo.adapters.minimax_h3_turbo import (
        align_h3_frames_to_latent_t,
        compose_minimax_h3_prompt,
    )

    assert "minimax-h3-turbo" in ADAPTER_REGISTRY
    specs_by_id = {s.id: s for s in MODEL_SPECS}
    assert "minimax-h3-turbo" in specs_by_id
    spec = specs_by_id["minimax-h3-turbo"]
    assert spec.modality == "video"
    assert spec.default_fps == 24
    assert spec.default_num_frames == 73
    assert len(spec.supported_durations) == 3
    assert {p.id for p in spec.presets} >= {"fast", "exact"}

    # Frame alignment -> exact MiniMax-H3 `17*n + 5` rule -> (snapped_frames, latent_t)
    assert align_h3_frames_to_latent_t(56) == (56, 17)
    assert align_h3_frames_to_latent_t(73) == (73, 22)
    assert align_h3_frames_to_latent_t(124) == (124, 37)

    # Prompt composition with optional 32 kHz audio soundscape & passthrough for pre-formatted prompts
    auto_p = compose_minimax_h3_prompt("Kyoto alley in rain", None)
    assert "integrated_multimodal_description:" in auto_p
    assert "overall_soundscape:" in auto_p
    composed = compose_minimax_h3_prompt("Kyoto alley in rain", "Gentle rain and temple bell")
    assert "Kyoto alley in rain" in composed
    assert "Gentle rain and temple bell" in composed
    assert compose_minimax_h3_prompt(composed, "ignored") == composed

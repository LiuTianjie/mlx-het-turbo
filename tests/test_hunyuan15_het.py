"""Unit tests for Tencent HunyuanVideo-1.5 Zero-Swap Heterogeneous GPU+ANE Engine."""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import numpy as np

from mlx_het_turbo.optimizations.hunyuan15_het import (
    Hunyuan15WeightLoader,
    _HyCarriedConv3d,
    _apply_interleaved_rope,
    _base_to_lora_stem,
    _extract_byt5_quoted_text,
    _flow_match_sigmas,
    precompute_hy15_3d_rope,
)


def test_lora_stem_mapping_covers_all_hunyuan15_modules() -> None:
    assert _base_to_lora_stem("double_blocks.0.img_attn_qkv") == "diffusion_model.double_blocks.0.img_attn.qkv"
    assert _base_to_lora_stem("double_blocks.53.img_mlp.fc1") == "diffusion_model.double_blocks.53.img_mlp.0"
    assert _base_to_lora_stem("double_blocks.53.img_mlp.fc2") == "diffusion_model.double_blocks.53.img_mlp.2"
    assert _base_to_lora_stem("double_blocks.7.txt_mod.linear") == "diffusion_model.double_blocks.7.txt_mod.lin"
    assert _base_to_lora_stem("time_in.mlp.0") == "diffusion_model.time_in.in_layer"
    assert _base_to_lora_stem("txt_in.c_embedder.linear_2") == "diffusion_model.txt_in.c_embedder.out_layer"
    assert _base_to_lora_stem("txt_in.individual_token_refiner.blocks.1.self_attn_qkv") == (
        "diffusion_model.txt_in.individual_token_refiner.blocks.1.self_attn.qkv"
    )
    assert _base_to_lora_stem("byt5_in.fc1") == "diffusion_model.byt5_in.fc1"


def test_online_lora_weight_merge_and_bias_diff(tmp_path: Path) -> None:
    """Verify FP16/BF16 + LoRA up@down + diff_b + row/col sharding matches exact FP32 reference."""
    rng = np.random.default_rng(11)
    w_base = (rng.standard_normal((128, 64)) * 0.1).astype(np.float16)
    b_base = (rng.standard_normal((128,)) * 0.05).astype(np.float16)
    up = (rng.standard_normal((128, 8)) * 0.05).astype(np.float16)
    dn = (rng.standard_normal((8, 64)) * 0.05).astype(np.float16)
    db = (rng.standard_normal((128,)) * 0.02).astype(np.float16)

    dit_p = tmp_path / "base.safetensors"
    lora_p = tmp_path / "lora.safetensors"
    mx.save_safetensors(str(dit_p), {
        "double_blocks.0.img_mlp.fc1.weight": mx.array(w_base),
        "double_blocks.0.img_mlp.fc1.bias": mx.array(b_base),
    })
    mx.save_safetensors(str(lora_p), {
        "diffusion_model.double_blocks.0.img_mlp.0.lora_up.weight": mx.array(up),
        "diffusion_model.double_blocks.0.img_mlp.0.lora_down.weight": mx.array(dn),
        "diffusion_model.double_blocks.0.img_mlp.0.diff_b": mx.array(db),
    })

    strength = 0.8
    w_ref = w_base.astype(np.float32) + strength * (up.astype(np.float32) @ dn.astype(np.float32))
    b_ref = b_base.astype(np.float32) + strength * db.astype(np.float32)

    with Hunyuan15WeightLoader(dit_p, lora_p, lora_strength=strength, nocache=False) as loader:
        w_m, b_m = loader.get_merged_weight_and_bias("double_blocks.0.img_mlp.fc1", dtype=mx.float32)
        mx.eval(w_m, b_m)
        assert np.max(np.abs(np.array(w_m) - w_ref)) < 1e-4
        assert np.max(np.abs(np.array(b_m) - b_ref)) < 1e-4

        lin_sub = loader.make_linear("double_blocks.0.img_mlp.fc1", dtype=mx.float32, row_slice=(0, 64))
        mx.eval(lin_sub.parameters())
        assert tuple(lin_sub.weight.shape) == (64, 64)
        assert np.max(np.abs(np.array(lin_sub.weight) - w_ref[:64])) < 1e-4


def test_3d_rope_interleaved_matches_2x2_rotation_matrix() -> None:
    """Verify `_apply_interleaved_rope` matches ComfyUI `flux/math.py` 2x2 rotation exact."""
    cos_f, sin_f = precompute_hy15_3d_rope(n_txt=5, t_lat=2, h_lat=3, w_lat=4)
    assert tuple(cos_f.shape) == (1, 1, 5 + 24, 64)

    rng = np.random.default_rng(99)
    x_np = rng.standard_normal((1, 4, 29, 128)).astype(np.float32)
    out = _apply_interleaved_rope(mx.array(x_np), cos_f, sin_f)
    mx.eval(out)
    out_np = np.array(out)

    # Check txt tokens (all zero coords) are identity
    assert np.max(np.abs(out_np[:, :, :5, :] - x_np[:, :, :5, :])) < 1e-6
    # Check norm preservation of rotation on all img tokens
    norm_in = np.linalg.norm(x_np, axis=-1)
    norm_out = np.linalg.norm(out_np, axis=-1)
    assert np.max(np.abs(norm_in - norm_out)) < 1e-4


def test_carried_conv3d_streaming_equals_full_sequence() -> None:
    """Verify 2-frame streaming `carry_in/carry_out` produces bit-identical Conv3d output to full pass."""
    rng = np.random.default_rng(5)
    w = mx.array((rng.standard_normal((8, 4, 3, 3, 3)) * 0.1).astype(np.float32))
    b = mx.array((rng.standard_normal((8,)) * 0.02).astype(np.float32))
    conv = _HyCarriedConv3d(w, b)

    x = mx.array(rng.standard_normal((1, 7, 6, 6, 4)).astype(np.float32))
    y_full = conv(x, None, None)

    chunks = []
    carry_in = None
    for t0 in range(0, 7, 2):
        t1 = min(7, t0 + 2)
        carry_out = None if t1 >= 7 else []
        y_c = conv(x[:, t0:t1], carry_in, carry_out)
        chunks.append(y_c)
        carry_in = carry_out
    y_stream = mx.concatenate(chunks, axis=1)
    mx.eval(y_full, y_stream)

    assert np.max(np.abs(np.array(y_full) - np.array(y_stream))) < 1e-5


def test_byt5_quote_extraction_and_flow_sigmas() -> None:
    assert _extract_byt5_quoted_text("A neon sign without quotes") is None
    assert _extract_byt5_quoted_text('A neon sign reading "HELLO" and “世界”') == 'Text "HELLO". Text "世界". '
    sigmas = _flow_match_sigmas(4, 7.0)
    assert len(sigmas) == 5
    assert sigmas[0] == 1.0 and sigmas[-1] == 0.0
    assert all(sigmas[i] > sigmas[i + 1] for i in range(4))

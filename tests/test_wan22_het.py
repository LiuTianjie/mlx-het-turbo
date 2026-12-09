"""Unit tests for Wan2.2-TI2V-5B Zero-Swap Heterogeneous GPU+ANE Engine."""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from mlx_het_turbo.core.video_het import (
    ChannelShardedVideoFFN,
    HeadShardedVideoQKV,
    compile_video_ffn_shard_mlc,
    compile_video_qkv_shard_mlc,
)
from mlx_het_turbo.core import HetANEPool
from mlx_het_turbo.optimizations.wan22_het import (
    FlashUMT5Encoder,
    _concat_qkv_gpu_shard,
    _slice_linear_cols,
    _slice_linear_rows,
)


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))


def test_flash_umt5_exact_parity_with_reference_t5(tmp_path: Path) -> None:
    """Verify 0-bit padding stripping + NVMe direct pread matches reference T5Encoder exactly."""
    from mlx_video.models.wan_2.text_encoder import T5Encoder

    mx.random.seed(123)
    vocab, dim, dim_ffn, heads, layers, buckets = 128, 64, 128, 4, 2, 16
    ref = T5Encoder(
        vocab_size=vocab,
        dim=dim,
        dim_attn=dim,
        dim_ffn=dim_ffn,
        num_heads=heads,
        num_layers=layers,
        num_buckets=buckets,
        shared_pos=False,
    )
    mx.eval(ref.parameters())

    # Flatten parameters to safetensors on disk
    flat: dict[str, mx.array] = {}
    def _walk(prefix: str, tree: object) -> None:
        if isinstance(tree, dict):
            for k, v in tree.items():
                _walk(f"{prefix}.{k}" if prefix else str(k), v)
        elif isinstance(tree, list):
            for idx, v in enumerate(tree):
                _walk(f"{prefix}.{idx}", v)
        elif isinstance(tree, mx.array):
            flat[prefix] = tree.astype(mx.float32)

    _walk("", ref.parameters())
    t5_path = tmp_path / "t5_tiny.safetensors"
    mx.save_safetensors(str(t5_path), flat)

    valid_ids = [5, 19, 42, 7, 11, 1]
    padded_ids = valid_ids + [0] * 10
    mask = [1] * len(valid_ids) + [0] * 10

    ref_out = ref(mx.array([padded_ids], dtype=mx.int32), mask=mx.array([mask], dtype=mx.int32))
    mx.eval(ref_out)
    ref_valid = np.array(ref_out[0, : len(valid_ids)], dtype=np.float32)

    class _DummyTok:
        def __call__(self, text: str, **kwargs):
            return {
                "input_ids": np.array([padded_ids], dtype=np.int32),
                "attention_mask": np.array([mask], dtype=np.int32),
            }

    flash_f32 = FlashUMT5Encoder(
        t5_path,
        _DummyTok(),
        num_layers=layers,
        num_heads=heads,
        dim=dim,
        num_buckets=buckets,
        text_len=16,
        window_layers=1,
        compute_dtype=mx.float32,
        nocache=False,
    )
    out_f32 = flash_f32("hello world")
    mx.eval(out_f32)
    got_f32 = np.array(out_f32, dtype=np.float32)

    assert got_f32.shape == ref_valid.shape
    max_diff = float(np.max(np.abs(got_f32 - ref_valid)))
    assert max_diff < 1e-4, f"FlashUMT5 FP32 mismatch: max_diff={max_diff}"

    # Verify LRU cache hit returns identical object
    out_cached = flash_f32("hello world")
    assert out_cached is out_f32

    # Verify BF16 mode stays cos > 0.999
    flash_bf16 = FlashUMT5Encoder(
        t5_path,
        _DummyTok(),
        num_layers=layers,
        num_heads=heads,
        dim=dim,
        num_buckets=buckets,
        text_len=16,
        window_layers=1,
        compute_dtype=mx.bfloat16,
        nocache=False,
    )
    out_bf16 = flash_bf16("hello world")
    mx.eval(out_bf16)
    assert _cos(np.array(out_bf16.astype(mx.float32)), ref_valid) > 0.999


def test_q8_and_bf16_linear_sharding_helpers() -> None:
    """Verify row/col slicing and fused QKV GPU shard match full QuantizedLinear exactly."""
    mx.random.seed(7)
    c_in, c_hid = 256, 512
    c_gpu = 192  # multiple of group_size=64

    fc1 = nn.Linear(c_in, c_hid, bias=True)
    fc2 = nn.Linear(c_hid, c_in, bias=True)
    mx.eval(fc1.parameters(), fc2.parameters())

    q_fc1 = nn.QuantizedLinear.from_linear(fc1, group_size=64, bits=8)
    q_fc2 = nn.QuantizedLinear.from_linear(fc2, group_size=64, bits=8)
    mx.eval(q_fc1.parameters(), q_fc2.parameters())

    x = mx.random.normal((2, 32, c_in)).astype(mx.bfloat16)
    y_ref = q_fc2(nn.gelu_approx(q_fc1(x)))

    # Split into GPU [0:c_gpu] and second shard [c_gpu:c_hid] (bias on first shard only!)
    g1 = _slice_linear_rows(q_fc1, 0, c_gpu, to_bf16=False)
    g2 = _slice_linear_cols(q_fc2, 0, c_gpu, to_bf16=False, keep_bias=True)
    a1 = _slice_linear_rows(q_fc1, c_gpu, c_hid, to_bf16=True)
    a2 = _slice_linear_cols(q_fc2, c_gpu, c_hid, to_bf16=True, keep_bias=False)

    y_split = g2(nn.gelu_approx(g1(x))) + a2(nn.gelu_approx(a1(x)))
    mx.eval(y_ref, y_split)
    assert _cos(np.array(y_ref.astype(mx.float32)), np.array(y_split.astype(mx.float32))) > 0.9999


def test_cfg_batch2_channel_sharded_ffn_and_qkv(tmp_path: Path) -> None:
    """Verify real CoreML ANE ChannelShardedVideoFFN + HeadShardedVideoQKV with B=2 CFG batching."""
    rng = np.random.default_rng(42)
    c_in, c_hid = 256, 512
    c_gpu, c_ane = 192, 320
    tile_size = 64

    w_up = (rng.standard_normal((c_hid, c_in)) * 0.05).astype(np.float16)
    b_up = (rng.standard_normal((c_hid,)) * 0.02).astype(np.float16)
    w_dn = (rng.standard_normal((c_in, c_hid)) * 0.05).astype(np.float16)
    b_dn = (rng.standard_normal((c_in,)) * 0.02).astype(np.float16)

    ffn_mlc = tmp_path / "ffn_00.mlmodelc"
    compile_video_ffn_shard_mlc(
        ffn_type="gelu_tanh",
        w_up_oihw=np.ascontiguousarray(w_up[c_gpu:, :, None, None]),
        w_down_oihw=np.ascontiguousarray(w_dn[:, c_gpu:, None, None]),
        b_up=np.ascontiguousarray(b_up[c_gpu:]),
        c_in=c_in,
        c_ane_hid=c_ane,
        mlc_path=ffn_mlc,
        tmp_stem=tmp_path / "tmp_ffn",
        tile_size=tile_size,
        n_chunks=1,
        headroom=4.0,
    )

    c_qkv = 3 * c_in
    c_gpu_qkv = 256
    c_ane_qkv = c_qkv - c_gpu_qkv
    w_qkv = (rng.standard_normal((c_qkv, c_in)) * 0.05).astype(np.float16)
    b_qkv = (rng.standard_normal((c_qkv,)) * 0.02).astype(np.float16)
    qkv_mlc = tmp_path / "qkv_00.mlmodelc"
    compile_video_qkv_shard_mlc(
        w_qkv_oihw=np.ascontiguousarray(w_qkv[c_gpu_qkv:, :, None, None]),
        b_qkv=np.ascontiguousarray(b_qkv[c_gpu_qkv:]),
        c_in=c_in,
        c_ane_out=c_ane_qkv,
        mlc_path=qkv_mlc,
        tmp_stem=tmp_path / "tmp_qkv",
        tile_size=tile_size,
    )

    # Batch B=2 (CFG cond + uncond) with non-multiple sequence length S=90 -> 180 total tokens (3 tiles)
    x_np = (rng.standard_normal((2, 90, c_in)) * 0.4).astype(np.float16)
    x_mx = mx.array(x_np)

    # Exact FP32 reference
    x_f32 = x_np.astype(np.float32)
    h_ref = x_f32 @ w_up.astype(np.float32).T + b_up.astype(np.float32)
    gelu_ref = 0.5 * h_ref * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (h_ref + 0.044715 * (h_ref**3))))
    y_ffn_ref = gelu_ref @ w_dn.astype(np.float32).T + b_dn.astype(np.float32)
    y_qkv_ref = x_f32 @ w_qkv.astype(np.float32).T + b_qkv.astype(np.float32)

    gpu_up = nn.Linear(c_in, c_gpu, bias=True)
    gpu_up.weight = mx.array(w_up[:c_gpu])
    gpu_up.bias = mx.array(b_up[:c_gpu])
    gpu_dn = nn.Linear(c_gpu, c_in, bias=True)
    gpu_dn.weight = mx.array(w_dn[:, :c_gpu])
    gpu_dn.bias = mx.array(b_dn)

    gpu_qkv = nn.Linear(c_in, c_gpu_qkv, bias=True)
    gpu_qkv.weight = mx.array(w_qkv[:c_gpu_qkv])
    gpu_qkv.bias = mx.array(b_qkv[:c_gpu_qkv])

    with HetANEPool(num_layers=1, c_in=c_in, c_out=c_in, window_size=1) as ffn_pool, \
         HetANEPool(num_layers=1, c_in=c_in, c_out=c_ane_qkv, window_size=1) as qkv_pool:
        ffn_pool.register_layer(0, ffn_mlc)
        qkv_pool.register_layer(0, qkv_mlc)

        het_ffn = ChannelShardedVideoFFN(
            ffn_type="gelu_tanh",
            gpu_up=gpu_up,
            gpu_down=gpu_dn,
            ane_pool=ffn_pool,
            layer_idx=0,
            tile_size=tile_size,
            output_scale=4.0,
        )
        het_qkv = HeadShardedVideoQKV(
            gpu_qkv=gpu_qkv,
            ane_pool=qkv_pool,
            layer_idx=0,
            tile_size=tile_size,
        )

        y_ffn = het_ffn(x_mx, slide_after=True)
        y_qkv = het_qkv(x_mx, slide_after=True)
        mx.eval(y_ffn, y_qkv)

    assert tuple(y_ffn.shape) == (2, 90, c_in)
    assert tuple(y_qkv.shape) == (2, 90, c_qkv)
    assert _cos(np.array(y_ffn, dtype=np.float32), y_ffn_ref) > 0.999
    assert _cos(np.array(y_qkv, dtype=np.float32), y_qkv_ref) > 0.999

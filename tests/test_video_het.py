"""Unit & live Apple Silicon parity tests for `mlx_het_turbo.core.video_het`."""

from __future__ import annotations

import json
import math
from pathlib import Path
import shutil

import mlx.core as mx
import numpy as np
from mlx import nn

from mlx_het_turbo.core.chip import parse_chip_profile
from mlx_het_turbo.core.runtime import HetANEPool
from mlx_het_turbo.core.video_het import (
    HUNYUAN_VIDEO_15_SPEC,
    LTX25_VIDEO_SPEC,
    MINIMAX_H3_SPEC,
    VIDEO_ARCH_REGISTRY,
    WAN22_TI2V_5B_SPEC,
    ChannelShardedVideoFFN,
    HeadShardedVideoQKV,
    NVMeShardWindowReader,
    choose_power_of_two_scale,
    compile_video_ffn_shard_mlc,
    compile_video_qkv_shard_mlc,
    convrot_derotate_weight,
    convrot_hadamard_matrix,
    decode_3d_vae_temporal_tiled,
    load_video_ane_manifest,
    pre_tile_video_input,
    select_video_het_policy,
    video_sdpa,
    write_video_ane_manifest,
)


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    d = float(np.linalg.norm(af) * np.linalg.norm(bf))
    return 1.0 if d < 1e-12 else float(np.dot(af, bf) / d)


def test_video_arch_token_counts_and_policies():
    # Exact token math verified against Wan2.2 / MiniMax-H3 / LTX-2.5 specs
    assert WAN22_TI2V_5B_SPEC.latent_tokens(832, 480, 81) == 8190
    assert WAN22_TI2V_5B_SPEC.latent_tokens(832, 480, 49) == 5070
    assert MINIMAX_H3_SPEC.latent_tokens(512, 512, 97) == 6400
    assert MINIMAX_H3_SPEC.latent_tokens(384, 384, 97) == 3600
    assert LTX25_VIDEO_SPEC.latent_tokens(768, 512, 121) == 6144
    assert set(VIDEO_ARCH_REGISTRY.keys()) >= {"minimax-h3", "wan22-ti2v-5b", "hunyuanvideo-1.5", "ltx-2.5"}

    m4_16 = parse_chip_profile("Apple M4", "applegpu_g16g", 16 * 1024**3)
    m3_max_36 = parse_chip_profile("Apple M3 Max", "applegpu_g15s", 36 * 1024**3)
    m5_air_16 = parse_chip_profile("Apple M5", "applegpu_g17g", 16 * 1024**3)

    # Wan2.2-TI2V-5B on 16 GB M4: Q8 GPU shard + full 30-layer resident ANE + NVMe text streaming
    p_wan_m4 = select_video_het_policy(WAN22_TI2V_5B_SPEC, chip=m4_16, calibrated=None)
    assert p_wan_m4.use_bf16_gpu is False
    assert p_wan_m4.c_ane_ffn + p_wan_m4.c_gpu_ffn == WAN22_TI2V_5B_SPEC.ffn_dim
    assert p_wan_m4.c_ane_qkv + p_wan_m4.c_gpu_qkv == WAN22_TI2V_5B_SPEC.qkv_dim
    assert p_wan_m4.c_ane_ffn >= 10240  # ANE dominates base M4
    assert p_wan_m4.ane_window_size == 30  # Fits 100% resident on 16 GB!
    assert p_wan_m4.stream_text_encoder_from_ssd is True
    assert p_wan_m4.stream_dit_gpu_from_ssd is False

    # HunyuanVideo-1.5 on 16 GB M4: 54L ANE cache (~1.7 GB) stays 100% resident!
    p_hy_m4 = select_video_het_policy(HUNYUAN_VIDEO_15_SPEC, chip=m4_16, calibrated=None)
    assert p_hy_m4.ane_window_size == 54
    assert p_hy_m4.c_ane_ffn + p_hy_m4.c_gpu_ffn == HUNYUAN_VIDEO_15_SPEC.ffn_dim

    # MiniMax-H3 on 16 GB M4: ring rotation (win=2) + SSD streaming of GPU shard if needed
    p_h3_m4 = select_video_het_policy(MINIMAX_H3_SPEC, chip=m4_16, calibrated=None)
    assert p_h3_m4.ane_window_size == 2
    assert p_h3_m4.c_ane_ffn + p_h3_m4.c_gpu_ffn == MINIMAX_H3_SPEC.ffn_dim
    assert p_h3_m4.stream_text_encoder_from_ssd is True

    # MiniMax-H3 on 36 GB M3 Max: zero-swap Q8 GPU shard + win=3 ring rotation (zero SSD DiT streaming!)
    p_h3_m3 = select_video_het_policy(MINIMAX_H3_SPEC, chip=m3_max_36, calibrated=None)
    assert p_h3_m3.c_ane_ffn + p_h3_m3.c_gpu_ffn == MINIMAX_H3_SPEC.ffn_dim
    assert p_h3_m3.ane_window_size == 3
    assert p_h3_m3.stream_dit_gpu_from_ssd is False

    # M5 Air 16 GB picks balanced NAX+ANE ratio
    p_wan_m5 = select_video_het_policy(WAN22_TI2V_5B_SPEC, chip=m5_air_16, calibrated=None)
    assert 0 < p_wan_m5.c_ane_ffn < WAN22_TI2V_5B_SPEC.ffn_dim

    # Future M5 Max 64 GB, M5 Ultra 192 GB & M6 Ultra 256 GB auto-scale to BF16 GPU-NAX + 50L resident Dual-ANE!
    m5_max_64 = parse_chip_profile("Apple M5 Max", "applegpu_g17s", 64 * 1024**3)
    m5_ultra_192 = parse_chip_profile("Apple M5 Ultra", "applegpu_g17d", 192 * 1024**3)
    m6_ultra_256 = parse_chip_profile("Apple M6 Ultra", "applegpu_g18d", 256 * 1024**3)

    p_h3_m5max = select_video_het_policy(MINIMAX_H3_SPEC, chip=m5_max_64, calibrated=None)
    assert p_h3_m5max.use_bf16_gpu is True and p_h3_m5max.ane_window_size == 50 and p_h3_m5max.stream_dit_gpu_from_ssd is False

    p_h3_m5u = select_video_het_policy(MINIMAX_H3_SPEC, chip=m5_ultra_192, calibrated=None)
    assert p_h3_m5u.use_bf16_gpu is True and p_h3_m5u.ane_window_size == 50
    assert p_h3_m5u.dual_ane_stream is True and p_h3_m5u.stream_text_encoder_from_ssd is False

    p_h3_m6u = select_video_het_policy(MINIMAX_H3_SPEC, chip=m6_ultra_256, calibrated=None)
    assert p_h3_m6u.use_bf16_gpu is True and p_h3_m6u.ane_window_size == 50
    assert p_h3_m6u.dual_ane_stream is True and "64c Dual-ANE" in p_h3_m6u.execution_mode

    # Extreme future chip where live-calibrated GPU-NAX > 8x ANE automatically bypasses ANE cleanly
    from mlx_het_turbo.core.tuner import AutoNashProfile, solve_video_nash_ratios

    assert solve_video_nash_ratios(gpu_tflops=200.0, ane_qkv_tflops=20.0, ane_ffn_tflops=20.0) == (0.0, 0.0)
    cal_monster = AutoNashProfile(
        schema_version=2, device_name="Apple M7 Ultra", architecture="applegpu_g19d",
        generation=7, tier="ultra", memory_gb=512.0, ane_format="mlprogram_sram_chunked",
        gpu_bf16_tflops=260.0, gpu_q8_tflops=180.0, ane_qkv_tflops=22.0, ane_ffn_tflops=24.0,
        dual_ane_speedup=1.8, dual_ane_recommended=True,
        bf16_qkv_ane_frac=0.15, bf16_ffn_ane_frac=0.15, q8_qkv_ane_frac=0.15, q8_ffn_ane_frac=0.15,
        enable_512=False, calibrated_at=0, calibration_s=1.0,
        video_bf16_qkv_ane_frac=0.0, video_bf16_ffn_ane_frac=0.0,
        video_q8_qkv_ane_frac=0.0, video_q8_ffn_ane_frac=0.0,
    )
    m7_ultra = parse_chip_profile("Apple M7 Ultra", "applegpu_g19d", 512 * 1024**3)
    p_h3_m7u = select_video_het_policy(MINIMAX_H3_SPEC, chip=m7_ultra, calibrated=cal_monster)
    assert p_h3_m7u.c_ane_ffn == 0 and p_h3_m7u.c_ane_qkv == 0 and "Pure GPU-NAX" in p_h3_m7u.execution_mode


def test_channel_sharded_swiglu_and_gelu_live_ane_parity(tmp_path: Path):
    """Compile real static single-shape .mlmodelc shards and verify exact zero-duplicate parity on live ANE."""
    tile_s = 512  # Compact tile for fast unit test (<3s total)
    c_in = 512
    c_hid = 1024
    c_gpu = 512
    c_ane = 512
    seq_len = 768  # Non-multiple of tile_s -> verifies padding + slicing across 2 homogeneous tiles!

    rng = np.random.default_rng(1234)
    scale = np.float32(1.0 / math.sqrt(c_in))

    # --- 1. SwiGLU with headroom=16.0 (MiniMax-H3 contract) ---
    wg = (rng.standard_normal((c_hid, c_in)).astype(np.float16) * scale)
    wu = (rng.standard_normal((c_hid, c_in)).astype(np.float16) * scale)
    wd = (rng.standard_normal((c_in, c_hid)).astype(np.float16) * np.float32(1.0 / math.sqrt(c_hid)))

    swiglu_mlc = tmp_path / "swiglu_shard.mlmodelc"
    compile_video_ffn_shard_mlc(
        ffn_type="swiglu",
        w_gate_oihw=np.ascontiguousarray(wg[c_gpu:, :, None, None]),
        w_up_oihw=np.ascontiguousarray(wu[c_gpu:, :, None, None]),
        w_down_oihw=np.ascontiguousarray(wd[:, c_gpu:, None, None]),
        c_in=c_in,
        c_ane_hid=c_ane,
        mlc_path=swiglu_mlc,
        tmp_stem=tmp_path / "tmp_swiglu",
        tile_size=tile_s,
        n_chunks=1,
        headroom=16.0,
    )

    gpu_gate = nn.Linear(c_in, c_gpu, bias=False)
    gpu_up = nn.Linear(c_in, c_gpu, bias=False)
    gpu_down = nn.Linear(c_gpu, c_in, bias=False)
    gpu_gate.weight = mx.array(wg[:c_gpu])
    gpu_up.weight = mx.array(wu[:c_gpu])
    gpu_down.weight = mx.array(wd[:, :c_gpu])

    x = mx.array(rng.standard_normal((1, seq_len, c_in)).astype(np.float16) * 0.5)
    y_ref = (nn.silu(x @ mx.array(wg).T) * (x @ mx.array(wu).T)) @ mx.array(wd).T
    mx.eval(x, y_ref)

    with HetANEPool(num_layers=1, c_in=c_in, c_out=c_in, window_size=1) as pool:
        pool.register_layer(0, swiglu_mlc)
        ffn_het = ChannelShardedVideoFFN(
            ffn_type="swiglu",
            gpu_gate=gpu_gate,
            gpu_up=gpu_up,
            gpu_down=gpu_down,
            ane_pool=pool,
            layer_idx=0,
            tile_size=tile_s,
            output_scale=16.0,
        )
        y_het = ffn_het(x, slide_after=False)
        mx.eval(y_het)

    assert tuple(y_het.shape) == (1, seq_len, c_in)
    cos_swi = _cos(np.array(y_het), np.array(y_ref))
    assert cos_swi > 0.999, f"SwiGLU headroom=16 channel-sharded parity too low: cos={cos_swi}"

    # --- 1b. SwiGLU split headroom=256.0 (MiniMax-H3 L30..L49 1M+ outlier spike protection) ---
    # Realistic deep-layer scale (x std ~ 4 -> y_ref std ~ 10-50, well above FP16 subnormal after /256)
    x_deep = (x.astype(mx.float32) * 8.0).astype(mx.bfloat16)
    y_deep_ref = (nn.silu(x_deep.astype(mx.float32) @ mx.array(wg, dtype=mx.float32).T) * (x_deep.astype(mx.float32) @ mx.array(wu, dtype=mx.float32).T)) @ mx.array(wd, dtype=mx.float32).T
    mx.eval(x_deep, y_deep_ref)
    swiglu256_mlc = tmp_path / "swiglu256_shard.mlmodelc"
    compile_video_ffn_shard_mlc(
        ffn_type="swiglu",
        w_gate_oihw=np.ascontiguousarray(wg[c_gpu:, :, None, None]),
        w_up_oihw=np.ascontiguousarray(wu[c_gpu:, :, None, None]),
        w_down_oihw=np.ascontiguousarray(wd[:, c_gpu:, None, None]),
        c_in=c_in,
        c_ane_hid=c_ane,
        mlc_path=swiglu256_mlc,
        tmp_stem=tmp_path / "tmp_swiglu256",
        tile_size=tile_s,
        n_chunks=1,
        headroom=256.0,
    )
    with HetANEPool(num_layers=1, c_in=c_in, c_out=c_in, window_size=1) as pool256:
        pool256.register_layer(0, swiglu256_mlc)
        ffn_het256 = ChannelShardedVideoFFN(
            ffn_type="swiglu",
            gpu_gate=gpu_gate,
            gpu_up=gpu_up,
            gpu_down=gpu_down,
            ane_pool=pool256,
            layer_idx=0,
            tile_size=tile_s,
            output_scale=256.0,
        )
        y_het256 = ffn_het256(x_deep, slide_after=False)
        mx.eval(y_het256)
    cos_swi256 = _cos(np.array(y_het256.astype(mx.float32)), np.array(y_deep_ref))
    assert cos_swi256 > 0.998, f"SwiGLU split headroom=256 parity too low: cos={cos_swi256}"

    # --- 2. GELU-tanh with bias=True (Wan2.2 & HunyuanVideo-1.5 contract: b_down applied ONCE on GPU!) ---
    bu = (rng.standard_normal((c_hid,)).astype(np.float16) * 0.05)
    bd = (rng.standard_normal((c_in,)).astype(np.float16) * 0.05)

    gelu_mlc = tmp_path / "gelu_shard.mlmodelc"
    compile_video_ffn_shard_mlc(
        ffn_type="gelu_tanh",
        w_up_oihw=np.ascontiguousarray(wu[c_gpu:, :, None, None]),
        w_down_oihw=np.ascontiguousarray(wd[:, c_gpu:, None, None]),
        b_up=bu[c_gpu:],
        c_in=c_in,
        c_ane_hid=c_ane,
        mlc_path=gelu_mlc,
        tmp_stem=tmp_path / "tmp_gelu",
        tile_size=tile_s,
        n_chunks=1,
        headroom=1.0,
    )

    g_up_b = nn.Linear(c_in, c_gpu, bias=True)
    g_down_b = nn.Linear(c_gpu, c_in, bias=True)
    g_up_b.weight = mx.array(wu[:c_gpu])
    g_up_b.bias = mx.array(bu[:c_gpu])
    g_down_b.weight = mx.array(wd[:, :c_gpu])
    g_down_b.bias = mx.array(bd)  # Output bias applied ONCE on GPU shard only!

    y_ref_gelu = nn.gelu_approx(x @ mx.array(wu).T + mx.array(bu)) @ mx.array(wd).T + mx.array(bd)
    mx.eval(y_ref_gelu)

    with HetANEPool(num_layers=1, c_in=c_in, c_out=c_in, window_size=1) as pool:
        pool.register_layer(0, gelu_mlc)
        ffn_gelu = ChannelShardedVideoFFN(
            ffn_type="gelu_tanh",
            gpu_up=g_up_b,
            gpu_down=g_down_b,
            ane_pool=pool,
            layer_idx=0,
            tile_size=tile_s,
            output_scale=1.0,
        )
        y_het_gelu = ffn_gelu(x, slide_after=False)
        mx.eval(y_het_gelu)

    cos_gelu = _cos(np.array(y_het_gelu), np.array(y_ref_gelu))
    assert cos_gelu > 0.999, f"GELU-tanh biased channel-sharded parity too low: cos={cos_gelu}"

    # --- 3. Head-Sharded QKV with bias=True ---
    c_qkv = 3 * c_in
    c_qkv_gpu = 768
    c_qkv_ane = c_qkv - c_qkv_gpu
    wqkv = (rng.standard_normal((c_qkv, c_in)).astype(np.float16) * scale)
    bqkv = (rng.standard_normal((c_qkv,)).astype(np.float16) * 0.05)

    qkv_mlc = tmp_path / "qkv_shard.mlmodelc"
    compile_video_qkv_shard_mlc(
        w_qkv_oihw=np.ascontiguousarray(wqkv[c_qkv_gpu:, :, None, None]),
        b_qkv=bqkv[c_qkv_gpu:],
        c_in=c_in,
        c_ane_out=c_qkv_ane,
        mlc_path=qkv_mlc,
        tmp_stem=tmp_path / "tmp_qkv",
        tile_size=tile_s,
    )
    g_qkv = nn.Linear(c_in, c_qkv_gpu, bias=True)
    g_qkv.weight = mx.array(wqkv[:c_qkv_gpu])
    g_qkv.bias = mx.array(bqkv[:c_qkv_gpu])

    y_ref_qkv = x @ mx.array(wqkv).T + mx.array(bqkv)
    mx.eval(y_ref_qkv)

    # Share pre-tiled input across calls
    pre_tiles = pre_tile_video_input(x[0], tile_size=tile_s)
    assert len(pre_tiles) == 2 and tuple(pre_tiles[0].shape) == (c_in, tile_s)

    with HetANEPool(num_layers=1, c_in=c_in, c_out=c_qkv_ane, window_size=1) as qpool:
        qpool.register_layer(0, qkv_mlc)
        qkv_het = HeadShardedVideoQKV(gpu_qkv=g_qkv, ane_pool=qpool, layer_idx=0, tile_size=tile_s)
        y_het_qkv = qkv_het(x, pre_tiled=pre_tiles, slide_after=False)
        mx.eval(y_het_qkv)

    cos_qkv = _cos(np.array(y_het_qkv), np.array(y_ref_qkv))
    assert cos_qkv > 0.999, f"Head-sharded QKV parity too low: cos={cos_qkv}"

    # Manifest round-trip
    pol = select_video_het_policy(WAN22_TI2V_5B_SPEC)
    write_video_ane_manifest(tmp_path, WAN22_TI2V_5B_SPEC, pol)
    mf = load_video_ane_manifest(tmp_path)
    assert mf is not None and mf["arch"]["name"] == "wan22-ti2v-5b"
    shutil.rmtree(swiglu_mlc, ignore_errors=True)
    shutil.rmtree(gelu_mlc, ignore_errors=True)
    shutil.rmtree(qkv_mlc, ignore_errors=True)


def test_video_sdpa_full_and_sparse_head_dims():
    mx.random.seed(99)
    for heads, d in ((8, 96), (8, 128)):
        s = 700  # Deliberately non-multiple of block_size=128
        q = mx.random.normal((1, heads, s, d), dtype=mx.float16) * 0.25
        k = mx.random.normal((1, heads, s, d), dtype=mx.float16) * 0.25
        v = mx.random.normal((1, heads, s, d), dtype=mx.float16) * 0.25
        mx.eval(q, k, v)

        o_full = video_sdpa(q, k, v, mode="full")
        o_win = video_sdpa(q, k, v, mode="temporal_window", block_size=128, window_blocks=2)
        o_topk = video_sdpa(q, k, v, mode="block_topk", block_size=128, top_k_blocks=4, window_blocks=2)
        mx.eval(o_full, o_win, o_topk)

        for o in (o_full, o_win, o_topk):
            assert tuple(o.shape) == (1, heads, s, d)
            arr = np.array(o)
            assert np.isfinite(arr).all()


def test_nvme_shard_window_reader_and_3d_vae_helpers(tmp_path: Path):
    # Test sharded safetensors reader with Q8 + BF16 + drop_prefix
    mx.random.seed(7)
    w_dense = mx.random.normal((64, 128), dtype=mx.bfloat16) * 0.05
    b_dense = mx.random.normal((64,), dtype=mx.bfloat16) * 0.02
    w_f16 = mx.random.normal((64, 128), dtype=mx.float16) * 0.05
    wq, sc, bi = mx.quantize(w_f16, group_size=64, bits=8)
    mx.eval(w_dense, b_dense, wq, sc, bi)

    s0 = tmp_path / "model-00001-of-00002.safetensors"
    s1 = tmp_path / "model-00002-of-00002.safetensors"
    mx.save_safetensors(str(s0), {"layers.0.proj.weight": w_dense, "layers.0.proj.bias": b_dense})
    mx.save_safetensors(str(s1), {"layers.1.proj.weight": wq, "layers.1.proj.scales": sc, "layers.1.proj.biases": bi})
    index = {
        "weight_map": {
            "layers.0.proj.weight": s0.name,
            "layers.0.proj.bias": s0.name,
            "layers.1.proj.weight": s1.name,
            "layers.1.proj.scales": s1.name,
            "layers.1.proj.biases": s1.name,
        }
    }
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")

    x = mx.random.normal((1, 16, 128), dtype=mx.bfloat16)
    mx.eval(x)
    with NVMeShardWindowReader(tmp_path) as reader:
        reader.prefetch_for_key("layers.1.proj.weight")
        y0 = reader.linear(x, "layers.0.proj")
        y0_ref = x @ w_dense.T + b_dense
        mx.eval(y0, y0_ref)
        assert float(mx.max(mx.abs(y0 - y0_ref)).item()) < 1e-2
        reader.drop_prefix("layers.0.")
        assert not any(k.startswith("layers.0.") for k in reader._tensor_cache)

        # Direct pread row-slice reading (zero full-table RAM allocation!)
        rows = reader.get_rows("layers.0.proj.weight", [0, 5, 63])
        mx.eval(rows)
        assert tuple(rows.shape) == (3, 128)
        assert float(mx.max(mx.abs(rows - mx.take(w_dense, mx.array([0, 5, 63]), axis=0))).item()) == 0.0

        y1 = reader.linear(x.astype(mx.float16), "layers.1.proj")
        y1_ref = mx.quantized_matmul(x.astype(mx.float16), wq, sc, bi, transpose=True, group_size=64, bits=8)
        mx.eval(y1, y1_ref)
        assert float(mx.max(mx.abs(y1 - y1_ref)).item()) < 1e-3

    # Verify ConvRot Hadamard H_64 exact orthogonality & involutory derotation (MiniMax-H3)
    h64 = convrot_hadamard_matrix(64)
    eye = h64 @ h64.T
    mx.eval(eye)
    assert float(mx.max(mx.abs(eye - mx.eye(64))).item()) < 1e-5
    w_rot = convrot_derotate_weight(w_dense, group_size=64, out_dtype=mx.float32)
    w_back = convrot_derotate_weight(w_rot, group_size=64, out_dtype=mx.bfloat16)
    mx.eval(w_back)
    assert float(mx.max(mx.abs(w_back.astype(mx.float32) - w_dense.astype(mx.float32))).item()) < 1e-3

    # Test power-of-two FP16 scale equivariance & temporal overlap-blend 3D VAE decoder
    assert choose_power_of_two_scale(345351.0) == 2.0**-5  # Exact Qwen21VAE alpha=1/32!
    assert choose_power_of_two_scale(43000.0) == 2.0**-2   # Keeps 43k * 0.25 = 10,750 < 16,384
    assert choose_power_of_two_scale(10000.0) == 1.0

    lat = mx.ones((1, 20, 8, 8, 3), dtype=mx.float16)
    decoded = decode_3d_vae_temporal_tiled(
        lat,
        decode_chunk_fn=lambda z: mx.repeat(z, 4, axis=1),
        temporal_stride=4,
        chunk_latent_frames=8,
        overlap_latent_frames=2,
    )
    assert tuple(decoded.shape) == (1, 80, 8, 8, 3)
    assert float(mx.max(mx.abs(decoded - 1.0)).item()) < 1e-3

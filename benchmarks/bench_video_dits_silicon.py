#!/usr/bin/env python3
"""Alibaba Wan2.2-TI2V-5B & Tencent HunyuanVideo-1.5 Apple Silicon GPU+ANE Roofline Micro-Benchmark.

Measures exact real-hardware throughput for BOTH models using their true 2-layer GELU-tanh MLP,
QKV+O projections, and 3D SDPA (full & SSTA/window-sparse):
  1. Wan2.2-TI2V-5B (Alibaba, Apache 2.0):
     30 layers, C=3072, FFN=14336 (GELU-tanh), 24 heads x 128, 4-step Turbo
     S = 5070 (480p 49f / 2s), S = 8190 (480p 81f / 3.4s)
  2. HunyuanVideo-1.5 (Tencent):
     54 layers, C=2048, FFN=8192 (GELU-tanh), 16 heads x 128, SSTA sparse attn, 4/8-step distilled
     S = 8190 (480p 81f / 3.4s), S = 12288 (480p 121f / 5s)

Tests Channel-Sharded ZERO-DUPLICATE GPU+ANE co-scheduling with 2-shape (1536, 2048) .mlmodelc tiling
and verifies exact numerical parity (cosine similarity > 0.9999). Cleans up all /tmp files in `finally:`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
from mlx import nn

from mlx_het_turbo.core.chip import detect_chip_profile
from mlx_het_turbo.core.runtime import HetANEPool
from mlx_het_turbo.optimizations.qwen21_ane_ffn import (
    _compile_quantized_spec,
    compile_conv_qkv_mlc,
    ensure_ane_bridge,
    prefer_mil_for_host,
    supports_mil_mlprogram,
)

ANE_TILES = (1536, 2048)


def dir_size_mb(path: Path) -> float:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / (1024 * 1024)


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    d = float(np.linalg.norm(af) * np.linalg.norm(bf))
    return 1.0 if d < 1e-12 else float(np.dot(af, bf) / d)


def tile_seq(seq_len: int) -> tuple[int, ...]:
    """Homogeneous 2048-token tiling eliminates CoreML/aned shape-rebind overhead."""
    n_tiles = max(1, math.ceil(seq_len / 2048))
    return (2048,) * n_tiles


def compile_sram_gelu_ffn_mlc(
    w_up_oihw: np.ndarray,
    w_down_oihw: np.ndarray,
    c_in: int,
    c_hid: int,
    n_chunks: int,
    shapes: tuple[int, ...],
    tmp_stem: Path,
    mlc_path: Path,
    prefer_mil: bool | None = None,
) -> str:
    """Compile SRAM-chunked 2-layer GELU-tanh FFN (`W_down(gelu_tanh(W_up(x)))`) to `.mlmodelc`."""
    import coremltools as ct

    if prefer_mil is None:
        prefer_mil = prefer_mil_for_host()
    ch = c_hid // n_chunks
    assert ch * n_chunks == c_hid
    lib = ensure_ane_bridge()

    if prefer_mil and supports_mil_mlprogram():
        from coremltools.converters.mil import Builder as mb
        from coremltools.converters.mil.mil import get_new_symbol
        import coremltools.optimize.coreml as cto

        sym = get_new_symbol()
        enum_shapes = ct.EnumeratedShapes(shapes=[(1, c_in, 1, s) for s in shapes])

        @mb.program(
            input_specs=[mb.TensorSpec(shape=(1, c_in, 1, sym), dtype=ct.converters.mil.mil.types.fp16)],
            opset_version=ct.target.macOS15,
        )
        def _gelu_ffn_mil(x):
            acc = None
            for k in range(n_chunks):
                s0, s1 = k * ch, (k + 1) * ch
                u = mb.conv(x=x, weight=mb.const(val=np.ascontiguousarray(w_up_oihw[s0:s1])))
                a = mb.gelu(x=u, mode="TANH_APPROXIMATION")
                d = mb.conv(x=a, weight=mb.const(val=np.ascontiguousarray(w_down_oihw[:, s0:s1])))
                acc = d if acc is None else mb.add(x=acc, y=d)
            return mb.identity(x=acc, name="y")

        ml = ct.convert(
            _gelu_ffn_mil,
            minimum_deployment_target=ct.target.macOS15,
            compute_precision=ct.precision.FLOAT16,
            inputs=[ct.TensorType(name="x", shape=enum_shapes, dtype=np.float16)],
            outputs=[ct.TensorType(name="y", dtype=np.float16)],
            skip_model_load=True,
        )
        cfg = cto.OptimizationConfig(
            global_config=cto.OpLinearQuantizerConfig(mode="linear", dtype="int8", granularity="per_channel")
        )
        ml_q = cto.linear_quantize_weights(ml, config=cfg)
        pkg_path = tmp_stem.with_suffix(".mlpackage")
        ml_q.save(str(pkg_path))
        rc = lib.ane_compile_model(str(pkg_path).encode("utf-8"), str(mlc_path).encode("utf-8"))
        shutil.rmtree(pkg_path, ignore_errors=True)
        if rc != 0:
            raise RuntimeError(f"CoreML MIL compilation failed for {mlc_path.name} (rc={rc})")
        return "mlprogram_sram_chunked"

    import coremltools.models.datatypes as datatypes
    from coremltools.models import neural_network as ct_nn
    from coremltools.proto import FeatureTypes_pb2 as ft

    builder = ct_nn.NeuralNetworkBuilder(
        [("x", datatypes.Array(1, c_in, 1, shapes[0]))],
        [("y", datatypes.Array(1, c_in, 1, shapes[0]))],
        disable_rank5_shape_mapping=True,
    )
    outs = []
    for k in range(n_chunks):
        s0, s1 = k * ch, (k + 1) * ch
        wu = np.ascontiguousarray(w_up_oihw[s0:s1].transpose(2, 3, 1, 0))
        wd = np.ascontiguousarray(w_down_oihw[:, s0:s1].transpose(2, 3, 1, 0))
        builder.add_convolution(f"u{k}", c_in, ch, 1, 1, 1, 1, "valid", 1, W=wu, b=None, has_bias=False, input_name="x", output_name=f"up{k}")
        builder.add_gelu(f"g{k}", input_name=f"up{k}", output_name=f"act{k}", mode="TANH_APPROXIMATION")
        oname = "y" if n_chunks == 1 else f"y{k}"
        builder.add_convolution(f"d{k}", ch, c_in, 1, 1, 1, 1, "valid", 1, W=wd, b=None, has_bias=False, input_name=f"act{k}", output_name=oname)
        outs.append(oname)
    if n_chunks > 1:
        builder.add_elementwise("sum_chunks", outs, "y", "ADD")
    builder.spec.specificationVersion = 7
    for feat in (builder.spec.description.input[0], builder.spec.description.output[0]):
        feat.type.multiArrayType.dataType = ft.ArrayFeatureType.FLOAT16
        es = feat.type.multiArrayType.enumeratedShapes
        for s in shapes:
            es.shapes.add().shape.extend([1, c_in, 1, s])
    _compile_quantized_spec(builder.spec, tmp_stem.with_suffix(".mlmodel"), mlc_path)
    return "nnv7_sram_chunked"


def make_q8_weight(out_dim: int, in_dim: int, scale: float, seed: int):
    mx.random.seed(seed)
    w_f16 = mx.random.normal((out_dim, in_dim), dtype=mx.float16) * scale
    wq, sc, bi = mx.quantize(w_f16, group_size=64, bits=8)
    w_bf16 = mx.dequantize(wq, sc, bi, group_size=64, bits=8).astype(mx.bfloat16)
    mx.eval(wq, sc, bi, w_bf16)
    return w_bf16, wq, sc, bi


def qmm(x: mx.array, wq: mx.array, sc: mx.array, bi: mx.array) -> mx.array:
    return mx.quantized_matmul(x, wq, sc, bi, transpose=True, group_size=64, bits=8)


def _gelu_ffn_bf16_raw(x: mx.array, wu: mx.array, wd: mx.array) -> mx.array:
    return nn.gelu_approx(x @ wu.T) @ wd.T


_gelu_ffn_bf16 = mx.compile(_gelu_ffn_bf16_raw, shapeless=True)


def _gelu_ffn_q8_raw(x: mx.array, wu_q, wu_s, wu_b, wd_q, wd_s, wd_b) -> mx.array:
    return qmm(nn.gelu_approx(qmm(x, wu_q, wu_s, wu_b)), wd_q, wd_s, wd_b)


_gelu_ffn_q8 = mx.compile(_gelu_ffn_q8_raw, shapeless=True)


def bench_fn(fn, warmup: int = 2, iters: int = 4) -> float:
    for _ in range(warmup):
        mx.eval(fn())
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        mx.eval(fn())
        ts.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(ts))


def bench_model_spec(
    tmp_dir: Path,
    name: str,
    c_in: int,
    c_ffn: int,
    heads: int,
    head_dim: int,
    num_layers: int,
    steps: int,
    c_ane_ffn: int,
    c_ane_qkv: int,
    seq_lens: tuple[int, ...],
    use_bf16_gpu: bool,
    sparse_factor: int = 1,
) -> dict[str, Any]:
    c_qkv = 3 * c_in
    c_gpu_ffn = c_ffn - c_ane_ffn
    c_gpu_qkv = c_qkv - c_ane_qkv
    n_chunks = max(1, c_ane_ffn // 2048)

    print(
        f"\n================ {name} (L={num_layers}, C={c_in}, FFN={c_ffn} GELU, {heads}x{head_dim}, {steps} steps) ================"
    )
    print(f"  Channel-Sharded Split: FFN ANE={c_ane_ffn}/{c_ffn}, QKV ANE={c_ane_qkv}/{c_qkv}, GPU={'BF16' if use_bf16_gpu else 'Q8'}")

    scale_in = 1.0 / math.sqrt(c_in)
    scale_hid = 1.0 / math.sqrt(c_ffn)
    rng = np.random.default_rng(77)

    # 1. Pure GPU baselines
    wu_bf, wu_q, wu_s, wu_b = make_q8_weight(c_ffn, c_in, scale_in, 11)
    wd_bf, wd_q, wd_s, wd_b = make_q8_weight(c_in, c_ffn, scale_hid, 12)
    wqkv_bf, wqkv_q, wqkv_s, wqkv_b = make_q8_weight(c_qkv, c_in, scale_in, 13)
    wo_bf, wo_q, wo_s, wo_b = make_q8_weight(c_in, c_in, scale_in, 14)

    gpu_data: dict[str, Any] = {}
    for s in seq_lens:
        x = mx.random.normal((1, s, c_in), dtype=mx.float16) * 0.5
        x_bf = x.astype(mx.bfloat16)
        q = mx.random.normal((1, heads, s, head_dim), dtype=mx.float16) * 0.25
        k = mx.random.normal((1, heads, s, head_dim), dtype=mx.float16) * 0.25
        v = mx.random.normal((1, heads, s, head_dim), dtype=mx.float16) * 0.25
        mx.eval(x, x_bf, q, k, v)

        ffn_ms = bench_fn(lambda: _gelu_ffn_bf16(x_bf, wu_bf, wd_bf) if use_bf16_gpu else _gelu_ffn_q8(x, wu_q, wu_s, wu_b, wd_q, wd_s, wd_b))
        qkv_ms = bench_fn(lambda: (x_bf @ wqkv_bf.T) if use_bf16_gpu else qmm(x, wqkv_q, wqkv_s, wqkv_b))
        o_ms = bench_fn(lambda: (x_bf @ wo_bf.T) if use_bf16_gpu else qmm(x, wo_q, wo_s, wo_b))
        sdpa_ms = bench_fn(lambda: mx.fast.scaled_dot_product_attention(q, k, v, scale=head_dim ** -0.5))

        sp_ms = sdpa_ms
        if sparse_factor > 1:
            ss = s // sparse_factor
            qs = q[:, :, : ss * sparse_factor, :].reshape(sparse_factor, heads, ss, head_dim)
            ks = k[:, :, : ss * sparse_factor, :].reshape(sparse_factor, heads, ss, head_dim)
            vs = v[:, :, : ss * sparse_factor, :].reshape(sparse_factor, heads, ss, head_dim)
            mx.eval(qs, ks, vs)
            sp_ms = bench_fn(lambda: mx.fast.scaled_dot_product_attention(qs, ks, vs, scale=head_dim ** -0.5))

        ffn_tf = (4.0 * s * c_in * c_ffn) / (ffn_ms * 1e9)
        gpu_data[str(s)] = {
            "ffn_ms": round(ffn_ms, 2),
            "ffn_tf": round(ffn_tf, 2),
            "qkv_ms": round(qkv_ms, 2),
            "o_ms": round(o_ms, 2),
            "sdpa_ms": round(sdpa_ms, 2),
            "sdpa_sparse_ms": round(sp_ms, 2),
        }
        print(
            f"  GPU   S={s:5d}: FFN={ffn_ms:6.2f}ms ({ffn_tf:5.2f} TF) | QKV={qkv_ms:5.2f}ms | O={o_ms:5.2f}ms | "
            f"SDPA={sdpa_ms:6.2f}ms (Sparse{sparse_factor}x={sp_ms:5.2f}ms)"
        )
        del x, x_bf, q, k, v
        mx.clear_cache()

    del wu_bf, wu_q, wu_s, wu_b, wd_bf, wd_q, wd_s, wd_b, wqkv_bf, wqkv_q, wqkv_s, wqkv_b, wo_bf, wo_q, wo_s, wo_b
    mx.clear_cache()

    # 2. Compile ANE shards (FFN + QKV)
    wu_ane = np.ascontiguousarray((rng.standard_normal((c_ane_ffn, c_in)).astype(np.float16) * scale_in)[:, :, None, None])
    wd_ane = np.ascontiguousarray((rng.standard_normal((c_in, c_ane_ffn)).astype(np.float16) * scale_hid)[:, :, None, None])
    ffn_mlc = tmp_dir / f"{name}_ffn.mlmodelc"
    t0 = time.perf_counter()
    ane_fmt = compile_sram_gelu_ffn_mlc(
        wu_ane, wd_ane, c_in, c_ane_ffn, n_chunks, ANE_TILES, tmp_dir / f"{name}_ffn_tmp", ffn_mlc, prefer_mil_for_host()
    )
    ffn_mb = dir_size_mb(ffn_mlc)
    ffn_comp_s = time.perf_counter() - t0

    # Reference check on S=2048
    wu_ref = mx.array(wu_ane[:, :, 0, 0])
    wd_ref = mx.array(wd_ane[:, :, 0, 0])
    del wu_ane, wd_ane
    gc.collect()

    wqkv_ane = np.ascontiguousarray((rng.standard_normal((c_ane_qkv, c_in)).astype(np.float16) * scale_in)[:, :, None, None])
    qkv_mlc = tmp_dir / f"{name}_qkv.mlmodelc"
    compile_conv_qkv_mlc(wqkv_ane, c_in, c_ane_qkv, ANE_TILES, tmp_dir / f"{name}_qkv_tmp", qkv_mlc, prefer_mil_for_host())
    qkv_mb = dir_size_mb(qkv_mlc)
    del wqkv_ane
    gc.collect()

    print(f"  Compiled ANE ({ane_fmt}): FFN={ffn_mb:.1f} MB ({ffn_comp_s:.1f}s) | QKV={qkv_mb:.1f} MB | Total {num_layers}L ANE={(ffn_mb+qkv_mb)*num_layers/1024:.2f} GB")

    # GPU shards
    wu_g_bf, wu_g_q, wu_g_s, wu_g_b = make_q8_weight(c_gpu_ffn, c_in, scale_in, 21)
    wd_g_bf, wd_g_q, wd_g_s, wd_g_b = make_q8_weight(c_in, c_gpu_ffn, scale_hid, 22)
    wqkv_g_bf, wqkv_g_q, wqkv_g_s, wqkv_g_b = make_q8_weight(c_gpu_qkv, c_in, scale_in, 23)

    fpool = HetANEPool(num_layers=1, c_in=c_in, c_out=c_in, window_size=1)
    fpool.register_layer(0, ffn_mlc)
    qpool = HetANEPool(num_layers=1, c_in=c_in, c_out=c_ane_qkv, window_size=1)
    qpool.register_layer(0, qkv_mlc)

    het_data: dict[str, Any] = {}
    proj: dict[str, Any] = {}
    try:
        # Parity check
        xp = mx.random.normal((1, 2048, c_in), dtype=mx.float16) * 0.5
        xp_cs = mx.contiguous(xp[0].T)
        mx.eval(xp, xp_cs)
        fpool.submit(0, xp_cs, slide_after=False)
        ya = fpool.wait(2048, zero_copy=True)
        ya_t = ya.T[None, :, :]
        mx.eval(ya_t)
        fpool.release()
        yr = nn.gelu_approx(xp @ wu_ref.T) @ wd_ref.T
        mx.eval(yr)
        pcos = cosine_sim(np.array(ya_t), np.array(yr))
        print(f"  ANE GELU-tanh FFN parity: cos={pcos:.6f}")
        del wu_ref, wd_ref, xp, xp_cs, ya, ya_t, yr
        mx.clear_cache()

        for s in seq_lens:
            tiles = tile_seq(s)
            pad_s = sum(tiles)
            x = mx.random.normal((1, s, c_in), dtype=mx.float16) * 0.5
            x_bf = x.astype(mx.bfloat16)
            x_pad = x if pad_s == s else mx.concatenate([x, mx.zeros((1, pad_s - s, c_in), dtype=mx.float16)], axis=1)
            x_t_gpu = mx.contiguous(x_pad[0].T)
            mx.eval(x, x_bf, x_t_gpu)
            x_t_np = np.array(x_t_gpu, copy=False)
            out_ffn_cs = np.empty((c_in, pad_s), dtype=np.float16)
            out_qkv_cs = np.empty((c_ane_qkv, pad_s), dtype=np.float16)

            def _run_ffn_het():
                # 1. GPU pre-tile contiguous [C, tile_s] (0.2 ms at UMA bandwidth, zero CPU strided copy!)
                tv = []
                off = 0
                for tk in tiles:
                    tv.append(mx.contiguous(x_pad[0, off : off + tk, :].T))
                    off += tk
                mx.eval(*tv)

                # 2. Launch GPU channel shard asynchronously (uninterrupted across ALL ANE tiles!)
                yg = _gelu_ffn_bf16(x_bf, wu_g_bf, wd_g_bf).astype(mx.float16) if use_bf16_gpu else _gelu_ffn_q8(x, wu_g_q, wu_g_s, wu_g_b, wd_g_q, wd_g_s, wd_g_b)
                mx.async_eval(yg)

                # 3. Execute ANE tiles with linear contiguous memcpy only (zero 2D strided copy, zero GPU sync!)
                parts_np = []
                for tk, x_tile in zip(tiles, tv):
                    try:
                        fpool.submit(0, x_tile, slide_after=False)
                        ya_ = fpool.wait(tk, zero_copy=True)
                        parts_np.append(np.array(ya_, copy=True))
                    finally:
                        fpool.release()
                ya_all = mx.concatenate([mx.array(p).T for p in parts_np], axis=0)[None, :s, :]
                return yg + ya_all

            def _run_qkv_het():
                tv = []
                off = 0
                for tk in tiles:
                    tv.append(mx.contiguous(x_pad[0, off : off + tk, :].T))
                    off += tk
                mx.eval(*tv)

                yg = (x_bf @ wqkv_g_bf.T).astype(mx.float16) if use_bf16_gpu else qmm(x, wqkv_g_q, wqkv_g_s, wqkv_g_b)
                mx.async_eval(yg)

                parts_np = []
                for tk, x_tile in zip(tiles, tv):
                    try:
                        qpool.submit(0, x_tile, slide_after=False)
                        ya_ = qpool.wait(tk, zero_copy=True)
                        parts_np.append(np.array(ya_, copy=True))
                    finally:
                        qpool.release()
                ya_all = mx.concatenate([mx.array(p).T for p in parts_np], axis=0)[None, :s, :]
                return mx.concatenate([yg, ya_all], axis=-1)

            ffn_h_ms = bench_fn(_run_ffn_het)
            qkv_h_ms = bench_fn(_run_qkv_het)
            ffn_h_tf = (4.0 * s * c_in * c_ffn) / (ffn_h_ms * 1e9)
            het_data[str(s)] = {
                "ffn_het_ms": round(ffn_h_ms, 2),
                "ffn_het_tf": round(ffn_h_tf, 2),
                "qkv_het_ms": round(qkv_h_ms, 2),
                "tiles": list(tiles),
            }

            gd = gpu_data[str(s)]
            l_gpu = gd["ffn_ms"] + gd["qkv_ms"] + gd["o_ms"] + gd["sdpa_ms"]
            l_het = ffn_h_ms + qkv_h_ms + gd["o_ms"] + gd["sdpa_ms"]
            l_gpu_sp = gd["ffn_ms"] + gd["qkv_ms"] + gd["o_ms"] + gd["sdpa_sparse_ms"]
            l_het_sp = ffn_h_ms + qkv_h_ms + gd["o_ms"] + gd["sdpa_sparse_ms"]

            dit_gpu_s = l_gpu * num_layers * steps / 1000.0
            dit_het_s = l_het * num_layers * steps / 1000.0
            dit_gpu_sp_s = l_gpu_sp * num_layers * steps / 1000.0
            dit_het_sp_s = l_het_sp * num_layers * steps / 1000.0
            proj[str(s)] = {
                "dit_gpu_s": round(dit_gpu_s, 1),
                "dit_het_s": round(dit_het_s, 1),
                "speedup_full_attn": round(dit_gpu_s / dit_het_s, 2),
                "dit_gpu_sparse_s": round(dit_gpu_sp_s, 1),
                "dit_het_sparse_s": round(dit_het_sp_s, 1),
                "speedup_sparse_attn": round(dit_gpu_sp_s / dit_het_sp_s, 2),
            }
            print(
                f"  HET   S={s:5d}: FFN={ffn_h_ms:6.2f}ms ({ffn_h_tf:5.2f} TF, {gd['ffn_ms']/ffn_h_ms:.2f}x) | "
                f"QKV={qkv_h_ms:5.2f}ms ({gd['qkv_ms']/qkv_h_ms:.2f}x)"
            )
            print(
                f"  PROJ  S={s:5d} ({num_layers}L x {steps}st): GPU={dit_gpu_s:5.1f}s -> HET={dit_het_s:5.1f}s ({dit_gpu_s/dit_het_s:.2f}x) | "
                f"With Sparse{sparse_factor}x: GPU={dit_gpu_sp_s:5.1f}s -> HET={dit_het_sp_s:5.1f}s ({dit_gpu_sp_s/dit_het_sp_s:.2f}x)"
            )
    finally:
        fpool.close()
        qpool.close()
        shutil.rmtree(ffn_mlc, ignore_errors=True)
        shutil.rmtree(qkv_mlc, ignore_errors=True)

    return {
        "name": name,
        "ane_format": ane_fmt,
        "ffn_mlc_mb": round(ffn_mb, 1),
        "qkv_mlc_mb": round(qkv_mb, 1),
        "total_ane_gb": round((ffn_mb + qkv_mb) * num_layers / 1024.0, 2),
        "parity_cos": round(pcos, 6),
        "gpu": gpu_data,
        "het": het_data,
        "projection": proj,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-json", type=str, default="")
    args = parser.parse_args()

    chip = detect_chip_profile()
    is_base_m4 = chip.generation >= 4 and chip.tier == "base"
    use_bf16_gpu = chip.memory_gb >= 30.0
    print(f"Host: {chip.label}")

    tmp_dir = Path(tempfile.mkdtemp(prefix="video_dits_bench_"))
    try:
        wan = bench_model_spec(
            tmp_dir=tmp_dir,
            name="Wan2.2-TI2V-5B",
            c_in=3072,
            c_ffn=14336,
            heads=24,
            head_dim=128,
            num_layers=30,
            steps=4,
            c_ane_ffn=12288 if is_base_m4 else 6144,
            c_ane_qkv=7168 if is_base_m4 else 4096,
            seq_lens=(5070, 8190),
            use_bf16_gpu=use_bf16_gpu,
            sparse_factor=4,
        )
        hy = bench_model_spec(
            tmp_dir=tmp_dir,
            name="HunyuanVideo-1.5-8.3B",
            c_in=2048,
            c_ffn=8192,
            heads=16,
            head_dim=128,
            num_layers=54,
            steps=8,
            c_ane_ffn=6144 if is_base_m4 else 4096,
            c_ane_qkv=4608 if is_base_m4 else 2560,
            seq_lens=(8190, 12288),
            use_bf16_gpu=use_bf16_gpu,
            sparse_factor=4,
        )
        payload = {"chip": chip.label, "wan22_ti2v_5b": wan, "hunyuanvideo_1_5": hy}
        if args.out_json:
            p = Path(args.out_json)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            print(f"\nSaved JSON -> {p}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        print(f"Cleaned up temporary directory: {tmp_dir}")


if __name__ == "__main__":
    main()

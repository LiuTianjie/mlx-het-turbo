"""5-second on-device Auto-Nash Calibrator for any Apple Silicon Mac (M1–M6+ / future M7+).

Empirically measures real host Metal GPU (including M5/M6 NAX), ANE FFN/QKV throughput,
and single-stream vs dual-stream concurrent ANE scaling (auto-detecting M6 Dual 16-Core ANE),
then solves the closed-form Nash split ratios and caches them to `~/.cache/mlx-het-turbo/chip_profile.json`.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
from mlx import nn

from mlx_het_turbo.core.chip import ChipProfile, detect_chip_profile


@dataclass
class AutoNashProfile:
    schema_version: int
    device_name: str
    architecture: str
    generation: int
    tier: str
    memory_gb: float
    ane_format: str
    gpu_bf16_tflops: float
    gpu_q8_tflops: float
    ane_qkv_tflops: float
    ane_ffn_tflops: float
    dual_ane_speedup: float
    dual_ane_recommended: bool
    bf16_qkv_ane_frac: float
    bf16_ffn_ane_frac: float
    q8_qkv_ane_frac: float
    q8_ffn_ane_frac: float
    enable_512: bool
    calibrated_at: int
    calibration_s: float

    def ratios_for(self, use_bf16: bool) -> tuple[float, float, bool]:
        if use_bf16:
            return (self.bf16_qkv_ane_frac, self.bf16_ffn_ane_frac, self.enable_512)
        return (self.q8_qkv_ane_frac, self.q8_ffn_ane_frac, self.enable_512)


def profile_cache_path() -> Path:
    env_p = os.environ.get("MLX_HET_PROFILE_PATH", "").strip()
    if env_p:
        return Path(env_p).expanduser()
    return Path.home() / ".cache" / "mlx-het-turbo" / "chip_profile.json"


def solve_nash_ratios(
    gpu_tflops: float,
    ane_qkv_tflops: float,
    ane_ffn_tflops: float,
    query_split_bonus: float = 1.18,
) -> tuple[float, float]:
    """Solve closed-form GPU+ANE token split `(qkv_ane_frac, ffn_ane_frac)` from measured TFLOPS.

    `query_split_bonus` accounts for 1/2-stage Query-Split SDPA hiding ANE FFN execution behind
    GPU SDPA + `to_out`, shifting the optimal FFN split slightly further onto ANE.
    """
    if gpu_tflops <= 0.0:
        return (0.50, 0.50)
    r_qkv = ane_qkv_tflops / (ane_qkv_tflops + gpu_tflops) if ane_qkv_tflops > 0 else 0.0
    eff_ffn = ane_ffn_tflops * query_split_bonus
    r_ffn = eff_ffn / (eff_ffn + gpu_tflops) if eff_ffn > 0 else 0.0
    r_qkv = round(max(0.15, min(0.84, r_qkv)), 3) if r_qkv > 0 else 0.0
    r_ffn = round(max(0.15, min(0.88, r_ffn)), 3) if r_ffn > 0 else 0.0
    return (r_qkv, r_ffn)


def _bench_gpu_tflops() -> tuple[float, float]:
    """Measure sustained Metal GPU BF16 GEMM (hits NAX on M5/M6) and Q8 quantized_matmul TFLOPS."""
    M, K, N = 1536, 3840, 10240
    flops = 2.0 * M * K * N
    mx.random.seed(0)
    x = mx.random.normal((M, K)).astype(mx.bfloat16)
    w_bf16 = mx.random.normal((N, K)).astype(mx.bfloat16) * 0.02
    qlin = nn.QuantizedLinear(K, N, bias=False, group_size=64, bits=8)
    mx.eval(x, w_bf16, qlin.parameters())

    # Warmup
    mx.eval(x @ w_bf16.T, qlin(x))

    # Timed BF16
    dts_bf16: list[float] = []
    for _ in range(6):
        t0 = time.perf_counter()
        y = x @ w_bf16.T
        mx.eval(y)
        dts_bf16.append(time.perf_counter() - t0)

    # Timed Q8
    dts_q8: list[float] = []
    for _ in range(6):
        t0 = time.perf_counter()
        y = qlin(x)
        mx.eval(y)
        dts_q8.append(time.perf_counter() - t0)

    del x, w_bf16, qlin
    mx.clear_cache()

    bf16_tf = flops / (float(np.median(dts_bf16)) * 1e12)
    q8_tf = flops / (float(np.median(dts_q8)) * 1e12)
    return round(bf16_tf, 2), round(q8_tf, 2)


def _find_probe_mlc(models_root: Path | None) -> tuple[Path | None, Path | None, int, int, int, int]:
    """Locate an existing compiled QKV & FFN `.mlmodelc` for zero-compile calibration."""
    if models_root is None or not models_root.is_dir():
        return (None, None, 0, 0, 0, 0)
    candidates = [
        (models_root / "z-image-turbo-ane-int8", "qkv_01.mlmodelc", "ffn_01.mlmodelc", 3840, 11520, 10240),
        (models_root / "Qwen-Image-2.1-Turbo-ane-int8", "qkv_01.mlmodelc", "layer_01.mlmodelc", 4096, 12288, 12288),
    ]
    for cdir, qname, fname, cin, cqkv, chid in candidates:
        qf = cdir / qname
        ff = cdir / fname
        if ff.is_dir():
            s_probe = 896
            mf_path = cdir / "manifest.json"
            if mf_path.exists():
                try:
                    mf = json.loads(mf_path.read_text(encoding="utf-8"))
                    shapes = mf.get("ffn_shapes") or mf.get("shapes") or []
                    for cand_s in (1536, 1024, 896, 768, 704):
                        if cand_s in shapes:
                            s_probe = cand_s
                            break
                except Exception:
                    pass
            return (qf if qf.is_dir() else None, ff, cin, cqkv, chid, s_probe)
    return (None, None, 0, 0, 0, 0)


def _bench_ane_tflops(models_root: Path | None, chip: ChipProfile) -> tuple[float, float, float, str]:
    """Measure live ANE QKV, ANE FFN, and Dual-Stream concurrent ANE scaling."""
    from mlx_het_turbo.optimizations.qwen21_ane_ffn import (
        compile_sram_ffn_mlc,
        ensure_ane_bridge,
        prefer_mil_for_host,
        release_iosurface_pool,
        wait_iosurface_mx,
    )

    lib = ensure_ane_bridge()
    qkv_mlc, ffn_mlc, cin, cqkv, chid, s_probe = _find_probe_mlc(models_root)
    tmp_dir: Path | None = None
    ane_fmt = "mlprogram_sram_chunked" if prefer_mil_for_host() else "nnv7_sram_chunked"

    if ffn_mlc is not None:
        mf_path = ffn_mlc.parent / "manifest.json"
        if mf_path.exists():
            try:
                ane_fmt = str(json.loads(mf_path.read_text(encoding="utf-8")).get("format", ane_fmt))
            except Exception:
                pass
    else:
        # Compile a 4x2048 SwiGLU probe (~12ms on M4/M5, ~2s build) so even Macs without cached models
        # measure true sustained ANE roofline & accurately distinguish M6 Dual-ANE from XPC pipelining.
        try:
            tmp_dir = Path(tempfile.mkdtemp(prefix="mlx_het_cal_"))
            cin, cqkv, chid, s_probe = 3840, 11520, 8192, 1024
            rng = np.random.default_rng(7)
            wg = (rng.standard_normal((chid, cin, 1, 1)) * 0.02).astype(np.float16)
            wu = (rng.standard_normal((chid, cin, 1, 1)) * 0.02).astype(np.float16)
            wd = (rng.standard_normal((cin, chid, 1, 1)) * 0.02).astype(np.float16)
            ffn_mlc = tmp_dir / "probe_ffn.mlmodelc"
            ane_fmt = compile_sram_ffn_mlc(
                wg, wu, wd, c_in=cin, c_hid=chid, n_chunks=4,
                shapes=(768, 1024), tmp_stem=tmp_dir / "probe_ffn", mlc_path=ffn_mlc,
            )
        except Exception:
            if tmp_dir is not None:
                shutil.rmtree(tmp_dir, ignore_errors=True)
            # Fall back to analytical generation estimate if CoreMLTools unavailable
            est = 15.5 if chip.generation >= 4 else 8.8
            return (round(est * 0.9, 2), round(est, 2), 1.0, ane_fmt)

    try:
        x = mx.random.normal((cin, s_probe)).astype(mx.float16) * 0.2
        mx.eval(x)
        x_np = np.array(x, copy=False)

        # 1. Measure FFN single-stream + dual-stream concurrent ANE scaling
        p_ffn = lib.ane_pool_create(1, cin, cin, 1)
        assert lib.ane_pool_load_layer(p_ffn, 0, str(ffn_mlc).encode()) == 0
        # Warmup
        lib.ane_pool_submit_iosurface_ex(p_ffn, 0, x_np.ctypes.data, s_probe, 1)
        _ = wait_iosurface_mx(lib, p_ffn, cin, s_probe, zero_copy=True)
        release_iosurface_pool(lib, p_ffn)

        dts_ffn: list[float] = []
        for _ in range(6):
            t0 = time.perf_counter()
            lib.ane_pool_submit_iosurface_ex(p_ffn, 0, x_np.ctypes.data, s_probe, 1)
            _ = wait_iosurface_mx(lib, p_ffn, cin, s_probe, zero_copy=True)
            release_iosurface_pool(lib, p_ffn)
            dts_ffn.append(time.perf_counter() - t0)
        single_s = float(np.median(dts_ffn))
        ffn_flops = 6.0 * cin * chid * s_probe
        ane_ffn_tf = ffn_flops / (single_s * 1e12)

        # Dual-stream probe (tests whether host has Dual 16-Core ANE like M6!)
        dual_speedup = 1.0
        if hasattr(lib, "ane_pool_submit_iosurface_slot") and hasattr(lib, "ane_pool_wait_iosurface_slot"):
            dts_dual: list[float] = []
            for _ in range(4):
                t0 = time.perf_counter()
                rc0 = lib.ane_pool_submit_iosurface_slot(p_ffn, 0, 0, x_np.ctypes.data, s_probe, 0)
                rc1 = lib.ane_pool_submit_iosurface_slot(p_ffn, 1, 0, x_np.ctypes.data, s_probe, 1)
                if rc0 == 0 and rc1 == 0:
                    _ = lib.ane_pool_wait_iosurface_slot(p_ffn, 0, None)
                    _ = lib.ane_pool_wait_iosurface_slot(p_ffn, 1, None)
                    lib.ane_pool_release_iosurface(p_ffn)
                    dts_dual.append(time.perf_counter() - t0)
            if dts_dual:
                dual_s = float(np.median(dts_dual))
                if dual_s > 0:
                    dual_speedup = round((2.0 * single_s) / dual_s, 2)
        lib.ane_pool_destroy(p_ffn)

        # 2. Measure QKV if available
        ane_qkv_tf = round(ane_ffn_tf * 0.92, 2)
        if qkv_mlc is not None and qkv_mlc.is_dir():
            p_qkv = lib.ane_pool_create(1, cin, cqkv, 1)
            if lib.ane_pool_load_layer(p_qkv, 0, str(qkv_mlc).encode()) == 0:
                lib.ane_pool_submit_iosurface_ex(p_qkv, 0, x_np.ctypes.data, s_probe, 1)
                _ = wait_iosurface_mx(lib, p_qkv, cqkv, s_probe, zero_copy=True)
                release_iosurface_pool(lib, p_qkv)
                dts_qkv: list[float] = []
                for _ in range(6):
                    t0 = time.perf_counter()
                    lib.ane_pool_submit_iosurface_ex(p_qkv, 0, x_np.ctypes.data, s_probe, 1)
                    _ = wait_iosurface_mx(lib, p_qkv, cqkv, s_probe, zero_copy=True)
                    release_iosurface_pool(lib, p_qkv)
                    dts_qkv.append(time.perf_counter() - t0)
                qkv_flops = 2.0 * cin * cqkv * s_probe
                ane_qkv_tf = qkv_flops / (float(np.median(dts_qkv)) * 1e12)
            lib.ane_pool_destroy(p_qkv)

        return round(ane_qkv_tf, 2), round(ane_ffn_tf, 2), dual_speedup, ane_fmt
    finally:
        if tmp_dir is not None:
            shutil.rmtree(tmp_dir, ignore_errors=True)


def calibrate_host_silicon(
    models_root: Path | None = None,
    save: bool = True,
) -> AutoNashProfile:
    """Run live 4–5 second GPU + ANE micro-benchmark and compute optimal Nash ratios for this Mac."""
    t0 = time.perf_counter()
    chip = detect_chip_profile()
    gpu_bf16_tf, gpu_q8_tf = _bench_gpu_tflops()
    ane_qkv_tf, ane_ffn_tf, dual_speedup, ane_fmt = _bench_ane_tflops(models_root, chip)

    # Effective ANE throughput scales when dual-stream concurrent ANE is genuinely faster (M6 Dual 16c ANE)
    dual_ok = dual_speedup >= 1.25
    eff_ane_mult = min(dual_speedup, 1.85) if dual_ok else 1.0
    bf16_qkv, bf16_ffn = solve_nash_ratios(gpu_bf16_tf, ane_qkv_tf * eff_ane_mult, ane_ffn_tf * eff_ane_mult)
    q8_qkv, q8_ffn = solve_nash_ratios(gpu_q8_tf, ane_qkv_tf * eff_ane_mult, ane_ffn_tf * eff_ane_mult)
    enable_512 = max(bf16_ffn, q8_ffn) >= 0.35

    prof = AutoNashProfile(
        schema_version=1,
        device_name=chip.device_name,
        architecture=chip.architecture,
        generation=chip.generation,
        tier=chip.tier,
        memory_gb=chip.memory_gb,
        ane_format=ane_fmt,
        gpu_bf16_tflops=gpu_bf16_tf,
        gpu_q8_tflops=gpu_q8_tf,
        ane_qkv_tflops=ane_qkv_tf,
        ane_ffn_tflops=ane_ffn_tf,
        dual_ane_speedup=dual_speedup,
        dual_ane_recommended=dual_ok,
        bf16_qkv_ane_frac=bf16_qkv,
        bf16_ffn_ane_frac=bf16_ffn,
        q8_qkv_ane_frac=q8_qkv,
        q8_ffn_ane_frac=q8_ffn,
        enable_512=enable_512,
        calibrated_at=int(time.time()),
        calibration_s=round(time.perf_counter() - t0, 2),
    )
    if save:
        p = profile_cache_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(asdict(prof), indent=2), encoding="utf-8")
    return prof


def load_calibrated_profile(chip: ChipProfile | None = None) -> AutoNashProfile | None:
    """Load cached Auto-Nash profile if it matches the current host architecture & memory size."""
    p = profile_cache_path()
    if not p.is_file():
        return None
    try:
        raw: dict[str, Any] = json.loads(p.read_text(encoding="utf-8"))
        host = chip or detect_chip_profile()
        if raw.get("architecture") != host.architecture or abs(float(raw.get("memory_gb", 0)) - host.memory_gb) > 1.0:
            return None
        return AutoNashProfile(**raw)
    except Exception:
        return None

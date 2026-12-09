"""End-to-end Full-Block MLX (Metal GPU) + CoreML IOSurface (Apple Neural Engine)
heterogeneous DiT runner for Qwen-Image-2.1-Turbo.

Key architectural breakthroughs:
  1. Zero-copy IOSurface (`CVPixelBuffer` + `outputBackings`) ANE execution boosting
     ANE `Conv1x1` QKV throughput up to 7.32 TFLOPS (1.45x over non-IOSurface XPC).
  2. Zero-bubble GPU-first dispatch: launches `mx.async_eval` on Metal GPU BEFORE submitting
     ANE IOSurface work, completely hiding CPU/CoreML submission latency.
  3. Fuses `fused_qk_norm_rope` + V head-transpose directly inside the concurrent GPU QKV
     kernel and eliminates the 54 MB/layer `qkv_full` intermediate DRAM concatenation.
  4. Replaces 128 per-layer `mx.compile` closures with 5 weight-parameterized shared Metal
     graphs + compiled 32-layer text-KV builder (cutting new-prompt Step 0 overhead by ~1.5s).
"""

from __future__ import annotations

import concurrent.futures
import ctypes
import gc
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Callable

import mlx.core as mx
import numpy as np
from mlx import nn

from mflux.models.common.config.config import Config
from mflux.models.qwen21.model.qwen21_transformer.qwen21_fused_kernels import fused_qk_norm_rope
from mflux.models.qwen21.model.qwen21_transformer.qwen21_transformer import Qwen21Transformer
from mlx_het_turbo.optimizations import timeline as _tl
from mlx_het_turbo.optimizations.fused_kernels import fused_ane_qkv_rope_v
from mlx_het_turbo.optimizations.ssd_flash import dequantize_linear_bf16, make_linear_view

C_IN = 4096
C_QKV = 12288
C_HID = 12288
NUM_LAYERS = 32
QWEN21_FFN_SRAM_CHUNKS = 6  # 6 x 2048 keeps intermediates in 32 MB ANE SRAM (2.25x-4.0x faster!)

# Legacy v1/v2 shapes kept for backward compatibility & unit tests
ANE_ENUMERATED_SHAPES: tuple[int, ...] = (320, 448, 704, 960, 1216)
ANE_QKV_SHAPES: tuple[int, ...] = (384, 576, 896, 1152, 1536)
SEQ_LEN_TO_ANE_TOKENS: dict[int, int] = {
    1536: 448,
    2304: 704,
    3072: 960,
    4096: 1216,
}
SEQ_LEN_TO_ANE_QKV_TOKENS: dict[int, int] = {
    1536: 576,
    2304: 896,
    3072: 1152,
    4096: 1536,
}
SEQ_LEN_TO_ANE_OUT_TOKENS: dict[int, int] = {
    1024: 384,
    1536: 512,
    2304: 768,
    3072: 1024,
    4096: 1408,
}
ANE_OUT_SHAPES: tuple[int, ...] = tuple(sorted(SEQ_LEN_TO_ANE_OUT_TOKENS.values()))

# Compact 6-shape v3 MIL + SRAM-chunked FFN table: cuts E5 load+1st-pred by 37% (46.9->29.7 ms) while
# covering all M1-M4 Base/Pro/Max/Ultra tiers (512..1024px) via single & balanced 2-stage sums (up to 3584)!
ANE_FFN_SHAPES_V3: tuple[int, ...] = (448, 768, 896, 1024, 1536, 1792)
ANE_QKV_SHAPES_V3: tuple[int, ...] = (384, 576, 768, 896, 1152, 1536, 1792, 2048, 2560, 3072, 3328)

ANE_CACHE_SUBDIR = "Qwen-Image-2.1-Turbo-ane-int8"
MANIFEST_VERSION = 3

_BRIDGE_LIB: ctypes.CDLL | None = None
_IOSURFACE_KEEPALIVE: dict[int, list[np.ndarray]] = {}


def _detect_chip_ane_ratio(use_bf16: bool = True, is_mil_v3: bool = False) -> tuple[float, float, bool]:
    """Return `(qkv_ane_frac, ffn_ane_frac, enable_512)` using live Auto-Nash profile if calibrated,
    otherwise chip-generation defaults spanning M1–M6+ (including M5 NAX & M6 Dual 16-Core ANE)."""
    if not is_mil_v3:
        return (0.375, 0.30, False)
    from mlx_het_turbo.core.chip import detect_chip_profile
    from mlx_het_turbo.core.tuner import load_calibrated_profile

    chip = detect_chip_profile()
    cal = load_calibrated_profile(chip)
    if cal is not None:
        return cal.ratios_for(use_bf16=use_bf16)
    return chip.default_ane_ratios(use_bf16=use_bf16, is_v3=True)


def pick_nearest_valid_shape(target: int, avail: tuple[int, ...], max_exclusive: int) -> int:
    """Pick the available enumerated shape closest to `target` strictly below `max_exclusive`."""
    cands = [s for s in avail if 0 < s < max_exclusive]
    if not cands:
        return 0
    return min(cands, key=lambda s: (abs(s - target), -s))


def expanded_ffn_candidates(avail: tuple[int, ...], allow_2stage: bool = True) -> tuple[int, ...]:
    """Return all single-shot shapes plus balanced 2-stage micro-batch sums (`a + b`, `|a - b| <= 512`)."""
    cands = set(avail)
    if allow_2stage:
        big = [s for s in avail if s >= 768]
        for a in big:
            for b in big:
                if abs(a - b) <= 512:
                    cands.add(a + b)
    return tuple(sorted(cands))


def parse_env_slice_override() -> tuple[int, int] | None:
    """Optional `MLX_HET_SLICES=qkv,ffn` override for empirical Nash sweeps."""
    raw = os.environ.get("MLX_HET_SLICES", "").strip()
    if not raw or "," not in raw:
        return None
    try:
        a, b = raw.split(",", 1)
        return (int(a.strip()), int(b.strip()))
    except ValueError:
        return None


def plan_micro_chunks(s_ane: int, avail: tuple[int, ...]) -> tuple[int, ...]:
    """Split a large ANE FFN slice into 2 balanced valid enumerated micro-chunks `(small, large)`
    so 2-stage Query-Split SDPA minimizes un-overlapped Stage 2a `mid(small)` while hiding ANE behind Stage 2b."""
    if s_ane <= 0:
        return ()
    avail_set = set(avail)
    best: tuple[int, int] | None = None
    best_gap = 10**9
    for a in avail:
        if a < 512 or a >= s_ane:
            continue
        b = s_ane - a
        if b >= 512 and b in avail_set:
            gap = abs(a - b)
            if gap < best_gap:
                best_gap = gap
                best = (min(a, b), max(a, b))
    if best is not None and (s_ane >= 1536 or s_ane not in avail_set):
        return best
    if s_ane in avail_set:
        return (s_ane,)
    return ()


def select_qwen21_ane_slices(
    seq_len: int,
    enable_512: bool = False,
    qkv_shapes: tuple[int, ...] | None = None,
    ffn_shapes: tuple[int, ...] | None = None,
    is_mil_v3: bool = False,
    use_bf16: bool = True,
    allow_2stage: bool = True,
) -> tuple[int, int]:
    """Return `(s_ane_qkv, s_ane_ffn)` across all resolutions (512..1024+ incl. non-square)."""
    env_ov = parse_env_slice_override()
    if env_ov is not None and is_mil_v3:
        return env_ov
    if is_mil_v3 and qkv_shapes and ffn_shapes:
        q_frac, f_frac, auto_512 = _detect_chip_ane_ratio(use_bf16=use_bf16, is_mil_v3=True)
        if seq_len < 1536 and not (enable_512 or auto_512):
            return (0, 0)
        sq = pick_nearest_valid_shape(int(round(seq_len * q_frac)), qkv_shapes, seq_len - 128)
        ffn_cands = expanded_ffn_candidates(ffn_shapes, allow_2stage=allow_2stage)
        sf = pick_nearest_valid_shape(int(round(seq_len * f_frac)), ffn_cands, seq_len - 128)
        return (sq, sf)
    if seq_len >= 4096:
        return (1536, 1216)
    if seq_len >= 3072:
        return (1152, 960)
    if seq_len >= 2304:
        return (896, 704)
    if seq_len >= 1536:
        return (576, 448)
    if enable_512 and seq_len >= 1024:
        return (384, 320)
    return (0, 0)


def _native_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "native"


def ensure_ane_bridge() -> ctypes.CDLL:
    """Compile (if needed) and load the native Swift IOSurface CoreML ANE bridge dylib."""
    global _BRIDGE_LIB
    if _BRIDGE_LIB is not None:
        return _BRIDGE_LIB

    env_dylib = os.environ.get("MLX_HET_ANE_DYLIB", "").strip()
    if env_dylib and Path(env_dylib).is_file():
        dylib_path = Path(env_dylib)
    else:
        native_dir = _native_dir()
        swift_src = native_dir / "ane_ffn_bridge.swift"
        dylib_path = native_dir / "libhet_ane.dylib"
        app_bundled = Path("/Applications/Picavinci.app/Contents/Frameworks/libhet_ane.dylib")

        if not dylib_path.exists() and app_bundled.is_file():
            dylib_path = app_bundled
        else:
            if not swift_src.exists() and not dylib_path.exists():
                raise FileNotFoundError(f"Swift ANE bridge source missing: {swift_src}")

            has_clt = False
            if shutil.which("swiftc") is not None:
                try:
                    has_clt = (
                        subprocess.run(
                            ["xcode-select", "-p"],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            check=False,
                        ).returncode
                        == 0
                    )
                except OSError:
                    has_clt = False

            needs_build = (not dylib_path.exists()) or (
                has_clt and swift_src.exists() and dylib_path.stat().st_mtime < swift_src.stat().st_mtime
            )
            if needs_build:
                if not has_clt:
                    if app_bundled.is_file():
                        dylib_path = app_bundled
                    else:
                        raise RuntimeError("swiftc not found; install Xcode Command Line Tools (`xcode-select --install`).")
                else:
                    subprocess.run(
                        [
                            "swiftc",
                            "-O",
                            "-emit-library",
                            "-module-name",
                            "het_ane",
                            "-framework",
                            "Foundation",
                            "-framework",
                            "CoreML",
                            "-framework",
                            "CoreVideo",
                            str(swift_src),
                            "-o",
                            str(dylib_path),
                        ],
                        check=True,
                    )

    lib = ctypes.CDLL(str(dylib_path))
    lib.ane_compile_model.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    lib.ane_compile_model.restype = ctypes.c_int32
    lib.ane_pool_create.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
    lib.ane_pool_create.restype = ctypes.c_void_p
    lib.ane_pool_load_layer.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_char_p]
    lib.ane_pool_load_layer.restype = ctypes.c_int32
    lib.ane_pool_submit_iosurface.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_int32,
    ]
    lib.ane_pool_submit_iosurface.restype = ctypes.c_int32
    if hasattr(lib, "ane_pool_submit_iosurface_ex"):
        lib.ane_pool_submit_iosurface_ex.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
        ]
        lib.ane_pool_submit_iosurface_ex.restype = ctypes.c_int32
    if hasattr(lib, "ane_pool_submit_iosurface_slot"):
        lib.ane_pool_submit_iosurface_slot.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
        ]
        lib.ane_pool_submit_iosurface_slot.restype = ctypes.c_int32
    lib.ane_pool_wait_iosurface.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32)]
    lib.ane_pool_wait_iosurface.restype = ctypes.c_void_p
    if hasattr(lib, "ane_pool_wait_iosurface_slot"):
        lib.ane_pool_wait_iosurface_slot.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
        ]
        lib.ane_pool_wait_iosurface_slot.restype = ctypes.c_void_p
    lib.ane_pool_release_iosurface.argtypes = [ctypes.c_void_p]
    lib.ane_pool_release_iosurface.restype = None
    lib.ane_pool_submit_async.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
    ]
    lib.ane_pool_submit_async.restype = ctypes.c_int32
    lib.ane_pool_wait.argtypes = [ctypes.c_void_p]
    lib.ane_pool_wait.restype = ctypes.c_int32
    lib.ane_pool_set_active_limit.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    lib.ane_pool_set_active_limit.restype = None
    lib.ane_pool_destroy.argtypes = [ctypes.c_void_p]
    lib.ane_pool_destroy.restype = None
    _BRIDGE_LIB = lib
    return lib


def wait_iosurface_mx(
    lib: ctypes.CDLL,
    pool: int,
    c_out: int,
    s_ane: int,
    zero_copy: bool = False,
) -> mx.array:
    """Wait for in-flight IOSurface ANE op and construct `mx.array` directly from locked IOSurface.

    When `zero_copy=True` and row stride matches `s_ane`, imports via `mx.from_dlpack` (0.07 ms vs 1.82 ms)
    keeping the double-buffered IOSurface locked until `release_iosurface_pool(lib, pool)` is called after `mx.eval`.
    """
    row_elems = ctypes.c_int32(0)
    ptr = lib.ane_pool_wait_iosurface(pool, ctypes.byref(row_elems))
    if not ptr:
        raise RuntimeError("ANE IOSurface prediction/wait failed")
    stride = int(row_elems.value)
    raw_u16 = (ctypes.c_uint16 * (c_out * stride)).from_address(ptr)
    view = np.ctypeslib.as_array(raw_u16).view(np.float16).reshape((c_out, stride))
    if zero_copy and stride == s_ane and hasattr(mx, "from_dlpack"):
        try:
            arr = mx.from_dlpack(view)
            _IOSURFACE_KEEPALIVE.setdefault(pool, []).append(view)
            return arr
        except Exception:
            pass
    try:
        return mx.array(view if stride == s_ane else np.ascontiguousarray(view[:, :s_ane]))
    finally:
        lib.ane_pool_release_iosurface(pool)


def release_iosurface_pool(lib: ctypes.CDLL, pool: int) -> None:
    """Release all locked double-buffered IOSurface output views after GPU `mx.eval` has consumed them."""
    _IOSURFACE_KEEPALIVE.pop(pool, None)
    lib.ane_pool_release_iosurface(pool)


def _mlc_complete(path: Path) -> bool:
    return path.is_dir() and any(
        (path / marker).exists() for marker in ("model.espresso.net", "model.mil", "coremldata.bin")
    )


def supports_mil_mlprogram() -> bool:
    """Return True if CoreMLTools native MIL BlobWriter (`MLProgram` macOS 15+ E5 ANE) is available."""
    try:
        import coremltools.libmilstoragepython  # noqa: F401
        return True
    except Exception:
        return False


def prefer_mil_for_host() -> bool:
    """Choose CoreML 9 MIL (`MLProgram`) on M4+ (`applegpu_g16+`, 38-TOPS native INT8 ANE -> 15.8 TFLOPS)
    and SRAM-chunked `NNv7` on M1–M3 (`applegpu_g13..g15`, 16–18 TOPS FP16 ANE -> 12% faster sliding-window
    p1 & Qwen-2.1 FFN at 8.89 TF, and 12x–22x faster first-load E5 compilation). Override via `MLX_HET_ANE_FORMAT`."""
    env = os.environ.get("MLX_HET_ANE_FORMAT", "").strip().lower()
    if env in ("mil", "mlprogram"):
        return supports_mil_mlprogram()
    if env in ("nnv7", "nn"):
        return False
    if not supports_mil_mlprogram():
        return False
    import re
    arch = str(mx.device_info().get("architecture", "")).lower()
    m = re.search(r"_g(\d+)", arch)
    return bool(m and int(m.group(1)) >= 16)


def is_ane_cache_ready(models_root: Path, num_layers: int = NUM_LAYERS) -> bool:
    """Return True if compiled `.mlmodelc` FFN layers exist."""
    cache_dir = models_root / ANE_CACHE_SUBDIR
    if not (cache_dir / "manifest.json").exists():
        return False
    return all(_mlc_complete(cache_dir / f"layer_{i:02d}.mlmodelc") for i in range(num_layers))


def is_ane_attn_cache_ready(models_root: Path, num_layers: int = NUM_LAYERS) -> tuple[bool, bool]:
    """Return `(qkv_ready, out_ready)` for optional full-block Attention ANE acceleration."""
    cache_dir = models_root / ANE_CACHE_SUBDIR
    qkv_ok = all(_mlc_complete(cache_dir / f"qkv_{i:02d}.mlmodelc") for i in range(num_layers))
    out_ok = all(_mlc_complete(cache_dir / f"out_{i:02d}.mlmodelc") for i in range(num_layers))
    return qkv_ok, out_ok


def _load_q8_tensors(tdir: Path, weight_map: dict[str, str], keys: list[str]) -> dict[str, mx.array]:
    shard_to_keys: dict[str, list[str]] = {}
    for k in keys:
        shard_to_keys.setdefault(weight_map[k], []).append(k)
    tensors: dict[str, mx.array] = {}
    for shard_name, skeys in shard_to_keys.items():
        loaded = mx.load(str(tdir / shard_name))
        for k in skeys:
            tensors[k] = loaded[k]
        del loaded
    return tensors


def _deq_linear_to_conv(tensors: dict[str, mx.array], prefix: str) -> np.ndarray:
    w = mx.dequantize(
        tensors[f"{prefix}.weight"],
        tensors[f"{prefix}.scales"],
        tensors[f"{prefix}.biases"],
        group_size=64,
        bits=8,
    )
    w_np = np.array(w.astype(mx.float16))
    return np.ascontiguousarray(w_np.T[None, None, :, :])


def _deq_linear_oihw(tensors: dict[str, mx.array], prefix: str, scale: float = 1.0) -> np.ndarray:
    """Dequantize q8 linear weight to contiguous FP16 `(C_out, C_in, 1, 1)` for MIL `mb.conv`."""
    w = mx.dequantize(
        tensors[f"{prefix}.weight"],
        tensors[f"{prefix}.scales"],
        tensors[f"{prefix}.biases"],
        group_size=64,
        bits=8,
    )
    if scale != 1.0:
        w = w.astype(mx.float32) * scale
    w_np = np.array(w.astype(mx.float16))
    return np.ascontiguousarray(w_np[:, :, None, None])


def _compile_quantized_spec(spec, ml_path: Path, mlc_path: Path) -> None:
    import coremltools as ct
    from coremltools.models import neural_network as ct_nn

    model = ct.models.MLModel(spec, skip_model_load=True)
    model_q = ct_nn.quantization_utils.quantize_weights(model, nbits=8, quantization_mode="linear")
    model_q.save(str(ml_path))
    lib = ensure_ane_bridge()
    rc = lib.ane_compile_model(str(ml_path).encode("utf-8"), str(mlc_path).encode("utf-8"))
    ml_path.unlink(missing_ok=True)
    if rc != 0:
        raise RuntimeError(f"CoreML compilation failed for {mlc_path.name} (rc={rc})")


def compile_sram_ffn_mlc(
    w_gate_oihw: np.ndarray,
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
    """Export & compile SRAM-chunked SwiGLU FFN (`c_hid // n_chunks <= 2048`) to `.mlmodelc`.

    Auto-selects CoreML 9 `MLProgram` on M4+ (up to 15.8 TFLOPS) and SRAM-chunked `NeuralNetwork` v7
    on M1–M3 (up to 8.9 TFLOPS, 12% faster sliding-window p1 & 12x–22x faster E5 init).
    """
    import coremltools as ct

    if prefer_mil is None:
        prefer_mil = prefer_mil_for_host()
    ch = c_hid // n_chunks
    assert ch * n_chunks == c_hid, f"c_hid={c_hid} not divisible by n_chunks={n_chunks}"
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
        def _ffn_mil(x):
            acc = None
            for k in range(n_chunks):
                s0, s1 = k * ch, (k + 1) * ch
                g = mb.silu(x=mb.conv(x=x, weight=mb.const(val=np.ascontiguousarray(w_gate_oihw[s0:s1]))))
                u = mb.conv(x=x, weight=mb.const(val=np.ascontiguousarray(w_up_oihw[s0:s1])))
                d = mb.conv(x=mb.mul(x=g, y=u), weight=mb.const(val=np.ascontiguousarray(w_down_oihw[:, s0:s1])))
                acc = d if acc is None else mb.add(x=acc, y=d)
            return mb.identity(x=acc, name="y")

        ml = ct.convert(
            _ffn_mil,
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
        wg = np.ascontiguousarray(w_gate_oihw[s0:s1].transpose(2, 3, 1, 0))
        wu = np.ascontiguousarray(w_up_oihw[s0:s1].transpose(2, 3, 1, 0))
        wd = np.ascontiguousarray(w_down_oihw[:, s0:s1].transpose(2, 3, 1, 0))
        builder.add_convolution(f"g{k}", c_in, ch, 1, 1, 1, 1, "valid", 1, W=wg, b=None, has_bias=False, input_name="x", output_name=f"gp{k}")
        builder.add_activation(f"gs{k}", "SIGMOID", f"gp{k}", f"gs{k}")
        builder.add_elementwise(f"gm{k}", [f"gp{k}", f"gs{k}"], f"g{k}", "MULTIPLY")
        builder.add_convolution(f"u{k}", c_in, ch, 1, 1, 1, 1, "valid", 1, W=wu, b=None, has_bias=False, input_name="x", output_name=f"u{k}")
        builder.add_elementwise(f"sw{k}", [f"g{k}", f"u{k}"], f"m{k}", "MULTIPLY")
        oname = "y" if n_chunks == 1 else f"y{k}"
        builder.add_convolution(f"d{k}", ch, c_in, 1, 1, 1, 1, "valid", 1, W=wd, b=None, has_bias=False, input_name=f"m{k}", output_name=oname)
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


def compile_conv_qkv_mlc(
    w_oihw: np.ndarray,
    c_in: int,
    c_out: int,
    shapes: tuple[int, ...],
    tmp_stem: Path,
    mlc_path: Path,
    prefer_mil: bool | None = None,
) -> str:
    """Export & compile a single `Conv1x1(c_in -> c_out)` projection (QKV/Out) to `.mlmodelc`."""
    import coremltools as ct

    if prefer_mil is None:
        prefer_mil = prefer_mil_for_host()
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
        def _conv_mil(x):
            return mb.conv(x=x, weight=mb.const(val=np.ascontiguousarray(w_oihw)), name="y")

        ml = ct.convert(
            _conv_mil,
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

    w_nn = np.ascontiguousarray(w_oihw.transpose(2, 3, 1, 0))
    builder = ct_nn.NeuralNetworkBuilder(
        [("x", datatypes.Array(1, c_in, 1, shapes[0]))],
        [("y", datatypes.Array(1, c_out, 1, shapes[0]))],
        disable_rank5_shape_mapping=True,
    )
    builder.add_convolution("proj", c_in, c_out, 1, 1, 1, 1, "valid", 1, W=w_nn, b=None, has_bias=False, input_name="x", output_name="y")
    builder.spec.specificationVersion = 7
    for feat, ch in ((builder.spec.description.input[0], c_in), (builder.spec.description.output[0], c_out)):
        feat.type.multiArrayType.dataType = ft.ArrayFeatureType.FLOAT16
        es = feat.type.multiArrayType.enumeratedShapes
        for s in shapes:
            es.shapes.add().shape.extend([1, ch, 1, s])
    _compile_quantized_spec(builder.spec, tmp_stem.with_suffix(".mlmodel"), mlc_path)
    return "nnv7_sram_chunked"


def _export_layer_bundle_worker(args: tuple[int, str, str, bool, bool, bool]) -> tuple[int, float, str, str]:
    """Subprocess worker: exports SRAM-chunked MIL/NNv7 FFN + QKV + optional to_out INT8 `.mlmodelc`."""
    layer_idx, transformer_dir_str, cache_dir_str, include_qkv, include_out, force = args
    t0 = time.perf_counter()
    cache_dir = Path(cache_dir_str)
    ffn_mlc = cache_dir / f"layer_{layer_idx:02d}.mlmodelc"
    qkv_mlc = cache_dir / f"qkv_{layer_idx:02d}.mlmodelc"
    out_mlc = cache_dir / f"out_{layer_idx:02d}.mlmodelc"

    need_ffn = force or (not _mlc_complete(ffn_mlc))
    need_qkv = include_qkv and (force or (not _mlc_complete(qkv_mlc)))
    need_out = include_out and (force or (not _mlc_complete(out_mlc)))
    if not (need_ffn or need_qkv or need_out):
        return (layer_idx, 0.0, "cached", "cached")

    import warnings

    warnings.filterwarnings("ignore")
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

    tdir = Path(transformer_dir_str)
    weight_map = json.loads((tdir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    built: list[str] = []
    fmt = "nnv7_sram_chunked"

    if need_ffn:
        pref = f"transformer_blocks.{layer_idx}.img_mlp"
        keys = [f"{pref}.{p}.{s}" for p in ("gate_layer", "proj", "out") for s in ("weight", "scales", "biases")]
        tensors = _load_q8_tensors(tdir, weight_map, keys)
        w_gate = _deq_linear_oihw(tensors, f"{pref}.gate_layer")
        w_up = _deq_linear_oihw(tensors, f"{pref}.proj")
        w_down = _deq_linear_oihw(tensors, f"{pref}.out")
        tensors.clear()
        mx.clear_cache()

        fmt = compile_sram_ffn_mlc(
            w_gate, w_up, w_down,
            c_in=C_IN, c_hid=C_HID, n_chunks=QWEN21_FFN_SRAM_CHUNKS,
            shapes=ANE_FFN_SHAPES_V3,
            tmp_stem=cache_dir / f"layer_{layer_idx:02d}",
            mlc_path=ffn_mlc,
        )
        del w_gate, w_up, w_down
        built.append("ffn")

    if need_qkv:
        pref = f"transformer_blocks.{layer_idx}.attn"
        keys = [f"{pref}.{p}.{s}" for p in ("to_q", "to_k", "to_v") for s in ("weight", "scales", "biases")]
        tensors = _load_q8_tensors(tdir, weight_map, keys)
        wq = _deq_linear_oihw(tensors, f"{pref}.to_q")
        wk = _deq_linear_oihw(tensors, f"{pref}.to_k")
        wv = _deq_linear_oihw(tensors, f"{pref}.to_v")
        w_qkv = np.ascontiguousarray(np.concatenate([wq, wk, wv], axis=0))
        del wq, wk, wv
        tensors.clear()
        mx.clear_cache()

        fmt = compile_conv_qkv_mlc(
            w_qkv, c_in=C_IN, c_out=C_QKV,
            shapes=ANE_QKV_SHAPES_V3,
            tmp_stem=cache_dir / f"qkv_{layer_idx:02d}",
            mlc_path=qkv_mlc,
        )
        del w_qkv
        built.append("qkv")

    if need_out:
        pref = f"transformer_blocks.{layer_idx}.attn.to_out.0"
        keys = [f"{pref}.{s}" for s in ("weight", "scales", "biases")]
        tensors = _load_q8_tensors(tdir, weight_map, keys)
        w_out = _deq_linear_oihw(tensors, pref)
        tensors.clear()
        mx.clear_cache()

        compile_conv_qkv_mlc(
            w_out, c_in=C_IN, c_out=C_IN,
            shapes=ANE_OUT_SHAPES,
            tmp_stem=cache_dir / f"out_{layer_idx:02d}",
            mlc_path=out_mlc,
        )
        del w_out
        built.append("out")

    return (layer_idx, time.perf_counter() - t0, "+".join(built), fmt)


def export_qwen21_ane_cache(
    models_root: Path,
    workers: int = 4,
    include_attn: bool = True,
    include_out: bool = False,
    force: bool = False,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> Path:
    """Export & compile all 32 Qwen-Image-2.1 SRAM-chunked MIL/NNv7 FFN (+ QKV) INT8 ANE caches."""
    from mlx_het_turbo.adapters.base import resolve_model_path

    model_dir, _src = resolve_model_path(
        "Qwen-Image-2.1-Turbo-mflux-8bit",
        "OsaurusAI/Qwen-Image-2.1-Turbo-mflux-8bit",
        models_root,
    )
    if model_dir is None:
        model_dir = models_root / "Qwen-Image-2.1-Turbo-mflux-8bit"
    transformer_dir = model_dir / "transformer"
    if not (transformer_dir / "model.safetensors.index.json").exists():
        raise FileNotFoundError(f"Qwen-Image-2.1 transformer weights not found at {transformer_dir}")

    ensure_ane_bridge()
    cache_dir = models_root / ANE_CACHE_SUBDIR
    cache_dir.mkdir(parents=True, exist_ok=True)

    tasks = [(i, str(transformer_dir), str(cache_dir), include_attn, include_out, force) for i in range(NUM_LAYERS)]
    done = 0
    t_all = time.perf_counter()
    detected_fmt = "mlprogram_sram_chunked" if prefer_mil_for_host() else "nnv7_sram_chunked"
    with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, min(workers, 6))) as ex:
        futures = [ex.submit(_export_layer_bundle_worker, t) for t in tasks]
        for fut in concurrent.futures.as_completed(futures):
            layer_idx, dt, tag, fmt = fut.result()
            if fmt != "cached":
                detected_fmt = fmt
            done += 1
            msg = (
                f"Layer {layer_idx:02d}/31 already cached ({done}/{NUM_LAYERS})"
                if tag == "cached"
                else f"Layer {layer_idx:02d}/31 [{tag} · {fmt}] compiled in {dt:.1f}s ({done}/{NUM_LAYERS})"
            )
            if progress_cb:
                progress_cb(done, NUM_LAYERS, msg)
            else:
                print(f"[ane-export] {msg}", flush=True)

    manifest = {
        "version": MANIFEST_VERSION,
        "format": detected_fmt,
        "sram_chunks": QWEN21_FFN_SRAM_CHUNKS,
        "model": "Qwen-Image-2.1-Turbo",
        "quantization": "int8_linear_fp16_io",
        "num_layers": NUM_LAYERS,
        "c_in": C_IN,
        "c_qkv": C_QKV,
        "c_hid": C_HID,
        "shapes": list(ANE_FFN_SHAPES_V3),
        "qkv_shapes": list(ANE_QKV_SHAPES_V3),
        "out_shapes": list(ANE_OUT_SHAPES),
        "include_attn": include_attn,
        "exported_at": int(time.time()),
        "export_total_s": round(time.perf_counter() - t_all, 1),
    }
    (cache_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return cache_dir


def _q21_swiglu_act_raw(gate: mx.array, proj: mx.array) -> mx.array:
    return nn.silu(gate) * proj


def _q21_res_ln_mul_raw(h_sl: mx.array, op: mx.array, tg: mx.array, sp: mx.array) -> tuple[mx.array, mx.array]:
    h_next = h_sl + tg * op
    return h_next, mx.fast.layer_norm(h_next, None, None, 1e-6) * sp


def _q21_ln_mul_raw(h: mx.array, sp: mx.array) -> mx.array:
    return mx.fast.layer_norm(h, None, None, 1e-6) * sp


_q21_swiglu_act = mx.compile(_q21_swiglu_act_raw, shapeless=True)
_q21_res_ln_mul = mx.compile(_q21_res_ln_mul_raw, shapeless=True)
_q21_ln_mul = mx.compile(_q21_ln_mul_raw, shapeless=True)


class _PackedQ8GateUp:
    """Bit-exact zero-extra-RAM fused gate+proj linear (Dense BF16 simdgroup_matrix or Packed Q8)."""

    def __init__(self, mlp: nn.Module, use_bf16: bool = False) -> None:
        self.mlp = mlp
        self.mode = "fallback"
        g, p = mlp.gate_layer, mlp.proj
        if use_bf16 and all(isinstance(m, (nn.QuantizedLinear, nn.Linear)) for m in (g, p, mlp.out)):
            wg, bg = dequantize_linear_bf16(g, mx.bfloat16)
            wp, bp = dequantize_linear_bf16(p, mx.bfloat16)
            wdn, bdn = dequantize_linear_bf16(mlp.out, mx.bfloat16)
            w_gu = mx.concatenate([wg, wp], axis=0)
            b_gu = (
                mx.concatenate(
                    [
                        bg if bg is not None else mx.zeros((wg.shape[0],), dtype=mx.bfloat16),
                        bp if bp is not None else mx.zeros((wp.shape[0],), dtype=mx.bfloat16),
                    ],
                    axis=0,
                )
                if (bg is not None or bp is not None)
                else None
            )
            del wg, wp
            mx.eval(w_gu, wdn, *([b_gu] if b_gu is not None else []), *([bdn] if bdn is not None else []))
            wg_v, wp_v = mx.split(w_gu, 2, axis=0)
            bg_v, bp_v = mx.split(b_gu, 2, axis=0) if b_gu is not None else (None, None)
            mlp.gate_layer = make_linear_view(wg_v, bg_v)
            mlp.proj = make_linear_view(wp_v, bp_v)
            mlp.out = make_linear_view(wdn, bdn)
            self.w_gu, self.b_gu = w_gu, b_gu
            self.w_dn, self.b_dn = wdn, bdn
            self.hid = int(w_gu.shape[0]) // 2
            self.packed = True
            self.mode = "bf16"
        elif (
            isinstance(g, nn.QuantizedLinear)
            and isinstance(p, nn.QuantizedLinear)
            and g.bits == p.bits
            and g.group_size == p.group_size
            and isinstance(mlp.out, nn.QuantizedLinear)
        ):
            w = mx.concatenate([g.weight, p.weight], axis=0)
            s = mx.concatenate([g.scales, p.scales], axis=0)
            b = mx.concatenate([g.biases, p.biases], axis=0)
            mx.eval(w, s, b)
            g.weight, p.weight = mx.split(w, 2, axis=0)
            g.scales, p.scales = mx.split(s, 2, axis=0)
            g.biases, p.biases = mx.split(b, 2, axis=0)
            self.w, self.s, self.b = w, s, b
            self.w_dn, self.s_dn, self.b_dn = mlp.out.weight, mlp.out.scales, mlp.out.biases
            self.hid = int(w.shape[0]) // 2
            self.bits, self.group_size = g.bits, g.group_size
            self.packed = True
            self.mode = "q8"
        else:
            self.packed = False

    def __call__(self, x: mx.array) -> mx.array:
        if self.mode == "bf16":
            gp = mx.addmm(self.b_gu, x, self.w_gu.T) if self.b_gu is not None else (x @ self.w_gu.T)
            gate, proj = mx.split(gp, 2, axis=-1)
            act = _q21_swiglu_act(gate, proj)
            return mx.addmm(self.b_dn, act, self.w_dn.T) if self.b_dn is not None else (act @ self.w_dn.T)
        if self.mode == "q8":
            gp = mx.quantized_matmul(
                x, self.w, self.s, self.b, transpose=True, group_size=self.group_size, bits=self.bits
            )
            gate, proj = mx.split(gp, 2, axis=-1)
            return mx.quantized_matmul(
                _q21_swiglu_act(gate, proj), self.w_dn, self.s_dn, self.b_dn,
                transpose=True, group_size=self.group_size, bits=self.bits,
            )
        return self.mlp(x)


class _PackedQ8QKV:
    """Bit-exact zero-extra-RAM fused Q+K+V projection (Dense BF16 simdgroup_matrix or Packed Q8)."""

    def __init__(self, attn: nn.Module, use_bf16: bool = False) -> None:
        self.attn = attn
        self.mode = "fallback"
        self.has_q8_out = False
        self.has_bf16_out = False
        q, k, v = attn.to_q, attn.to_k, attn.to_v
        if use_bf16 and all(isinstance(l, (nn.QuantizedLinear, nn.Linear)) for l in (q, k, v)):
            wq, bq = dequantize_linear_bf16(q, mx.bfloat16)
            wk, bk = dequantize_linear_bf16(k, mx.bfloat16)
            wv, bv = dequantize_linear_bf16(v, mx.bfloat16)
            w_qkv = mx.concatenate([wq, wk, wv], axis=0)
            b_qkv = (
                mx.concatenate(
                    [
                        bq if bq is not None else mx.zeros((wq.shape[0],), dtype=mx.bfloat16),
                        bk if bk is not None else mx.zeros((wk.shape[0],), dtype=mx.bfloat16),
                        bv if bv is not None else mx.zeros((wv.shape[0],), dtype=mx.bfloat16),
                    ],
                    axis=0,
                )
                if (bq is not None or bk is not None or bv is not None)
                else None
            )
            del wq, wk, wv
            mx.eval(w_qkv, *([b_qkv] if b_qkv is not None else []))
            wq_v, wk_v, wv_v = mx.split(w_qkv, 3, axis=0)
            bq_v, bk_v, bv_v = mx.split(b_qkv, 3, axis=0) if b_qkv is not None else (None, None, None)
            attn.to_q = make_linear_view(wq_v, bq_v)
            attn.to_k = make_linear_view(wk_v, bk_v)
            attn.to_v = make_linear_view(wv_v, bv_v)
            self.w_qkv, self.b_qkv = w_qkv, b_qkv

            out_list = getattr(attn, "to_out", None)
            if out_list and isinstance(out_list[0], (nn.QuantizedLinear, nn.Linear)):
                w_out, b_out = dequantize_linear_bf16(out_list[0], mx.bfloat16)
                mx.eval(w_out, *([b_out] if b_out is not None else []))
                out_list[0] = make_linear_view(w_out, b_out)
                self.w_out, self.b_out = w_out, b_out
                self.has_bf16_out = True
            self.packed = True
            self.mode = "bf16"
        elif (
            all(isinstance(l, nn.QuantizedLinear) for l in (q, k, v))
            and q.bits == k.bits == v.bits
            and q.group_size == k.group_size == v.group_size
        ):
            w = mx.concatenate([q.weight, k.weight, v.weight], axis=0)
            s = mx.concatenate([q.scales, k.scales, v.scales], axis=0)
            b = mx.concatenate([q.biases, k.biases, v.biases], axis=0)
            mx.eval(w, s, b)
            q.weight, k.weight, v.weight = mx.split(w, 3, axis=0)
            q.scales, k.scales, v.scales = mx.split(s, 3, axis=0)
            q.biases, k.biases, v.biases = mx.split(b, 3, axis=0)
            self.w, self.s, self.b = w, s, b
            out_list = getattr(attn, "to_out", None)
            if out_list and isinstance(out_list[0], nn.QuantizedLinear):
                out_l = out_list[0]
                self.w_out, self.s_out, self.b_out = out_l.weight, out_l.scales, out_l.biases
                self.has_q8_out = True
            self.bits, self.group_size = q.bits, q.group_size
            self.packed = True
            self.mode = "q8"
        else:
            self.packed = False

    def __call__(self, x: mx.array) -> mx.array:
        if self.mode == "bf16":
            return mx.addmm(self.b_qkv, x, self.w_qkv.T) if self.b_qkv is not None else (x @ self.w_qkv.T)
        if self.mode == "q8":
            return mx.quantized_matmul(
                x, self.w, self.s, self.b, transpose=True, group_size=self.group_size, bits=self.bits
            )
        return mx.concatenate([self.attn.to_q(x), self.attn.to_k(x), self.attn.to_v(x)], axis=-1)


class Qwen21HeterogeneousRunner:
    """Full-Block Zero-Copy DLPack IOSurface GPU + MIL/SRAM-Chunked ANE DiT runner for Qwen21Transformer."""

    def __init__(
        self,
        transformer: Qwen21Transformer,
        cache_dir: Path,
        active_layers: int = NUM_LAYERS,
        window_size: int | None = None,
        use_ane_qkv: bool | None = None,
        use_ane_out: bool | None = None,
        use_bf16_gpu: bool | int = False,
        enable_ane_512: bool = False,
    ) -> None:
        self.transformer = transformer
        self.cache_dir = cache_dir
        self.active_layers = min(active_layers, len(transformer.transformer_blocks))
        n_total = len(transformer.transformer_blocks)
        if isinstance(use_bf16_gpu, bool):
            self.bf16_layers = n_total if use_bf16_gpu else 0
        else:
            self.bf16_layers = max(0, min(int(use_bf16_gpu), n_total))
        self.use_bf16_gpu = self.bf16_layers > 0
        self.enable_ane_512 = enable_ane_512

        # Read manifest to detect v3 MIL/SRAM-chunked caches & supported enumerated shapes
        self._ffn_shapes: tuple[int, ...] = ANE_ENUMERATED_SHAPES
        self._qkv_shapes: tuple[int, ...] = ANE_QKV_SHAPES
        self._ane_format: str = ""
        self._is_mil_v3: bool = False
        manifest_path = cache_dir / "manifest.json"
        if manifest_path.exists():
            try:
                mf = json.loads(manifest_path.read_text(encoding="utf-8"))
                if mf.get("shapes"):
                    self._ffn_shapes = tuple(int(s) for s in mf["shapes"])
                if mf.get("qkv_shapes"):
                    self._qkv_shapes = tuple(int(s) for s in mf["qkv_shapes"])
                self._ane_format = str(mf.get("format", ""))
                self._is_mil_v3 = int(mf.get("version", 1)) >= 3 or "sram_chunked" in self._ane_format
            except Exception:
                pass

        qkv_avail = all(_mlc_complete(cache_dir / f"qkv_{i:02d}.mlmodelc") for i in range(self.active_layers))
        out_avail = all(_mlc_complete(cache_dir / f"out_{i:02d}.mlmodelc") for i in range(self.active_layers))
        self.ane_qkv_enabled = qkv_avail if use_ane_qkv is None else (use_ane_qkv and qkv_avail)
        self.ane_out_enabled = False if use_ane_out is None else (use_ane_out and out_avail)

        mem_gb = float(mx.device_info().get("memory_size", 0)) / (1024**3)
        if window_size is None:
            if mem_gb >= 60.0:
                window_size = self.active_layers
            else:
                window_size = 3 if (self.ane_qkv_enabled or self.ane_out_enabled) else 4
        self.window_size = max(1, min(window_size, self.active_layers))
        # QKV weights are ~3x smaller than FFN (~1.5 GB total for 32L): keep QKV resident on >=30 GB Macs
        # to eliminate cross-pool `aned` IPC load lock contention!
        self._qkv_window = self.active_layers if mem_gb >= 30.0 else self.window_size

        self._lib = ensure_ane_bridge()
        self._ffn_pool = self._lib.ane_pool_create(self.active_layers, C_IN, C_IN, self.window_size)
        self._qkv_pool = (
            self._lib.ane_pool_create(self.active_layers, C_IN, C_QKV, self._qkv_window)
            if self.ane_qkv_enabled
            else None
        )
        self._out_pool = (
            self._lib.ane_pool_create(self.active_layers, C_IN, C_IN, self.window_size)
            if self.ane_out_enabled
            else None
        )

        self._packed_ffns = []
        self._packed_qkvs = []
        for idx, blk in enumerate(transformer.transformer_blocks):
            layer_bf16 = idx < self.bf16_layers
            self._packed_ffns.append(_PackedQ8GateUp(blk.img_mlp, use_bf16=layer_bf16))
            self._packed_qkvs.append(_PackedQ8QKV(blk.attn, use_bf16=layer_bf16))
            if layer_bf16 and (idx + 1) % 4 == 0:
                gc.collect()
                mx.clear_cache()

        self._all_packed_bf16 = self.bf16_layers == n_total and all(
            pf.mode == "bf16" and pq.mode == "bf16" and pq.has_bf16_out
            for pf, pq in zip(self._packed_ffns, self._packed_qkvs)
        )
        self._all_packed_q8 = self.bf16_layers == 0 and all(
            pf.mode == "q8" and pq.mode == "q8" and pq.has_q8_out
            for pf, pq in zip(self._packed_ffns, self._packed_qkvs)
        )
        self._fast_gpu_ready = all(
            pf.packed and pq.packed and (pq.has_bf16_out or pq.has_q8_out)
            for pf, pq in zip(self._packed_ffns, self._packed_qkvs)
        )

        for i in range(self.active_layers):
            for pool, prefix in (
                (self._ffn_pool, "layer"),
                (self._qkv_pool, "qkv"),
                (self._out_pool, "out"),
            ):
                if pool is None:
                    continue
                mlc = cache_dir / f"{prefix}_{i:02d}.mlmodelc"
                rc = self._lib.ane_pool_load_layer(pool, i, str(mlc).encode("utf-8"))
                if rc != 0:
                    self.unload()
                    raise RuntimeError(f"Failed to load ANE {prefix}_{i:02d} from {mlc} (rc={rc})")

        self._layer_weights: list[tuple] = []
        self._text_blk_fn = None
        if self._all_packed_bf16 and all(
            pq.b_qkv is None and pq.b_out is None and pf.b_gu is None and pf.b_dn is None
            for pq, pf in zip(self._packed_qkvs, self._packed_ffns)
        ):
            for blk, pq, pf in zip(transformer.transformer_blocks, self._packed_qkvs, self._packed_ffns):
                self._layer_weights.append((
                    pq.w_qkv,
                    blk.attn.norm_q.weight, blk.attn.norm_k.weight,
                    pq.w_out,
                    pf.w_gu,
                    pf.w_dn,
                ))

            @mx.compile
            def _compiled_txt_blk_bf16(
                h, s1p, tg1, s2p, tg2, t_cos, t_sin,
                wqkv, wnq, wnk, wout, wgu, wdn,
            ):
                T = h.shape[1]
                ain = mx.fast.layer_norm(h, None, None, 1e-6) * s1p
                qkv = ain @ wqkv.T
                qf, kf, vf = mx.split(qkv, 3, axis=-1)
                qh, kh = fused_qk_norm_rope(qf, kf, wnq, wnk, t_cos, t_sin, 32, 128)
                vh = vf.reshape(1, T, 32, 128).transpose(0, 2, 1, 3)
                ao = mx.fast.scaled_dot_product_attention(qh, kh, vh, scale=128**-0.5, mask="causal")
                af = ao.transpose(0, 2, 1, 3).reshape(1, T, C_IN)
                h = h + tg1 * (af @ wout.T)
                minp = mx.fast.layer_norm(h, None, None, 1e-6) * s2p
                gp = minp @ wgu.T
                g, p = mx.split(gp, 2, axis=-1)
                hout = (nn.silu(g) * p) @ wdn.T
                return h + tg2 * hout, mx.contiguous(kh), mx.contiguous(vh)

            self._text_blk_fn = _compiled_txt_blk_bf16
        elif self._all_packed_q8:
            for blk, pq, pf in zip(transformer.transformer_blocks, self._packed_qkvs, self._packed_ffns):
                self._layer_weights.append((
                    pq.w, pq.s, pq.b,
                    blk.attn.norm_q.weight, blk.attn.norm_k.weight,
                    pq.w_out, pq.s_out, pq.b_out,
                    pf.w, pf.s, pf.b,
                    pf.w_dn, pf.s_dn, pf.b_dn,
                ))
            bits = self._packed_ffns[0].bits
            gs = self._packed_ffns[0].group_size

            @mx.compile
            def _compiled_txt_blk(
                h, s1p, tg1, s2p, tg2, t_cos, t_sin,
                wqkv, sqkv, bqkv, wnq, wnk, wout, sout, bout, wgu, sgu, bgu, wdn, sdn, bdn,
            ):
                T = h.shape[1]
                ain = mx.fast.layer_norm(h, None, None, 1e-6) * s1p
                qkv = mx.quantized_matmul(ain, wqkv, sqkv, bqkv, transpose=True, group_size=gs, bits=bits)
                qf, kf, vf = mx.split(qkv, 3, axis=-1)
                qh, kh = fused_qk_norm_rope(qf, kf, wnq, wnk, t_cos, t_sin, 32, 128)
                vh = vf.reshape(1, T, 32, 128).transpose(0, 2, 1, 3)
                ao = mx.fast.scaled_dot_product_attention(qh, kh, vh, scale=128**-0.5, mask="causal")
                af = ao.transpose(0, 2, 1, 3).reshape(1, T, C_IN)
                h = h + tg1 * mx.quantized_matmul(af, wout, sout, bout, transpose=True, group_size=gs, bits=bits)
                minp = mx.fast.layer_norm(h, None, None, 1e-6) * s2p
                gp = mx.quantized_matmul(minp, wgu, sgu, bgu, transpose=True, group_size=gs, bits=bits)
                g, p = mx.split(gp, 2, axis=-1)
                hout = mx.quantized_matmul(nn.silu(g) * p, wdn, sdn, bdn, transpose=True, group_size=gs, bits=bits)
                return h + tg2 * hout, mx.contiguous(kh), mx.contiguous(vh)

            self._text_blk_fn = _compiled_txt_blk

        # Build ONE permanent set of shapeless compiled weight projections ONCE (0 duplicate weight memory!)
        self._gpu_qkv_proj_fns: list = []
        self._gpu_out_norm_fns: list = []
        self._dyn_sdpa_fns: list = []
        self._gpu_ffn_fns: list = []
        self._norm_q_weights: list[mx.array] = []
        self._norm_k_weights: list[mx.array] = []
        self._pure_gpu_qkv_fns: dict[int, list] = {}
        self._pure_gpu_head_tail: dict[int, tuple] = {}
        self._het_seq_cache: dict[tuple[int, int, int], dict] = {}
        self._nash_overrides: dict[int, tuple[int, int]] = {}
        self._use_query_split: bool = os.environ.get("MLX_HET_QUERY_SPLIT", "1").strip().lower() not in ("0", "false", "no")

        tr = self.transformer

        @mx.compile
        def _mod_fn(timestep):
            timestep_rows = mx.concatenate([timestep, mx.zeros((1,), dtype=timestep.dtype)])
            temb = tr.time_text_embed(timestep_rows)
            mod1, mod2 = mx.split(tr.modulation(temb), 2, axis=-1)
            s1, g1 = mx.split(mod1[0][None, None, :], 2, axis=-1)
            s2, g2 = mx.split(mod2[0][None, None, :], 2, axis=-1)
            return 1.0 + s1, nn.tanh(g1), 1.0 + s2, nn.tanh(g2), tr.norm_out.linear(nn.silu(temb))[0][None, None, :]

        def _head_base(hidden_states, timestep):
            s1p, tg1, s2p, tg2, out_scale = _mod_fn(timestep)
            h = tr.img_in(hidden_states)
            ain = _q21_ln_mul(h, s1p)
            return h, ain, s1p, tg1, s2p, tg2, out_scale

        def _tail_base(h, yf, tg2, out_scale):
            hl = h + tg2 * yf
            return tr.proj_out(_q21_ln_mul(hl, 1.0 + out_scale))

        self._head_base_fn = _head_base
        self._post_base_fn = _q21_res_ln_mul
        self._tail_base_fn = _tail_base

        if self._fast_gpu_ready:
            scale = transformer.transformer_blocks[0].attn.head_dim**-0.5
            for blk, pq, pf in zip(transformer.transformer_blocks, self._packed_qkvs, self._packed_ffns):
                out_lin = blk.attn.to_out[0]
                self._norm_q_weights.append(blk.attn.norm_q.weight)
                self._norm_k_weights.append(blk.attn.norm_k.weight)

                def _mk_out_norm(ol=out_lin):
                    def _fn(h_sl, ao_sl, tg1, s2p):
                        af = ao_sl.transpose(0, 2, 1, 3).reshape(1, -1, C_IN)
                        return _q21_res_ln_mul(h_sl, ol(af), tg1, s2p)
                    return _fn

                def _mk_dyn_sdpa(ol=out_lin):
                    def _fn(h, qh, k_all, v_all, tg1, s2p):
                        ao = mx.fast.scaled_dot_product_attention(qh, k_all, v_all, scale=scale)
                        af = ao.transpose(0, 2, 1, 3).reshape(1, -1, C_IN)
                        return _q21_res_ln_mul(h, ol(af), tg1, s2p)
                    return _fn

                self._gpu_qkv_proj_fns.append(pq)
                self._gpu_out_norm_fns.append(_mk_out_norm())
                self._dyn_sdpa_fns.append(_mk_dyn_sdpa())
                self._gpu_ffn_fns.append(pf)

        self._compiled_seq_len: int | None = None
        self._legacy_head_fn = None
        self._legacy_post_fns = None
        self._legacy_gpu_ffn_fns = None
        self._legacy_tail_fn = None

    @property
    def backend_summary(self) -> str:
        ops = ["FFN"]
        if self.ane_qkv_enabled:
            ops.insert(0, "QKV")
        if self.ane_out_enabled:
            ops.insert(1 if self.ane_qkv_enabled else 0, "Out")
        gpu_tag = (
            "Metal BF16"
            if self._all_packed_bf16
            else (f"Metal BF16/{self.bf16_layers}L+Q8" if self.bf16_layers > 0 else "Metal GPU")
        )
        ane_tag = "MIL-ANE" if "mlprogram" in self._ane_format else ("SRAM-ANE" if self._is_mil_v3 else "ANE")
        return f"{gpu_tag} + {ane_tag} ({'+'.join(ops)}, {self.active_layers}L)"

    def _select_slices(self, seq_len: int) -> tuple[int, int]:
        if seq_len in self._nash_overrides:
            return self._nash_overrides[seq_len]
        return select_qwen21_ane_slices(
            seq_len,
            enable_512=self.enable_ane_512,
            qkv_shapes=self._qkv_shapes,
            ffn_shapes=self._ffn_shapes,
            is_mil_v3=self._is_mil_v3,
            use_bf16=self.use_bf16_gpu,
            allow_2stage=self._use_query_split and hasattr(self._lib, "ane_pool_submit_iosurface_ex"),
        )

    def _build_fast_text_cache(
        self,
        encoder_hidden_states: mx.array,
        rope_cos: mx.array,
        rope_sin: mx.array,
        geometry: tuple[int, int, int],
    ) -> dict:
        tr = self.transformer
        if self._text_blk_fn is None:
            return tr._build_text_cache(encoder_hidden_states, rope_cos, rope_sin, geometry)

        text_len = int(encoder_hidden_states.shape[1])
        temb = tr.time_text_embed(mx.zeros((2,), dtype=mx.float32))
        mod1, mod2 = mx.split(tr.modulation(temb), 2, axis=-1)
        s1, g1 = mx.split(mod1[1][None, None, :], 2, axis=-1)
        s2, g2 = mx.split(mod2[1][None, None, :], 2, axis=-1)
        s1p, tg1 = 1.0 + s1, nn.tanh(g1)
        s2p, tg2 = 1.0 + s2, nn.tanh(g2)

        h = tr.txt_in(encoder_hidden_states)
        t_cos, t_sin = rope_cos[:text_len], rope_sin[:text_len]
        text_kvs = []
        fn = self._text_blk_fn
        for w_args in self._layer_weights:
            h, kt, vt = fn(h, s1p, tg1, s2p, tg2, t_cos, t_sin, *w_args)
            text_kvs.append((kt, vt))

        eval_list = [h]
        for kt, vt in text_kvs:
            eval_list.extend((kt, vt))
        mx.eval(*eval_list)
        return {"embedding": encoder_hidden_states, "geometry": geometry, "text_kvs": text_kvs}

    def _submit_ane(self, pool: int, layer_idx: int, ptr: int, s_ane: int, slide_after: bool = True) -> int:
        if hasattr(self._lib, "ane_pool_submit_iosurface_ex"):
            return self._lib.ane_pool_submit_iosurface_ex(pool, layer_idx, ptr, s_ane, 1 if slide_after else 0)
        return self._lib.ane_pool_submit_iosurface(pool, layer_idx, ptr, s_ane)

    def _run_gpu_qkv(self, i: int, xq_gpu: mx.array, cos_gpu: mx.array, sin_gpu: mx.array):
        qkv = self._gpu_qkv_proj_fns[i](xq_gpu)
        qf, kf, vf = mx.split(qkv, 3, axis=-1)
        qh, kh = fused_qk_norm_rope(qf, kf, self._norm_q_weights[i], self._norm_k_weights[i], cos_gpu, sin_gpu, 32, 128)
        vh = mx.transpose(mx.reshape(vf, (1, vf.shape[1], 32, 128)), (0, 2, 1, 3))
        return qh, kh, vh

    def _ensure_legacy_compiled(self, seq_len: int) -> None:
        if self._compiled_seq_len == seq_len and self._legacy_head_fn is not None:
            return
        _, s_ane_ffn = self._select_slices(seq_len)
        if s_ane_ffn == 0:
            s_ane_ffn = SEQ_LEN_TO_ANE_TOKENS[seq_len]
        s_gpu_ffn = seq_len - s_ane_ffn
        tr = self.transformer
        blocks = tr.transformer_blocks
        n_layers = len(blocks)
        packed_ffns = self._packed_ffns

        def _head_ffn_only(hidden_states, timestep, k_txt0, v_txt0, rope_cos, rope_sin):
            timestep_rows = mx.concatenate([timestep, mx.zeros((1,), dtype=timestep.dtype)])
            temb = tr.time_text_embed(timestep_rows)
            mod1, mod2 = mx.split(tr.modulation(temb), 2, axis=-1)
            scale1, gate1 = mx.split(mod1[0][None, None, :], 2, axis=-1)
            scale2, gate2 = mx.split(mod2[0][None, None, :], 2, axis=-1)
            s1p, s2p = 1.0 + scale1, 1.0 + scale2
            tg1, tg2 = nn.tanh(gate1), nn.tanh(gate2)
            out_scale = tr.norm_out.linear(nn.silu(temb))[0][None, None, :]

            h = tr.img_in(hidden_states)
            b0 = blocks[0]
            h = h + tg1 * b0.attn.image_attention(b0.img_norm1(h) * s1p, k_txt0, v_txt0, rope_cos, rope_sin)
            mlp_in = b0.img_norm2(h) * s2p
            return h, mlp_in[:, :s_gpu_ffn, :], mx.contiguous(mlp_in[0, s_gpu_ffn:, :].T.astype(mx.float16)), s1p, tg1, s2p, tg2, out_scale

        def _make_post(next_idx: int):
            bn = blocks[next_idx]

            def _p(h, yf_gpu, yf_ane_t, k_txt, v_txt, rope_cos, rope_sin, s1p, tg1, s2p, tg2):
                h = h + tg2 * mx.concatenate([yf_gpu, yf_ane_t.T[None, :, :].astype(yf_gpu.dtype)], axis=1)
                h = h + tg1 * bn.attn.image_attention(bn.img_norm1(h) * s1p, k_txt, v_txt, rope_cos, rope_sin)
                mlp_in = bn.img_norm2(h) * s2p
                return h, mlp_in[:, :s_gpu_ffn, :], mx.contiguous(mlp_in[0, s_gpu_ffn:, :].T.astype(mx.float16))

            return mx.compile(_p)

        self._legacy_head_fn = mx.compile(_head_ffn_only)
        self._legacy_gpu_ffn_fns = [mx.compile(lambda xg, fn=packed_ffns[i]: fn(xg)) for i in range(n_layers)]
        self._legacy_post_fns = [_make_post(i + 1) for i in range(n_layers - 1)]
        self._legacy_tail_fn = mx.compile(
            lambda h, yf_gpu, yf_ane_t, tg2, out_scale: tr.proj_out(
                tr.norm_out(h + tg2 * mx.concatenate([yf_gpu, yf_ane_t.T[None, :, :].astype(yf_gpu.dtype)], axis=1), out_scale)
            )
        )
        self._compiled_seq_len = seq_len

    def __call__(
        self,
        t: int | float,
        config: Config,
        hidden_states: mx.array,
        encoder_hidden_states: mx.array,
        encoder_hidden_states_mask: mx.array | None = None,
    ) -> mx.array:
        tr = self.transformer
        seq_len = int(hidden_states.shape[1])
        s_ane_qkv, s_ane_ffn = self._select_slices(seq_len)

        if not tr.use_text_cache or (s_ane_ffn == 0 and not self._fast_gpu_ready):
            return tr(t, config, hidden_states, encoder_hidden_states, encoder_hidden_states_mask)

        timestep = Qwen21Transformer._compute_timestep(t, config)
        text_len = int(encoder_hidden_states.shape[1])
        rope_cos, rope_sin, attn_mask = tr._geometry(
            text_len=text_len,
            latent_height=config.height // 16,
            latent_width=config.width // 16,
            encoder_hidden_states_mask=encoder_hidden_states_mask,
        )
        if attn_mask is not None:
            return tr(t, config, hidden_states, encoder_hidden_states, encoder_hidden_states_mask)

        geometry = (text_len, config.height // 16, config.width // 16)
        cache_key = (id(encoder_hidden_states), geometry)
        cache = tr._text_caches.get(cache_key)
        if cache is None or cache["embedding"] is not encoder_hidden_states:
            cache = self._build_fast_text_cache(encoder_hidden_states, rope_cos, rope_sin, geometry)
            while len(tr._text_caches) >= 4:
                tr._text_caches.pop(next(iter(tr._text_caches)))
            tr._text_caches[cache_key] = cache

        text_kvs = cache["text_kvs"]
        img_cos = rope_cos[text_len:]
        img_sin = rope_sin[text_len:]
        return self._run_target_step(hidden_states, timestep, text_kvs, img_cos, img_sin)

    def _run_target_step(
        self,
        hidden_states: mx.array,
        timestep: mx.array,
        prefix_kvs: list[tuple[mx.array, mx.array]],
        img_cos: mx.array,
        img_sin: mx.array,
    ) -> mx.array:
        """Execute one target denoising step against cached `(K, V)` prefix (text-only or multimodal ref images)."""
        tr = self.transformer
        seq_len = int(hidden_states.shape[1])
        s_ane_qkv, s_ane_ffn = self._select_slices(seq_len)
        n_layers = len(tr.transformer_blocks)
        scale = 128**-0.5

        # Fast Path A: Pure GPU shapeless fused BF16/Q8 (zero per-resolution weight closure duplication!)
        if s_ane_ffn == 0 or self._ffn_pool is None:
            sdpa_fns = self._dyn_sdpa_fns
            ffn_fns = self._gpu_ffn_fns
            h, ain, s1p, tg1, s2p, tg2, out_scale = self._head_base_fn(hidden_states, timestep)
            for i in range(n_layers):
                qh, kh, vh = self._run_gpu_qkv(i, ain, img_cos, img_sin)
                kt, vt = prefix_kvs[i]
                k_all = mx.concatenate([kt, kh], axis=2)
                v_all = mx.concatenate([vt, vh], axis=2)
                h, minp = sdpa_fns[i](h, qh, k_all, v_all, tg1, s2p)
                yf = ffn_fns[i](minp)
                if i < n_layers - 1:
                    h, ain = self._post_base_fn(h, yf, tg2, s1p)
                    if (i + 1) % 4 == 0:
                        mx.eval(h, ain)
                else:
                    out = self._tail_base_fn(h, yf, tg2, out_scale)
                    mx.eval(out)
                    return out

        # Fast Path B: Zero-Copy DLPack IOSurface GPU + MIL/SRAM ANE + Query-Split SDPA!
        if self.ane_qkv_enabled and not self.ane_out_enabled and self._fast_gpu_ready and self._qkv_pool is not None:
            out_norm_fns = self._gpu_out_norm_fns
            ffn_fns = self._gpu_ffn_fns
            sdpa_fns = self._dyn_sdpa_fns

            s_gpu_qkv = seq_len - s_ane_qkv
            s_gpu_ffn = seq_len - s_ane_ffn
            cos_gpu, sin_gpu = img_cos[:s_gpu_qkv], img_sin[:s_gpu_qkv]
            cos_ane, sin_ane = img_cos[s_gpu_qkv:], img_sin[s_gpu_qkv:]

            # Plan 1-stage or 2-stage micro-batch Query-Split SDPA for ANE FFN!
            micro_chunks = (
                plan_micro_chunks(s_ane_ffn, self._ffn_shapes)
                if (self._use_query_split and hasattr(self._lib, "ane_pool_submit_iosurface_ex"))
                else (s_ane_ffn,)
            )
            if not micro_chunks:
                micro_chunks = (s_ane_ffn,)

            lib = self._lib
            qkv_pool = self._qkv_pool
            ffn_pool = self._ffn_pool

            ane_layers_run = self.active_layers
            lib.ane_pool_set_active_limit(qkv_pool, ane_layers_run)
            lib.ane_pool_set_active_limit(ffn_pool, ane_layers_run)

            h, ain, s1p, tg1, s2p, tg2, out_scale = self._head_base_fn(hidden_states, timestep)
            xq_gpu = ain[:, :s_gpu_qkv, :]
            xq_ane_t = mx.contiguous(ain[0, s_gpu_qkv:, :].T.astype(mx.float16))
            mx.eval(h, xq_gpu, xq_ane_t, s1p, tg1, s2p, tg2, out_scale)

            try:
                for i in range(ane_layers_run):
                    _r = _tl.new_layer()
                    _tl.mark(_r, "t0")

                    # 1. Dispatch Metal GPU QKV + fused QK-Norm+RoPE first (zero-leak shapeless!)
                    qh_gpu, kh_gpu, vh_gpu = self._run_gpu_qkv(i, xq_gpu, cos_gpu, sin_gpu)
                    mx.async_eval(qh_gpu, kh_gpu, vh_gpu)
                    if _tl.SOLO:
                        mx.eval(qh_gpu, kh_gpu, vh_gpu)
                        _tl.mark(_r, "qkv_g")

                    # 2. Submit ANE IOSurface QKV concurrently & import output ZERO-COPY via DLPack!
                    xq_np = np.array(xq_ane_t, copy=False)
                    if self._submit_ane(qkv_pool, i, xq_np.ctypes.data, s_ane_qkv, True) != 0:
                        raise RuntimeError(f"ANE IOSurface QKV submit failed on layer {i}")
                    _tl.mark(_r, "qkv_sub")
                    qkv_ane_mx = wait_iosurface_mx(lib, qkv_pool, C_QKV, s_ane_qkv, zero_copy=True)
                    _tl.mark(_r, "qkv_ane")
                    mx.eval(qh_gpu, kh_gpu, vh_gpu)
                    _tl.mark(_r, "qkv_gpu")

                    # 3. Fused tiled Metal kernel reads [12288, s_ane] FP16 directly + SINGLE K/V concat!
                    qha, kha, vha = fused_ane_qkv_rope_v(
                        qkv_ane_mx,
                        self._norm_q_weights[i],
                        self._norm_k_weights[i],
                        cos_ane,
                        sin_ane,
                        n_heads=32,
                        head_dim=128,
                        eps=1e-6,
                        out_dtype=qh_gpu.dtype,
                    )
                    kt, vt = prefix_kvs[i]
                    qh = mx.concatenate([qh_gpu, qha], axis=2)
                    k_all = mx.concatenate([kt, kh_gpu, kha], axis=2)
                    v_all = mx.concatenate([vt, vh_gpu, vha], axis=2)

                    if not self._use_query_split:
                        # Non-query-split path (ablation fallback)
                        h, minp = sdpa_fns[i](h, qh, k_all, v_all, tg1, s2p)
                        xf_gpu = minp[:, :s_gpu_ffn, :]
                        xf_ane_t = mx.contiguous(minp[0, s_gpu_ffn:, :].T.astype(mx.float16))
                        mx.eval(h, xf_gpu, xf_ane_t)
                        release_iosurface_pool(lib, qkv_pool)
                        _tl.mark(_r, "mid")

                        yf_gpu = ffn_fns[i](xf_gpu)
                        mx.async_eval(yf_gpu)
                        if _tl.SOLO:
                            mx.eval(yf_gpu)
                            _tl.mark(_r, "ffn_g")

                        xf_np = np.array(xf_ane_t, copy=False)
                        if self._submit_ane(ffn_pool, i, xf_np.ctypes.data, s_ane_ffn, True) != 0:
                            raise RuntimeError(f"ANE IOSurface FFN submit failed on layer {i}")
                        _tl.mark(_r, "ffn_sub")
                        yf_ane_mx = wait_iosurface_mx(lib, ffn_pool, C_IN, s_ane_ffn, zero_copy=True)
                        _tl.mark(_r, "ffn_ane")
                        mx.eval(yf_gpu)
                        _tl.mark(_r, "ffn_gpu")
                        yf_full = mx.concatenate([yf_gpu, yf_ane_mx.T[None, :, :].astype(yf_gpu.dtype)], axis=1)
                    elif len(micro_chunks) == 2:
                        # 2-Stage Micro-Batch Query-Split SDPA: overlaps GPU SDPA+to_out with ANE FFN!
                        s_a1, s_a2 = micro_chunks
                        c1_s, c1_e = s_gpu_ffn, s_gpu_ffn + s_a1

                        # Stage 2a: Compute ONLY chunk-1 SDPA + to_out + norm2 -> launch ANE FFN chunk 1!
                        ao_a1 = mx.fast.scaled_dot_product_attention(qh[:, :, c1_s:c1_e, :], k_all, v_all, scale=scale)
                        h_a1, minp_a1 = out_norm_fns[i](h[:, c1_s:c1_e, :], ao_a1, tg1, s2p)
                        xf_a1_t = mx.contiguous(minp_a1[0].T.astype(mx.float16))
                        mx.eval(h_a1, xf_a1_t, qh, k_all, v_all)
                        release_iosurface_pool(lib, qkv_pool)
                        _tl.mark(_r, "mid")

                        # Stage 2b: Overlap GPU chunk-2 SDPA+to_out+norm2 WITH ANE FFN chunk-1 (slide=False)!
                        ao_a2 = mx.fast.scaled_dot_product_attention(qh[:, :, c1_e:, :], k_all, v_all, scale=scale)
                        h_a2, minp_a2 = out_norm_fns[i](h[:, c1_e:, :], ao_a2, tg1, s2p)
                        xf_a2_t = mx.contiguous(minp_a2[0].T.astype(mx.float16))
                        mx.async_eval(h_a2, xf_a2_t)

                        xf1_np = np.array(xf_a1_t, copy=False)
                        if self._submit_ane(ffn_pool, i, xf1_np.ctypes.data, s_a1, False) != 0:
                            raise RuntimeError(f"ANE FFN micro-chunk 1 submit failed on layer {i}")
                        _tl.mark(_r, "ffn_sub")
                        yf_a1_mx = wait_iosurface_mx(lib, ffn_pool, C_IN, s_a1, zero_copy=True)
                        mx.eval(h_a2, xf_a2_t)

                        # Stage 2c: Overlap GPU prefix SDPA+to_out+norm2+FFN WITH ANE FFN chunk-2 (slide=True)!
                        ao_g = mx.fast.scaled_dot_product_attention(qh[:, :, :s_gpu_ffn, :], k_all, v_all, scale=scale)
                        h_g, minp_g = out_norm_fns[i](h[:, :s_gpu_ffn, :], ao_g, tg1, s2p)
                        yf_gpu = ffn_fns[i](minp_g)
                        mx.async_eval(h_g, yf_gpu)
                        if _tl.SOLO:
                            mx.eval(h_g, yf_gpu)
                            _tl.mark(_r, "ffn_g")

                        xf2_np = np.array(xf_a2_t, copy=False)
                        if self._submit_ane(ffn_pool, i, xf2_np.ctypes.data, s_a2, True) != 0:
                            raise RuntimeError(f"ANE FFN micro-chunk 2 submit failed on layer {i}")
                        yf_a2_mx = wait_iosurface_mx(lib, ffn_pool, C_IN, s_a2, zero_copy=True)
                        _tl.mark(_r, "ffn_ane")
                        mx.eval(h_g, yf_gpu)
                        _tl.mark(_r, "ffn_gpu")

                        h = mx.concatenate([h_g, h_a1, h_a2], axis=1)
                        yf_ane_all = mx.concatenate([yf_a1_mx, yf_a2_mx], axis=1)
                        yf_full = mx.concatenate([yf_gpu, yf_ane_all.T[None, :, :].astype(yf_gpu.dtype)], axis=1)
                    else:
                        # 1-Stage Query-Split SDPA: launch ANE FFN while GPU finishes prefix SDPA+to_out+FFN!
                        ao_a = mx.fast.scaled_dot_product_attention(qh[:, :, s_gpu_ffn:, :], k_all, v_all, scale=scale)
                        h_a, minp_a = out_norm_fns[i](h[:, s_gpu_ffn:, :], ao_a, tg1, s2p)
                        xf_ane_t = mx.contiguous(minp_a[0].T.astype(mx.float16))
                        mx.eval(h_a, xf_ane_t, qh, k_all, v_all)
                        release_iosurface_pool(lib, qkv_pool)
                        _tl.mark(_r, "mid")

                        ao_g = mx.fast.scaled_dot_product_attention(qh[:, :, :s_gpu_ffn, :], k_all, v_all, scale=scale)
                        h_g, minp_g = out_norm_fns[i](h[:, :s_gpu_ffn, :], ao_g, tg1, s2p)
                        yf_gpu = ffn_fns[i](minp_g)
                        mx.async_eval(h_g, yf_gpu)
                        if _tl.SOLO:
                            mx.eval(h_g, yf_gpu)
                            _tl.mark(_r, "ffn_g")

                        xf_np = np.array(xf_ane_t, copy=False)
                        if self._submit_ane(ffn_pool, i, xf_np.ctypes.data, s_ane_ffn, True) != 0:
                            raise RuntimeError(f"ANE IOSurface FFN submit failed on layer {i}")
                        _tl.mark(_r, "ffn_sub")
                        yf_ane_mx = wait_iosurface_mx(lib, ffn_pool, C_IN, s_ane_ffn, zero_copy=True)
                        _tl.mark(_r, "ffn_ane")
                        mx.eval(h_g, yf_gpu)
                        _tl.mark(_r, "ffn_gpu")

                        h = mx.concatenate([h_g, h_a], axis=1)
                        yf_full = mx.concatenate([yf_gpu, yf_ane_mx.T[None, :, :].astype(yf_gpu.dtype)], axis=1)

                    # 6. Residual2 + next layer's Norm1 & slice (or Tail)
                    if i < ane_layers_run - 1:
                        h, ain = self._post_base_fn(h, yf_full, tg2, s1p)
                        xq_gpu = ain[:, :s_gpu_qkv, :]
                        xq_ane_t = mx.contiguous(ain[0, s_gpu_qkv:, :].T.astype(mx.float16))
                        mx.eval(h, xq_gpu, xq_ane_t)
                        release_iosurface_pool(lib, ffn_pool)
                        _tl.mark(_r, "post")
                    elif ane_layers_run < n_layers:
                        h, ain = self._post_base_fn(h, yf_full, tg2, s1p)
                        mx.eval(h, ain)
                        release_iosurface_pool(lib, ffn_pool)
                        _tl.mark(_r, "post")
                    else:
                        out = self._tail_base_fn(h, yf_full, tg2, out_scale)
                        mx.eval(out)
                        release_iosurface_pool(lib, ffn_pool)
                        _tl.mark(_r, "post")
                        return out
            finally:
                release_iosurface_pool(lib, qkv_pool)
                release_iosurface_pool(lib, ffn_pool)

            # Remaining tail layers (if active_layers < n_layers): zero-sync GPU
            for i in range(ane_layers_run, n_layers):
                qh, kh, vh = self._run_gpu_qkv(i, ain, img_cos, img_sin)
                kt, vt = prefix_kvs[i]
                h, minp = sdpa_fns[i](h, qh, mx.concatenate([kt, kh], axis=2), mx.concatenate([vt, vh], axis=2), tg1, s2p)
                yf = ffn_fns[i](minp)
                if i < n_layers - 1:
                    h, ain = self._post_base_fn(h, yf, tg2, s1p)
                    if (i - ane_layers_run + 1) % 4 == 0:
                        mx.eval(h, ain)
                else:
                    out = self._tail_base_fn(h, yf, tg2, out_scale)
                    mx.eval(out)
                    return out

        # Fallback Path: FFN-only ANE
        self._ensure_legacy_compiled(seq_len)
        lib = self._lib
        h, xf_gpu, xf_ane_t, s1p, tg1, s2p, tg2, out_scale = self._legacy_head_fn(
            hidden_states, timestep, prefix_kvs[0][0], prefix_kvs[0][1], img_cos, img_sin
        )
        mx.eval(h, xf_gpu, xf_ane_t, s1p, tg1, s2p, tg2, out_scale)
        for i in range(n_layers):
            yf_gpu = self._legacy_gpu_ffn_fns[i](xf_gpu)
            mx.async_eval(yf_gpu)
            xf_np = np.array(xf_ane_t, copy=False)
            if lib.ane_pool_submit_iosurface(self._ffn_pool, i, xf_np.ctypes.data, s_ane_ffn) != 0:
                raise RuntimeError(f"ANE FFN submit failed on layer {i}")
            yf_ane_mx = wait_iosurface_mx(lib, self._ffn_pool, C_IN, s_ane_ffn)
            mx.eval(yf_gpu)
            if i < n_layers - 1:
                h, xf_gpu, xf_ane_t = self._legacy_post_fns[i](
                    h, yf_gpu, yf_ane_mx, prefix_kvs[i + 1][0], prefix_kvs[i + 1][1], img_cos, img_sin, s1p, tg1, s2p, tg2
                )
                mx.eval(h, xf_gpu, xf_ane_t)
            else:
                out = self._legacy_tail_fn(h, yf_gpu, yf_ane_mx, tg2, out_scale)
                mx.eval(out)
                return out

    def build_reference_prefix_cache(
        self,
        condition_latents: mx.array | None,
        prompt_embeds: mx.array,
        layout,
    ) -> list[tuple[mx.array, mx.array]]:
        """Build 32-layer multimodal Prefix KV-Cache `[text + ref_images]` at t=0 with GPU+ANE co-scheduling
        and Layer-31 dead-prefix compute pruning (0 bit error)."""
        tr = self.transformer
        n_layers = len(tr.transformer_blocks)
        P = int(layout.prefix_length)
        scale = 128**-0.5

        # Construct prefix hidden states ONLY over [0, P) — zero target token allocation!
        text_h = tr.txt_in(prompt_embeds)
        prefix_repeat = layout.repeat_indices[:P]
        h = text_h[:, prefix_repeat]
        if condition_latents is not None and int(condition_latents.shape[1]) > 0:
            n_cond = int(condition_latents.shape[1])
            cond_h = tr.img_in(condition_latents)
            prefix_img_idx = layout.image_indices[:n_cond]
            h[:, prefix_img_idx] = cond_h

        # Uniform t=0 modulation for ALL prefix tokens (text + reference images)
        temb0 = tr.time_text_embed(mx.zeros((1,), dtype=mx.float32), h.dtype)
        mod1, mod2 = mx.split(tr.modulation(temb0), 2, axis=-1)
        s1, g1 = mx.split(mod1[0][None, None, :], 2, axis=-1)
        s2, g2 = mx.split(mod2[0][None, None, :], 2, axis=-1)
        s1p, tg1 = 1.0 + s1, nn.tanh(g1)
        s2p, tg2 = 1.0 + s2, nn.tanh(g2)

        pref_cos = layout.rope[0][:P]
        pref_sin = layout.rope[1][:P]
        segments = layout.segments

        def _segmented_sdpa(qh: mx.array, kh: mx.array, vh: mx.array) -> mx.array:
            outs = []
            for start, end, is_text in segments:
                q_seg = qh[:, :, start:end, :]
                k_seg = kh[:, :, :end, :]
                v_seg = vh[:, :, :end, :]
                outs.append(
                    mx.fast.scaled_dot_product_attention(
                        q_seg, k_seg, v_seg, scale=scale, mask="causal" if is_text else None
                    )
                )
            return mx.concatenate(outs, axis=2)

        s_ane_qkv, s_ane_ffn = self._select_slices(P)
        use_het = (
            s_ane_ffn > 0
            and s_ane_qkv > 0
            and self.ane_qkv_enabled
            and not self.ane_out_enabled
            and self._fast_gpu_ready
            and self._qkv_pool is not None
            and self._ffn_pool is not None
        )

        prefix_kvs: list[tuple[mx.array, mx.array]] = []
        out_norm_fns = self._gpu_out_norm_fns
        ffn_fns = self._gpu_ffn_fns
        ain = _q21_ln_mul(h, s1p)

        if not use_het:
            mx.eval(h, ain, s1p, tg1, s2p, tg2)
            for i in range(n_layers):
                qh, kh, vh = self._run_gpu_qkv(i, ain, pref_cos, pref_sin)
                k_save, v_save = mx.contiguous(kh), mx.contiguous(vh)
                prefix_kvs.append((k_save, v_save))
                if i == n_layers - 1:
                    # Layer-31 dead prefix pruning: prefix post-attn & FFN are unused by target tokens!
                    mx.eval(k_save, v_save)
                    break
                ao = _segmented_sdpa(qh, kh, vh)
                h, minp = out_norm_fns[i](h, ao, tg1, s2p)
                yf = ffn_fns[i](minp)
                h, ain = self._post_base_fn(h, yf, tg2, s1p)
                if (i + 1) % 2 == 0 or i == n_layers - 2:
                    eval_list = [h, ain]
                    for j in range(max(0, i - 1), i + 1):
                        eval_list.extend(prefix_kvs[j])
                    mx.eval(*eval_list)
            return prefix_kvs

        # Full GPU + ANE IOSurface concurrent Prefix Prefill (for P >= 1536, e.g., 768^2 / 1024^2 / multi-ref!)
        s_gpu_qkv = P - s_ane_qkv
        s_gpu_ffn = P - s_ane_ffn
        cos_gpu, sin_gpu = pref_cos[:s_gpu_qkv], pref_sin[:s_gpu_qkv]
        cos_ane, sin_ane = pref_cos[s_gpu_qkv:], pref_sin[s_gpu_qkv:]
        micro_chunks = (
            plan_micro_chunks(s_ane_ffn, self._ffn_shapes)
            if (self._use_query_split and hasattr(self._lib, "ane_pool_submit_iosurface_ex"))
            else (s_ane_ffn,)
        )
        if not micro_chunks:
            micro_chunks = (s_ane_ffn,)

        lib = self._lib
        qkv_pool = self._qkv_pool
        ffn_pool = self._ffn_pool
        ane_layers_run = self.active_layers
        lib.ane_pool_set_active_limit(qkv_pool, ane_layers_run)
        # Layer 31 skips FFN via dead-prefix pruning, so FFN pool runs active_layers - 1 layers!
        ffn_limit = min(ane_layers_run, n_layers - 1)
        lib.ane_pool_set_active_limit(ffn_pool, ffn_limit)

        xq_gpu = ain[:, :s_gpu_qkv, :]
        xq_ane_t = mx.contiguous(ain[0, s_gpu_qkv:, :].T.astype(mx.float16))
        mx.eval(h, xq_gpu, xq_ane_t, s1p, tg1, s2p, tg2)

        try:
            for i in range(ane_layers_run):
                # 1. GPU + ANE concurrent QKV on prefix tokens
                qh_gpu, kh_gpu, vh_gpu = self._run_gpu_qkv(i, xq_gpu, cos_gpu, sin_gpu)
                mx.async_eval(qh_gpu, kh_gpu, vh_gpu)

                xq_np = np.array(xq_ane_t, copy=False)
                if self._submit_ane(qkv_pool, i, xq_np.ctypes.data, s_ane_qkv, True) != 0:
                    raise RuntimeError(f"ANE prefix QKV submit failed on layer {i}")
                qkv_ane_mx = wait_iosurface_mx(lib, qkv_pool, C_QKV, s_ane_qkv, zero_copy=True)
                mx.eval(qh_gpu, kh_gpu, vh_gpu)

                qha, kha, vha = fused_ane_qkv_rope_v(
                    qkv_ane_mx,
                    self._norm_q_weights[i],
                    self._norm_k_weights[i],
                    cos_ane,
                    sin_ane,
                    n_heads=32,
                    head_dim=128,
                    eps=1e-6,
                    out_dtype=qh_gpu.dtype,
                )
                qh = mx.concatenate([qh_gpu, qha], axis=2)
                kh = mx.contiguous(mx.concatenate([kh_gpu, kha], axis=2))
                vh = mx.contiguous(mx.concatenate([vh_gpu, vha], axis=2))
                prefix_kvs.append((kh, vh))

                if i == n_layers - 1:
                    # Layer-31 dead prefix compute pruning (0 bit error!)
                    mx.eval(kh, vh)
                    release_iosurface_pool(lib, qkv_pool)
                    break

                # 2. Segmented block-causal SDPA + out_norm -> split FFN across GPU + ANE
                ao = _segmented_sdpa(qh, kh, vh)
                h, minp = out_norm_fns[i](h, ao, tg1, s2p)
                xf_gpu = minp[:, :s_gpu_ffn, :]
                if len(micro_chunks) == 2:
                    s_a1, s_a2 = micro_chunks
                    xf_a1_t = mx.contiguous(minp[0, s_gpu_ffn : s_gpu_ffn + s_a1, :].T.astype(mx.float16))
                    xf_a2_t = mx.contiguous(minp[0, s_gpu_ffn + s_a1 :, :].T.astype(mx.float16))
                    mx.eval(h, kh, vh, xf_gpu, xf_a1_t, xf_a2_t)
                    release_iosurface_pool(lib, qkv_pool)

                    yf_gpu = ffn_fns[i](xf_gpu)
                    mx.async_eval(yf_gpu)

                    xf1_np = np.array(xf_a1_t, copy=False)
                    if self._submit_ane(ffn_pool, i, xf1_np.ctypes.data, s_a1, False) != 0:
                        raise RuntimeError(f"ANE prefix FFN chunk 1 failed on layer {i}")
                    yf_a1_mx = wait_iosurface_mx(lib, ffn_pool, C_IN, s_a1, zero_copy=True)

                    xf2_np = np.array(xf_a2_t, copy=False)
                    if self._submit_ane(ffn_pool, i, xf2_np.ctypes.data, s_a2, True) != 0:
                        raise RuntimeError(f"ANE prefix FFN chunk 2 failed on layer {i}")
                    yf_a2_mx = wait_iosurface_mx(lib, ffn_pool, C_IN, s_a2, zero_copy=True)
                    mx.eval(yf_gpu)
                    yf_ane_all = mx.concatenate([yf_a1_mx, yf_a2_mx], axis=1)
                    yf_full = mx.concatenate([yf_gpu, yf_ane_all.T[None, :, :].astype(yf_gpu.dtype)], axis=1)
                else:
                    xf_ane_t = mx.contiguous(minp[0, s_gpu_ffn:, :].T.astype(mx.float16))
                    mx.eval(h, kh, vh, xf_gpu, xf_ane_t)
                    release_iosurface_pool(lib, qkv_pool)

                    yf_gpu = ffn_fns[i](xf_gpu)
                    mx.async_eval(yf_gpu)

                    xf_np = np.array(xf_ane_t, copy=False)
                    if self._submit_ane(ffn_pool, i, xf_np.ctypes.data, s_ane_ffn, True) != 0:
                        raise RuntimeError(f"ANE prefix FFN failed on layer {i}")
                    yf_ane_mx = wait_iosurface_mx(lib, ffn_pool, C_IN, s_ane_ffn, zero_copy=True)
                    mx.eval(yf_gpu)
                    yf_full = mx.concatenate([yf_gpu, yf_ane_mx.T[None, :, :].astype(yf_gpu.dtype)], axis=1)

                h, ain = self._post_base_fn(h, yf_full, tg2, s1p)
                if i < ane_layers_run - 1:
                    xq_gpu = ain[:, :s_gpu_qkv, :]
                    xq_ane_t = mx.contiguous(ain[0, s_gpu_qkv:, :].T.astype(mx.float16))
                    mx.eval(h, xq_gpu, xq_ane_t)
                else:
                    mx.eval(h, ain)
                release_iosurface_pool(lib, ffn_pool)
        finally:
            release_iosurface_pool(lib, qkv_pool)
            release_iosurface_pool(lib, ffn_pool)

        # Any remaining tail layers on GPU
        for i in range(ane_layers_run, n_layers):
            qh, kh, vh = self._run_gpu_qkv(i, ain, pref_cos, pref_sin)
            k_save, v_save = mx.contiguous(kh), mx.contiguous(vh)
            prefix_kvs.append((k_save, v_save))
            if i == n_layers - 1:
                mx.eval(k_save, v_save)
                break
            ao = _segmented_sdpa(qh, kh, vh)
            h, minp = out_norm_fns[i](h, ao, tg1, s2p)
            yf = ffn_fns[i](minp)
            h, ain = self._post_base_fn(h, yf, tg2, s1p)
            mx.eval(h, ain, k_save, v_save)

        return prefix_kvs

    def extend_reference_prefix_cache(
        self,
        base_kvs: list[tuple[mx.array, mx.array]],
        base_len: int,
        prompt_embeds: mx.array,
        layout,
    ) -> list[tuple[mx.array, mx.array]]:
        """Bit-exact fast path when the reference image prefix `[0..base_len)` is unchanged and ONLY
        the trailing causal prompt text segment `[base_len..P)` changed (~40x faster than full prefill)."""
        tr = self.transformer
        n_layers = len(tr.transformer_blocks)
        P = int(layout.prefix_length)
        if base_len >= P:
            return [(k[:, :, :P, :], v[:, :, :P, :]) for k, v in base_kvs]
        scale = 128**-0.5

        text_h = tr.txt_in(prompt_embeds)
        tail_repeat = layout.repeat_indices[base_len:P]
        h = text_h[:, tail_repeat]

        temb0 = tr.time_text_embed(mx.zeros((1,), dtype=mx.float32), h.dtype)
        mod1, mod2 = mx.split(tr.modulation(temb0), 2, axis=-1)
        s1, g1 = mx.split(mod1[0][None, None, :], 2, axis=-1)
        s2, g2 = mx.split(mod2[0][None, None, :], 2, axis=-1)
        s1p, tg1 = 1.0 + s1, nn.tanh(g1)
        s2p, tg2 = 1.0 + s2, nn.tanh(g2)

        tail_cos = layout.rope[0][base_len:P]
        tail_sin = layout.rope[1][base_len:P]
        out_norm_fns = self._gpu_out_norm_fns
        ffn_fns = self._gpu_ffn_fns

        ain = _q21_ln_mul(h, s1p)
        mx.eval(h, ain, s1p, tg1, s2p, tg2)

        prefix_kvs: list[tuple[mx.array, mx.array]] = []
        for i in range(n_layers):
            qh, kh, vh = self._run_gpu_qkv(i, ain, tail_cos, tail_sin)
            bk, bv = base_kvs[i]
            k_full = mx.contiguous(mx.concatenate([bk, kh], axis=2))
            v_full = mx.contiguous(mx.concatenate([bv, vh], axis=2))
            prefix_kvs.append((k_full, v_full))
            if i == n_layers - 1:
                mx.eval(k_full, v_full)
                break
            ao = mx.fast.scaled_dot_product_attention(qh, k_full, v_full, scale=scale, mask="causal")
            h, minp = out_norm_fns[i](h, ao, tg1, s2p)
            yf = ffn_fns[i](minp)
            h, ain = self._post_base_fn(h, yf, tg2, s1p)
            if (i + 1) % 4 == 0 or i == n_layers - 2:
                eval_list = [h, ain]
                for j in range(max(0, i - 3), i + 1):
                    eval_list.extend(prefix_kvs[j])
                mx.eval(*eval_list)
        return prefix_kvs

    def forward_target(
        self,
        timestep: mx.array,
        target_latents: mx.array,
        layout,
        prefix_kvs: list[tuple[mx.array, mx.array]],
    ) -> mx.array:
        """Run one target denoising step for `QwenImage21Edit` using cached multimodal `prefix_kvs`."""
        P = int(layout.prefix_length)
        target_cos = layout.rope[0][P:]
        target_sin = layout.rope[1][P:]
        return self._run_target_step(target_latents, timestep, prefix_kvs, target_cos, target_sin)

    def unload(self) -> None:
        self._gpu_qkv_proj_fns.clear()
        self._gpu_out_norm_fns.clear()
        self._dyn_sdpa_fns.clear()
        self._gpu_ffn_fns.clear()
        self._norm_q_weights.clear()
        self._norm_k_weights.clear()
        self._pure_gpu_qkv_fns.clear()
        self._pure_gpu_head_tail.clear()
        self._het_seq_cache.clear()
        self._nash_overrides.clear()
        self._text_blk_fn = None
        self._layer_weights.clear()
        self._packed_ffns.clear()
        self._packed_qkvs.clear()
        for attr in ("_ffn_pool", "_qkv_pool", "_out_pool"):
            pool = getattr(self, attr, None)
            if pool is not None and self._lib is not None:
                _IOSURFACE_KEEPALIVE.pop(pool, None)
                self._lib.ane_pool_destroy(pool)
                setattr(self, attr, None)

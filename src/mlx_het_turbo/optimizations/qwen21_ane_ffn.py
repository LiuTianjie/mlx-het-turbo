"""End-to-end Full-Block MLX (Metal GPU) + CoreML (Apple Neural Engine) heterogeneous
DiT runner for Qwen-Image-2.1-Turbo.

Accelerates ALL THREE heavy linear projections inside every 7B DiT block simultaneously
across the Metal GPU and 16-core Apple Neural Engine:
  1. Attention QKV    (4096 -> 12288): ~61% GPU (packed q8) + ~39% ANE (INT8 Conv1x1, 5.85 TF)
  2. Attention to_out (4096 ->  4096): ~66% GPU (q8)        + ~34% ANE (INT8 Conv1x1, 3.94 TF)
  3. SwiGLU FFN  (4096->12288->4096): ~69% GPU (packed q8) + ~31% ANE (INT8 Conv1x1, 3.67 TF)

Uses modulo ring-buffered async prefetching (window_size=3 on <=48 GB Macs -> ~1.6 GB
total wired ANE RAM across all 96 CoreML models) and a cross-block fused mx.compile pipeline.
"""

from __future__ import annotations

import concurrent.futures
import ctypes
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

C_IN = 4096
C_QKV = 12288
C_HID = 12288
NUM_LAYERS = 32

# Optimal ANE token slices (all multiples of 64) tuned to M3 Max GPU/ANE throughput ratios:
#   FFN (~31% ANE), QKV (~38% ANE — pure Conv1x1 hits 5.85 TFLOPS on ANE), to_out (~34% ANE)
SEQ_LEN_TO_ANE_TOKENS: dict[int, int] = {
    1024: 320,
    1536: 448,
    2304: 704,
    3072: 960,
    4096: 1216,
}
SEQ_LEN_TO_ANE_QKV_TOKENS: dict[int, int] = {
    1024: 384,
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

ANE_ENUMERATED_SHAPES: tuple[int, ...] = tuple(sorted(SEQ_LEN_TO_ANE_TOKENS.values()))
ANE_QKV_SHAPES: tuple[int, ...] = tuple(sorted(SEQ_LEN_TO_ANE_QKV_TOKENS.values()))
ANE_OUT_SHAPES: tuple[int, ...] = tuple(sorted(SEQ_LEN_TO_ANE_OUT_TOKENS.values()))

ANE_CACHE_SUBDIR = "Qwen-Image-2.1-Turbo-ane-int8"
MANIFEST_VERSION = 2

_BRIDGE_LIB: ctypes.CDLL | None = None


def _native_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "native"


def ensure_ane_bridge() -> ctypes.CDLL:
    """Compile (if needed) and load the native Swift CoreML ANE bridge dylib."""
    global _BRIDGE_LIB
    if _BRIDGE_LIB is not None:
        return _BRIDGE_LIB

    native_dir = _native_dir()
    swift_src = native_dir / "ane_ffn_bridge.swift"
    dylib_path = native_dir / "libhet_ane.dylib"
    if not swift_src.exists():
        raise FileNotFoundError(f"Swift ANE bridge source missing: {swift_src}")

    needs_build = (not dylib_path.exists()) or (dylib_path.stat().st_mtime < swift_src.stat().st_mtime)
    if needs_build:
        if shutil.which("swiftc") is None:
            raise RuntimeError("swiftc not found; install Xcode Command Line Tools (`xcode-select --install`).")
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
    lib.ane_pool_destroy.argtypes = [ctypes.c_void_p]
    lib.ane_pool_destroy.restype = None
    _BRIDGE_LIB = lib
    return lib


def _mlc_complete(path: Path) -> bool:
    return path.is_dir() and any(
        (path / marker).exists() for marker in ("model.espresso.net", "model.mil", "coremldata.bin")
    )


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


def _export_layer_bundle_worker(args: tuple[int, str, str, bool, bool]) -> tuple[int, float, str]:
    """Subprocess worker: exports FFN + QKV + to_out INT8 `.mlmodelc` for one layer (resumable)."""
    layer_idx, transformer_dir_str, cache_dir_str, include_qkv, include_out = args
    t0 = time.perf_counter()
    cache_dir = Path(cache_dir_str)
    ffn_mlc = cache_dir / f"layer_{layer_idx:02d}.mlmodelc"
    qkv_mlc = cache_dir / f"qkv_{layer_idx:02d}.mlmodelc"
    out_mlc = cache_dir / f"out_{layer_idx:02d}.mlmodelc"

    need_ffn = not _mlc_complete(ffn_mlc)
    need_qkv = include_qkv and (not _mlc_complete(qkv_mlc))
    need_out = include_out and (not _mlc_complete(out_mlc))
    if not (need_ffn or need_qkv or need_out):
        return (layer_idx, 0.0, "cached")

    import warnings

    warnings.filterwarnings("ignore")
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

    import coremltools.models.datatypes as datatypes
    from coremltools.models import neural_network as ct_nn
    from coremltools.proto import FeatureTypes_pb2 as ft

    tdir = Path(transformer_dir_str)
    weight_map = json.loads((tdir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    built: list[str] = []

    def _apply_fp16_enum(spec, cin: int, cout: int, shapes: tuple[int, ...]) -> None:
        spec.specificationVersion = 7
        for feat, ch in ((spec.description.input[0], cin), (spec.description.output[0], cout)):
            feat.type.multiArrayType.dataType = ft.ArrayFeatureType.FLOAT16
            es = feat.type.multiArrayType.enumeratedShapes
            for s in shapes:
                es.shapes.add().shape.extend([1, ch, 1, s])

    if need_ffn:
        pref = f"transformer_blocks.{layer_idx}.img_mlp"
        keys = [f"{pref}.{p}.{s}" for p in ("gate_layer", "proj", "out") for s in ("weight", "scales", "biases")]
        tensors = _load_q8_tensors(tdir, weight_map, keys)
        w_gate = _deq_linear_to_conv(tensors, f"{pref}.gate_layer")
        w_up = _deq_linear_to_conv(tensors, f"{pref}.proj")
        w_down = _deq_linear_to_conv(tensors, f"{pref}.out")
        tensors.clear()
        mx.clear_cache()

        s0 = ANE_ENUMERATED_SHAPES[0]
        builder = ct_nn.NeuralNetworkBuilder(
            [("x", datatypes.Array(1, C_IN, 1, s0))],
            [("y", datatypes.Array(1, C_IN, 1, s0))],
            disable_rank5_shape_mapping=True,
        )
        builder.add_convolution("gate_proj", C_IN, C_HID, 1, 1, 1, 1, "valid", 1, W=w_gate, b=None, has_bias=False, input_name="x", output_name="gate_pre")
        builder.add_activation("gate_sig", "SIGMOID", "gate_pre", "gate_s")
        builder.add_elementwise("gate_silu", ["gate_pre", "gate_s"], "gate", "MULTIPLY")
        builder.add_convolution("up_proj", C_IN, C_HID, 1, 1, 1, 1, "valid", 1, W=w_up, b=None, has_bias=False, input_name="x", output_name="up")
        builder.add_elementwise("swiglu", ["gate", "up"], "mid", "MULTIPLY")
        builder.add_convolution("down_proj", C_HID, C_IN, 1, 1, 1, 1, "valid", 1, W=w_down, b=None, has_bias=False, input_name="mid", output_name="y")
        _apply_fp16_enum(builder.spec, C_IN, C_IN, ANE_ENUMERATED_SHAPES)
        _compile_quantized_spec(builder.spec, cache_dir / f"layer_{layer_idx:02d}.mlmodel", ffn_mlc)
        built.append("ffn")

    if need_qkv:
        pref = f"transformer_blocks.{layer_idx}.attn"
        keys = [f"{pref}.{p}.{s}" for p in ("to_q", "to_k", "to_v") for s in ("weight", "scales", "biases")]
        tensors = _load_q8_tensors(tdir, weight_map, keys)
        wq = _deq_linear_to_conv(tensors, f"{pref}.to_q")
        wk = _deq_linear_to_conv(tensors, f"{pref}.to_k")
        wv = _deq_linear_to_conv(tensors, f"{pref}.to_v")
        w_qkv = np.ascontiguousarray(np.concatenate([wq, wk, wv], axis=3))
        del wq, wk, wv
        tensors.clear()
        mx.clear_cache()

        s0 = ANE_QKV_SHAPES[0]
        builder = ct_nn.NeuralNetworkBuilder(
            [("x", datatypes.Array(1, C_IN, 1, s0))],
            [("y", datatypes.Array(1, C_QKV, 1, s0))],
            disable_rank5_shape_mapping=True,
        )
        builder.add_convolution("qkv_proj", C_IN, C_QKV, 1, 1, 1, 1, "valid", 1, W=w_qkv, b=None, has_bias=False, input_name="x", output_name="y")
        _apply_fp16_enum(builder.spec, C_IN, C_QKV, ANE_QKV_SHAPES)
        _compile_quantized_spec(builder.spec, cache_dir / f"qkv_{layer_idx:02d}.mlmodel", qkv_mlc)
        built.append("qkv")

    if need_out:
        pref = f"transformer_blocks.{layer_idx}.attn.to_out.0"
        keys = [f"{pref}.{s}" for s in ("weight", "scales", "biases")]
        tensors = _load_q8_tensors(tdir, weight_map, keys)
        w_out = _deq_linear_to_conv(tensors, pref)
        tensors.clear()
        mx.clear_cache()

        s0 = ANE_OUT_SHAPES[0]
        builder = ct_nn.NeuralNetworkBuilder(
            [("x", datatypes.Array(1, C_IN, 1, s0))],
            [("y", datatypes.Array(1, C_IN, 1, s0))],
            disable_rank5_shape_mapping=True,
        )
        builder.add_convolution("out_proj", C_IN, C_IN, 1, 1, 1, 1, "valid", 1, W=w_out, b=None, has_bias=False, input_name="x", output_name="y")
        _apply_fp16_enum(builder.spec, C_IN, C_IN, ANE_OUT_SHAPES)
        _compile_quantized_spec(builder.spec, cache_dir / f"out_{layer_idx:02d}.mlmodel", out_mlc)
        built.append("out")

    return (layer_idx, time.perf_counter() - t0, "+".join(built))


def export_qwen21_ane_cache(
    models_root: Path,
    workers: int = 4,
    include_attn: bool = True,
    include_out: bool = False,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> Path:
    """Export & compile all 32 Qwen-Image-2.1 FFN (+ QKV, optional to_out) INT8 ANE caches."""
    model_dir = models_root / "Qwen-Image-2.1-Turbo-mflux-8bit"
    transformer_dir = model_dir / "transformer"
    if not (transformer_dir / "model.safetensors.index.json").exists():
        raise FileNotFoundError(f"Qwen-Image-2.1 transformer weights not found at {transformer_dir}")

    ensure_ane_bridge()
    cache_dir = models_root / ANE_CACHE_SUBDIR
    cache_dir.mkdir(parents=True, exist_ok=True)

    tasks = [(i, str(transformer_dir), str(cache_dir), include_attn, include_out) for i in range(NUM_LAYERS)]
    done = 0
    t_all = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, min(workers, 6))) as ex:
        futures = [ex.submit(_export_layer_bundle_worker, t) for t in tasks]
        for fut in concurrent.futures.as_completed(futures):
            layer_idx, dt, tag = fut.result()
            done += 1
            msg = (
                f"Layer {layer_idx:02d}/31 already cached ({done}/{NUM_LAYERS})"
                if tag == "cached"
                else f"Layer {layer_idx:02d}/31 [{tag}] compiled in {dt:.1f}s ({done}/{NUM_LAYERS})"
            )
            if progress_cb:
                progress_cb(done, NUM_LAYERS, msg)
            else:
                print(f"[ane-export] {msg}", flush=True)

    manifest = {
        "version": MANIFEST_VERSION,
        "model": "Qwen-Image-2.1-Turbo",
        "quantization": "int8_linear_fp16_io",
        "num_layers": NUM_LAYERS,
        "c_in": C_IN,
        "c_qkv": C_QKV,
        "c_hid": C_HID,
        "shapes": list(ANE_ENUMERATED_SHAPES),
        "qkv_shapes": list(ANE_QKV_SHAPES),
        "out_shapes": list(ANE_OUT_SHAPES),
        "include_attn": include_attn,
        "exported_at": int(time.time()),
        "export_total_s": round(time.perf_counter() - t_all, 1),
    }
    (cache_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return cache_dir


class _PackedQ8GateUp:
    """Bit-exact zero-extra-RAM fused q8 gate+proj linear for MLX GPU FFN."""

    def __init__(self, mlp: nn.Module) -> None:
        self.mlp = mlp
        g, p = mlp.gate_layer, mlp.proj
        if (
            isinstance(g, nn.QuantizedLinear)
            and isinstance(p, nn.QuantizedLinear)
            and g.bits == p.bits
            and g.group_size == p.group_size
        ):
            w = mx.concatenate([g.weight, p.weight], axis=0)
            s = mx.concatenate([g.scales, p.scales], axis=0)
            b = mx.concatenate([g.biases, p.biases], axis=0)
            mx.eval(w, s, b)
            g.weight, p.weight = mx.split(w, 2, axis=0)
            g.scales, p.scales = mx.split(s, 2, axis=0)
            g.biases, p.biases = mx.split(b, 2, axis=0)
            self.w, self.s, self.b = w, s, b
            self.bits, self.group_size = g.bits, g.group_size
            self.packed = True
        else:
            self.packed = False

    def __call__(self, x: mx.array) -> mx.array:
        if self.packed:
            gp = mx.quantized_matmul(
                x, self.w, self.s, self.b, transpose=True, group_size=self.group_size, bits=self.bits
            )
            gate, proj = mx.split(gp, 2, axis=-1)
            return self.mlp.out(nn.silu(gate) * proj)
        return self.mlp(x)


class _PackedQ8QKV:
    """Bit-exact zero-extra-RAM fused q8 Q+K+V projection returning [B, S, 3*D]."""

    def __init__(self, attn: nn.Module) -> None:
        self.attn = attn
        q, k, v = attn.to_q, attn.to_k, attn.to_v
        if (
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
            self.bits, self.group_size = q.bits, q.group_size
            self.packed = True
        else:
            self.packed = False

    def __call__(self, x: mx.array) -> mx.array:
        if self.packed:
            return mx.quantized_matmul(
                x, self.w, self.s, self.b, transpose=True, group_size=self.group_size, bits=self.bits
            )
        return mx.concatenate([self.attn.to_q(x), self.attn.to_k(x), self.attn.to_v(x)], axis=-1)


class Qwen21HeterogeneousRunner:
    """Full-Block GPU + ANE concurrent DiT runner for Qwen21Transformer.

    Automatically enables concurrent QKV and to_out ANE dispatch whenever `qkv_XX.mlmodelc`
    and `out_XX.mlmodelc` exist alongside `layer_XX.mlmodelc` (FFN).
    """

    def __init__(
        self,
        transformer: Qwen21Transformer,
        cache_dir: Path,
        active_layers: int = NUM_LAYERS,
        window_size: int | None = None,
        use_ane_qkv: bool | None = None,
        use_ane_out: bool | None = None,
    ) -> None:
        self.transformer = transformer
        self.cache_dir = cache_dir
        self.active_layers = min(active_layers, len(transformer.transformer_blocks))

        qkv_avail = all(_mlc_complete(cache_dir / f"qkv_{i:02d}.mlmodelc") for i in range(self.active_layers))
        out_avail = all(_mlc_complete(cache_dir / f"out_{i:02d}.mlmodelc") for i in range(self.active_layers))
        self.ane_qkv_enabled = qkv_avail if use_ane_qkv is None else (use_ane_qkv and qkv_avail)
        # Controlled ablation showed QKV+FFN beats QKV+Out+FFN in both speed (31.41s vs 31.54s)
        # and fidelity (40.4 dB vs 36.1 dB PSNR), so to_out stays on GPU by default.
        self.ane_out_enabled = False if use_ane_out is None else (use_ane_out and out_avail)

        if window_size is None:
            mem_gb = float(mx.device_info().get("memory_size", 0)) / (1024**3)
            # 3-layer modulo ring across FFN+QKV+Out keeps total wired ANE RAM ~1.6 GB
            # while providing ~300 ms prefetch runway for ~18 ms layer loads.
            if mem_gb >= 60.0:
                window_size = self.active_layers
            else:
                window_size = 3 if (self.ane_qkv_enabled or self.ane_out_enabled) else 4
        self.window_size = max(1, min(window_size, self.active_layers))

        self._lib = ensure_ane_bridge()
        self._ffn_pool = self._lib.ane_pool_create(self.active_layers, C_IN, C_IN, self.window_size)
        self._qkv_pool = (
            self._lib.ane_pool_create(self.active_layers, C_IN, C_QKV, self.window_size)
            if self.ane_qkv_enabled
            else None
        )
        self._out_pool = (
            self._lib.ane_pool_create(self.active_layers, C_IN, C_IN, self.window_size)
            if self.ane_out_enabled
            else None
        )

        # Pack GPU q8 gate+proj and Q+K+V once (zero extra RAM)
        self._packed_ffns = [_PackedQ8GateUp(blk.img_mlp) for blk in transformer.transformer_blocks]
        self._packed_qkvs = [_PackedQ8QKV(blk.attn) for blk in transformer.transformer_blocks]

        # Register layers across active pools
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

        self._bufs: dict[tuple[str, int], np.ndarray] = {}
        self._compiled_seq_len: int | None = None
        self._head_fn = None
        self._gpu_qkv_fns: list | None = None
        self._sdpa_fns: list | None = None
        self._gpu_out_fns: list | None = None
        self._mid_fns: list | None = None
        self._gpu_ffn_fns: list | None = None
        self._post_fns: list | None = None
        self._tail_fn = None

    @property
    def backend_summary(self) -> str:
        ops = ["FFN"]
        if self.ane_qkv_enabled:
            ops.insert(0, "QKV")
        if self.ane_out_enabled:
            ops.insert(1 if self.ane_qkv_enabled else 0, "Out")
        return f"Metal GPU + ANE ({'+'.join(ops)}, {self.active_layers}L)"

    def _get_buf(self, tag: str, c_out: int, s_ane: int) -> np.ndarray:
        key = (tag, s_ane)
        buf = self._bufs.get(key)
        if buf is None:
            buf = np.empty((c_out, s_ane), dtype=np.float16)
            self._bufs[key] = buf
        return buf

    def _ensure_compiled(self, seq_len: int) -> None:
        if self._compiled_seq_len == seq_len and self._head_fn is not None:
            return

        s_ane_ffn = SEQ_LEN_TO_ANE_TOKENS[seq_len]
        s_gpu_ffn = seq_len - s_ane_ffn
        s_ane_qkv = SEQ_LEN_TO_ANE_QKV_TOKENS[seq_len] if self.ane_qkv_enabled else 0
        s_gpu_qkv = seq_len - s_ane_qkv
        s_ane_out = SEQ_LEN_TO_ANE_OUT_TOKENS[seq_len] if self.ane_out_enabled else 0
        s_gpu_out = seq_len - s_ane_out

        tr = self.transformer
        blocks = tr.transformer_blocks
        packed_ffns = self._packed_ffns
        packed_qkvs = self._packed_qkvs
        n_layers = len(blocks)
        ane_qkv = self.ane_qkv_enabled
        ane_out = self.ane_out_enabled

        if not ane_qkv and not ane_out:
            # Fast FFN-only path (minimal eval boundaries: 2 per layer)
            def _head(hidden_states, timestep, k_txt0, v_txt0, rope_cos, rope_sin):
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
                def _post(h, yf_gpu, yf_ane_t, k_txt, v_txt, rope_cos, rope_sin, s1p, tg1, s2p, tg2):
                    h = h + tg2 * mx.concatenate([yf_gpu, yf_ane_t.T[None, :, :].astype(yf_gpu.dtype)], axis=1)
                    h = h + tg1 * bn.attn.image_attention(bn.img_norm1(h) * s1p, k_txt, v_txt, rope_cos, rope_sin)
                    mlp_in = bn.img_norm2(h) * s2p
                    return h, mlp_in[:, :s_gpu_ffn, :], mx.contiguous(mlp_in[0, s_gpu_ffn:, :].T.astype(mx.float16))
                return mx.compile(_post)

            self._head_fn = mx.compile(_head)
            self._gpu_ffn_fns = [mx.compile(lambda xg, fn=packed_ffns[i]: fn(xg)) for i in range(n_layers)]
            self._post_fns = [_make_post(i + 1) for i in range(n_layers - 1)]
            self._tail_fn = mx.compile(
                lambda h, yf_gpu, yf_ane_t, tg2, out_scale: tr.proj_out(
                    tr.norm_out(h + tg2 * mx.concatenate([yf_gpu, yf_ane_t.T[None, :, :].astype(yf_gpu.dtype)], axis=1), out_scale)
                )
            )
            self._gpu_qkv_fns = None
            self._sdpa_fns = None
            self._gpu_out_fns = None
            self._mid_fns = None
            self._compiled_seq_len = seq_len
            return

        # Full-Block GPU + ANE pipeline (QKV + optional to_out + FFN)
        def _head_full(hidden_states, timestep):
            timestep_rows = mx.concatenate([timestep, mx.zeros((1,), dtype=timestep.dtype)])
            temb = tr.time_text_embed(timestep_rows)
            mod1, mod2 = mx.split(tr.modulation(temb), 2, axis=-1)
            scale1, gate1 = mx.split(mod1[0][None, None, :], 2, axis=-1)
            scale2, gate2 = mx.split(mod2[0][None, None, :], 2, axis=-1)
            s1p, s2p = 1.0 + scale1, 1.0 + scale2
            tg1, tg2 = nn.tanh(gate1), nn.tanh(gate2)
            out_scale = tr.norm_out.linear(nn.silu(temb))[0][None, None, :]

            h = tr.img_in(hidden_states)
            attn_in = blocks[0].img_norm1(h) * s1p
            return (
                h,
                attn_in[:, :s_gpu_qkv, :],
                mx.contiguous(attn_in[0, s_gpu_qkv:, :].T.astype(mx.float16)),
                s1p,
                tg1,
                s2p,
                tg2,
                out_scale,
            )

        def _make_sdpa(idx: int):
            blk = blocks[idx]
            attn = blk.attn
            scale = attn.head_dim**-0.5

            def _sdpa(h, qkv_gpu, qkv_ane_t, k_txt, v_txt, rope_cos, rope_sin, tg1, s2p):
                qkv_ane = qkv_ane_t.T[None, :, :].astype(qkv_gpu.dtype)
                qkv_full = mx.concatenate([qkv_gpu, qkv_ane], axis=1)
                q_flat, k_flat, v_flat = mx.split(qkv_full, 3, axis=-1)
                if attn.use_fused_prologue and attn.norm_q.eps == attn.norm_k.eps == 1e-6:
                    q_h, k_h = fused_qk_norm_rope(
                        q_flat, k_flat, attn.norm_q.weight, attn.norm_k.weight, rope_cos, rope_sin, attn.num_heads, attn.head_dim
                    )
                else:
                    q_r = attn.norm_q(mx.reshape(q_flat, (1, seq_len, attn.num_heads, attn.head_dim)))
                    k_r = attn.norm_k(mx.reshape(k_flat, (1, seq_len, attn.num_heads, attn.head_dim)))
                    q_h = mx.transpose(attn._apply_rope(q_r, rope_cos, rope_sin), (0, 2, 1, 3))
                    k_h = mx.transpose(attn._apply_rope(k_r, rope_cos, rope_sin), (0, 2, 1, 3))
                v_h = mx.transpose(mx.reshape(v_flat, (1, seq_len, attn.num_heads, attn.head_dim)), (0, 2, 1, 3))
                k_all = mx.concatenate([k_txt, k_h], axis=2)
                v_all = mx.concatenate([v_txt, v_h], axis=2)
                sdpa_out = mx.fast.scaled_dot_product_attention(q_h, k_all, v_all, scale=scale)
                sdpa_flat = mx.reshape(mx.transpose(sdpa_out, (0, 2, 1, 3)), (1, seq_len, C_IN))
                if ane_out:
                    return sdpa_flat[:, :s_gpu_out, :], mx.contiguous(sdpa_flat[0, s_gpu_out:, :].T.astype(mx.float16))
                # If to_out stays on GPU, fuse to_out + residual1 + norm2 + FFN slice right here!
                h_next = h + tg1 * attn.to_out[0](sdpa_flat)
                mlp_in = blk.img_norm2(h_next) * s2p
                return h_next, mlp_in[:, :s_gpu_ffn, :], mx.contiguous(mlp_in[0, s_gpu_ffn:, :].T.astype(mx.float16))

            return mx.compile(_sdpa)

        def _make_mid(idx: int):
            blk = blocks[idx]
            def _mid(h, yo_gpu, yo_ane_t, tg1, s2p):
                yo_full = mx.concatenate([yo_gpu, yo_ane_t.T[None, :, :].astype(yo_gpu.dtype)], axis=1)
                h_next = h + tg1 * yo_full
                mlp_in = blk.img_norm2(h_next) * s2p
                return h_next, mlp_in[:, :s_gpu_ffn, :], mx.contiguous(mlp_in[0, s_gpu_ffn:, :].T.astype(mx.float16))
            return mx.compile(_mid)

        def _make_post_full(next_idx: int):
            bn = blocks[next_idx]
            def _post(h, yf_gpu, yf_ane_t, tg2, s1p):
                h_next = h + tg2 * mx.concatenate([yf_gpu, yf_ane_t.T[None, :, :].astype(yf_gpu.dtype)], axis=1)
                attn_in = bn.img_norm1(h_next) * s1p
                return h_next, attn_in[:, :s_gpu_qkv, :], mx.contiguous(attn_in[0, s_gpu_qkv:, :].T.astype(mx.float16))
            return mx.compile(_post)

        self._head_fn = mx.compile(_head_full)
        self._gpu_qkv_fns = [mx.compile(lambda xg, fn=packed_qkvs[i]: fn(xg)) for i in range(n_layers)]
        self._sdpa_fns = [_make_sdpa(i) for i in range(n_layers)]
        self._gpu_out_fns = (
            [mx.compile(lambda xg, l=blocks[i].attn.to_out[0]: l(xg)) for i in range(n_layers)] if ane_out else None
        )
        self._mid_fns = [_make_mid(i) for i in range(n_layers)] if ane_out else None
        self._gpu_ffn_fns = [mx.compile(lambda xg, fn=packed_ffns[i]: fn(xg)) for i in range(n_layers)]
        self._post_fns = [_make_post_full(i + 1) for i in range(n_layers - 1)]
        self._tail_fn = mx.compile(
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
        s_ane_ffn = SEQ_LEN_TO_ANE_TOKENS.get(seq_len, 0)

        if s_ane_ffn == 0 or self._ffn_pool is None or not tr.use_text_cache:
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
        cache = tr._text_caches.get(id(encoder_hidden_states))
        if cache is None or cache["geometry"] != geometry or cache["embedding"] is not encoder_hidden_states:
            cache = tr._build_text_cache(encoder_hidden_states, rope_cos, rope_sin, geometry)
            while len(tr._text_caches) >= 2:
                tr._text_caches.pop(next(iter(tr._text_caches)))
            tr._text_caches[id(encoder_hidden_states)] = cache

        text_kvs = cache["text_kvs"]
        img_cos = rope_cos[text_len:]
        img_sin = rope_sin[text_len:]

        self._ensure_compiled(seq_len)
        lib = self._lib
        n_layers = len(tr.transformer_blocks)
        yf_buf = self._get_buf("ffn", C_IN, s_ane_ffn)
        yf_ptr = yf_buf.ctypes.data

        # Fast path A: FFN-only ANE
        if not self.ane_qkv_enabled and not self.ane_out_enabled:
            h, xf_gpu, xf_ane_t, s1p, tg1, s2p, tg2, out_scale = self._head_fn(
                hidden_states, timestep, text_kvs[0][0], text_kvs[0][1], img_cos, img_sin
            )
            mx.eval(h, xf_gpu, xf_ane_t, s1p, tg1, s2p, tg2, out_scale)
            for i in range(n_layers):
                xa_np = np.array(xf_ane_t, copy=False)
                if lib.ane_pool_submit_async(self._ffn_pool, i, xa_np.ctypes.data, yf_ptr, s_ane_ffn) != 0:
                    raise RuntimeError(f"ANE FFN submit failed on layer {i}")
                yf_gpu = self._gpu_ffn_fns[i](xf_gpu)
                mx.eval(yf_gpu)
                if lib.ane_pool_wait(self._ffn_pool) != 0:
                    raise RuntimeError(f"ANE FFN wait failed on layer {i}")
                yf_ane_mx = mx.array(yf_buf)
                if i < n_layers - 1:
                    h, xf_gpu, xf_ane_t = self._post_fns[i](
                        h, yf_gpu, yf_ane_mx, text_kvs[i + 1][0], text_kvs[i + 1][1], img_cos, img_sin, s1p, tg1, s2p, tg2
                    )
                    mx.eval(h, xf_gpu, xf_ane_t)
                else:
                    out = self._tail_fn(h, yf_gpu, yf_ane_mx, tg2, out_scale)
                    mx.eval(out)
                    return out

        # Fast path B: Full-Block GPU + ANE (QKV + optional to_out + FFN)
        s_ane_qkv = SEQ_LEN_TO_ANE_QKV_TOKENS[seq_len]
        yq_buf = self._get_buf("qkv", C_QKV, s_ane_qkv)
        yq_ptr = yq_buf.ctypes.data
        s_ane_out = SEQ_LEN_TO_ANE_OUT_TOKENS[seq_len] if self.ane_out_enabled else 0
        yo_buf = self._get_buf("out", C_IN, s_ane_out) if self.ane_out_enabled else None
        yo_ptr = yo_buf.ctypes.data if yo_buf is not None else 0

        h, xq_gpu, xq_ane_t, s1p, tg1, s2p, tg2, out_scale = self._head_fn(hidden_states, timestep)
        mx.eval(h, xq_gpu, xq_ane_t, s1p, tg1, s2p, tg2, out_scale)

        for i in range(n_layers):
            # 1. Concurrent QKV (GPU ~61% || ANE ~39%)
            xq_np = np.array(xq_ane_t, copy=False)
            if lib.ane_pool_submit_async(self._qkv_pool, i, xq_np.ctypes.data, yq_ptr, s_ane_qkv) != 0:
                raise RuntimeError(f"ANE QKV submit failed on layer {i}")
            qkv_gpu = self._gpu_qkv_fns[i](xq_gpu)
            mx.eval(qkv_gpu)
            if lib.ane_pool_wait(self._qkv_pool) != 0:
                raise RuntimeError(f"ANE QKV wait failed on layer {i}")
            qkv_ane_mx = mx.array(yq_buf)

            # 2. Fused QK-Norm+RoPE + Flash SDPA (+ optional to_out on GPU or ANE)
            if self.ane_out_enabled:
                xo_gpu, xo_ane_t = self._sdpa_fns[i](
                    h, qkv_gpu, qkv_ane_mx, text_kvs[i][0], text_kvs[i][1], img_cos, img_sin, tg1, s2p
                )
                mx.eval(xo_gpu, xo_ane_t)

                # 3. Concurrent to_out (GPU ~66% || ANE ~34%)
                xo_np = np.array(xo_ane_t, copy=False)
                if lib.ane_pool_submit_async(self._out_pool, i, xo_np.ctypes.data, yo_ptr, s_ane_out) != 0:
                    raise RuntimeError(f"ANE to_out submit failed on layer {i}")
                yo_gpu = self._gpu_out_fns[i](xo_gpu)
                mx.eval(yo_gpu)
                if lib.ane_pool_wait(self._out_pool) != 0:
                    raise RuntimeError(f"ANE to_out wait failed on layer {i}")
                yo_ane_mx = mx.array(yo_buf)

                # 4. Residual1 + Norm2 + FFN slice
                h, xf_gpu, xf_ane_t = self._mid_fns[i](h, yo_gpu, yo_ane_mx, tg1, s2p)
                mx.eval(h, xf_gpu, xf_ane_t)
            else:
                h, xf_gpu, xf_ane_t = self._sdpa_fns[i](
                    h, qkv_gpu, qkv_ane_mx, text_kvs[i][0], text_kvs[i][1], img_cos, img_sin, tg1, s2p
                )
                mx.eval(h, xf_gpu, xf_ane_t)

            # 5. Concurrent SwiGLU FFN (GPU ~69% || ANE ~31%)
            xf_np = np.array(xf_ane_t, copy=False)
            if lib.ane_pool_submit_async(self._ffn_pool, i, xf_np.ctypes.data, yf_ptr, s_ane_ffn) != 0:
                raise RuntimeError(f"ANE FFN submit failed on layer {i}")
            yf_gpu = self._gpu_ffn_fns[i](xf_gpu)
            mx.eval(yf_gpu)
            if lib.ane_pool_wait(self._ffn_pool) != 0:
                raise RuntimeError(f"ANE FFN wait failed on layer {i}")
            yf_ane_mx = mx.array(yf_buf)

            # 6. Residual2 + Next Norm1 + QKV slice (or final output)
            if i < n_layers - 1:
                h, xq_gpu, xq_ane_t = self._post_fns[i](h, yf_gpu, yf_ane_mx, tg2, s1p)
                mx.eval(h, xq_gpu, xq_ane_t)
            else:
                out = self._tail_fn(h, yf_gpu, yf_ane_mx, tg2, out_scale)
                mx.eval(out)
                return out

        raise RuntimeError("Unreachable")

    def clear_compile_cache(self) -> None:
        self._compiled_seq_len = None
        self._head_fn = None
        self._gpu_qkv_fns = None
        self._sdpa_fns = None
        self._gpu_out_fns = None
        self._mid_fns = None
        self._gpu_ffn_fns = None
        self._post_fns = None
        self._tail_fn = None

    def unload(self) -> None:
        self.clear_compile_cache()
        self._bufs.clear()
        self._packed_ffns.clear()
        self._packed_qkvs.clear()
        for attr in ("_ffn_pool", "_qkv_pool", "_out_pool"):
            pool = getattr(self, attr, None)
            if pool is not None:
                self._lib.ane_pool_destroy(pool)
                setattr(self, attr, None)

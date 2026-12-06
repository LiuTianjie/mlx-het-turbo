"""End-to-end MLX (Metal GPU) + CoreML (Apple Neural Engine) heterogeneous FFN runner
for Qwen-Image-2.1-Turbo.

Splits each 7B DiT SwiGLU FFN layer (4096 -> 12288 -> 4096) across the Metal GPU
(~70% tokens, q8 packed gate+up) and the 16-core Apple Neural Engine (~30% tokens,
INT8 1x1-Conv CoreML with native FP16 I/O) simultaneously in the live denoising loop,
breaking the pure-GPU silicon ceiling with zero weight retraining.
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
from mflux.models.qwen21.model.qwen21_transformer.qwen21_transformer import Qwen21Transformer

# Exact Qwen-Image-2.1-Turbo FFN dimensions
C_IN = 4096
C_HID = 12288
NUM_LAYERS = 32

# Optimal ~30% ANE token slices (all multiples of 64) covering every supported Studio resolution:
#   512x512  (S=1024) -> GPU  704 + ANE  320 (31.2%)
#   512x768  (S=1536) -> GPU 1088 + ANE  448 (29.2%)
#   768x768  (S=2304) -> GPU 1600 + ANE  704 (30.6%)  [verified 1.40x live on M3 Max]
#   768x1024 (S=3072) -> GPU 2112 + ANE  960 (31.2%)
#   1024x1024(S=4096) -> GPU 2880 + ANE 1216 (29.7%)
SEQ_LEN_TO_ANE_TOKENS: dict[int, int] = {
    1024: 320,
    1536: 448,
    2304: 704,
    3072: 960,
    4096: 1216,
}
ANE_ENUMERATED_SHAPES: tuple[int, ...] = tuple(sorted(SEQ_LEN_TO_ANE_TOKENS.values()))
ANE_CACHE_SUBDIR = "Qwen-Image-2.1-Turbo-ane-int8"
MANIFEST_VERSION = 1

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
    lib.ane_pool_create.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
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


def is_ane_cache_ready(models_root: Path, num_layers: int = NUM_LAYERS) -> bool:
    """Return True if all compiled `.mlmodelc` FFN layers exist and match current spec."""
    cache_dir = models_root / ANE_CACHE_SUBDIR
    manifest_path = cache_dir / "manifest.json"
    if not manifest_path.exists():
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("version") != MANIFEST_VERSION:
            return False
        if tuple(manifest.get("shapes", [])) != ANE_ENUMERATED_SHAPES:
            return False
    except Exception:
        return False
    return all((cache_dir / f"layer_{i:02d}.mlmodelc").is_dir() for i in range(num_layers))


def _export_single_layer_worker(args: tuple[int, str, str, tuple[int, ...]]) -> tuple[int, float, bool]:
    """Subprocess worker: dequantizes one layer from safetensors -> CoreML INT8 -> `.mlmodelc`."""
    layer_idx, transformer_dir_str, cache_dir_str, shapes = args
    t0 = time.perf_counter()
    cache_dir = Path(cache_dir_str)
    mlc_path = cache_dir / f"layer_{layer_idx:02d}.mlmodelc"
    if mlc_path.is_dir() and any(
        (mlc_path / marker).exists() for marker in ("model.espresso.net", "model.mil", "coremldata.bin")
    ):
        return (layer_idx, 0.0, True)

    # Local imports keep parent process clean and each worker self-contained
    import warnings

    warnings.filterwarnings("ignore")
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

    import coremltools as ct
    import coremltools.models.datatypes as datatypes
    from coremltools.models import neural_network as ct_nn
    from coremltools.proto import FeatureTypes_pb2 as ft

    tdir = Path(transformer_dir_str)
    weight_map = json.loads((tdir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    prefix = f"transformer_blocks.{layer_idx}.img_mlp"

    # Load ONLY the 9 quantized tensors for this single layer via MLX lazy safetensors mmap
    shard_to_keys: dict[str, list[str]] = {}
    for proj_name in ("gate_layer", "proj", "out"):
        for suffix in ("weight", "scales", "biases"):
            k = f"{prefix}.{proj_name}.{suffix}"
            shard_to_keys.setdefault(weight_map[k], []).append(k)

    tensors: dict[str, mx.array] = {}
    for shard_name, keys in shard_to_keys.items():
        loaded = mx.load(str(tdir / shard_name))
        for k in keys:
            tensors[k] = loaded[k]
        del loaded

    def _deq_conv(proj_name: str) -> np.ndarray:
        w = mx.dequantize(
            tensors[f"{prefix}.{proj_name}.weight"],
            tensors[f"{prefix}.{proj_name}.scales"],
            tensors[f"{prefix}.{proj_name}.biases"],
            group_size=64,
            bits=8,
        )
        w_np = np.array(w.astype(mx.float16))
        return np.ascontiguousarray(w_np.T[None, None, :, :])

    w_gate = _deq_conv("gate_layer")
    w_up = _deq_conv("proj")
    w_down = _deq_conv("out")
    tensors.clear()
    mx.clear_cache()

    s0 = shapes[0]
    builder = ct_nn.NeuralNetworkBuilder(
        [("x", datatypes.Array(1, C_IN, 1, s0))],
        [("y", datatypes.Array(1, C_IN, 1, s0))],
        disable_rank5_shape_mapping=True,
    )
    builder.add_convolution(
        "gate_proj", C_IN, C_HID, 1, 1, 1, 1, "valid", 1,
        W=w_gate, b=None, has_bias=False, input_name="x", output_name="gate_pre",
    )
    builder.add_activation("gate_sig", "SIGMOID", "gate_pre", "gate_s")
    builder.add_elementwise("gate_silu", ["gate_pre", "gate_s"], "gate", "MULTIPLY")
    builder.add_convolution(
        "up_proj", C_IN, C_HID, 1, 1, 1, 1, "valid", 1,
        W=w_up, b=None, has_bias=False, input_name="x", output_name="up",
    )
    builder.add_elementwise("swiglu", ["gate", "up"], "mid", "MULTIPLY")
    builder.add_convolution(
        "down_proj", C_HID, C_IN, 1, 1, 1, 1, "valid", 1,
        W=w_down, b=None, has_bias=False, input_name="mid", output_name="y",
    )

    spec = builder.spec
    spec.specificationVersion = 7  # Required for native FLOAT16 MultiArray I/O on ANE
    for feat in (spec.description.input[0], spec.description.output[0]):
        feat.type.multiArrayType.dataType = ft.ArrayFeatureType.FLOAT16
        es = feat.type.multiArrayType.enumeratedShapes
        for s in shapes:
            es.shapes.add().shape.extend([1, C_IN, 1, s])

    model = ct.models.MLModel(spec, skip_model_load=True)
    model_q = ct_nn.quantization_utils.quantize_weights(model, nbits=8, quantization_mode="linear")

    ml_path = cache_dir / f"layer_{layer_idx:02d}.mlmodel"
    model_q.save(str(ml_path))
    lib = ensure_ane_bridge()
    rc = lib.ane_compile_model(str(ml_path).encode("utf-8"), str(mlc_path).encode("utf-8"))
    ml_path.unlink(missing_ok=True)
    if rc != 0:
        raise RuntimeError(f"CoreML compilation failed on layer {layer_idx} (rc={rc})")

    return (layer_idx, time.perf_counter() - t0, False)


def export_qwen21_ane_cache(
    models_root: Path,
    workers: int = 4,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> Path:
    """Export & compile all 32 Qwen-Image-2.1 SwiGLU FFN layers into INT8 ANE `.mlmodelc` cache."""
    model_dir = models_root / "Qwen-Image-2.1-Turbo-mflux-8bit"
    transformer_dir = model_dir / "transformer"
    if not (transformer_dir / "model.safetensors.index.json").exists():
        raise FileNotFoundError(f"Qwen-Image-2.1 transformer weights not found at {transformer_dir}")

    # Compile Swift dylib once in parent before spawning workers
    ensure_ane_bridge()

    cache_dir = models_root / ANE_CACHE_SUBDIR
    cache_dir.mkdir(parents=True, exist_ok=True)

    tasks = [(i, str(transformer_dir), str(cache_dir), ANE_ENUMERATED_SHAPES) for i in range(NUM_LAYERS)]
    done = 0
    t_all = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, min(workers, 6))) as ex:
        futures = [ex.submit(_export_single_layer_worker, t) for t in tasks]
        for fut in concurrent.futures.as_completed(futures):
            layer_idx, dt, skipped = fut.result()
            done += 1
            msg = (
                f"Layer {layer_idx:02d}/31 cached (skipped)"
                if skipped
                else f"Layer {layer_idx:02d}/31 compiled in {dt:.1f}s ({done}/{NUM_LAYERS})"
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
        "c_hid": C_HID,
        "shapes": list(ANE_ENUMERATED_SHAPES),
        "seq_len_map": {str(k): v for k, v in SEQ_LEN_TO_ANE_TOKENS.items()},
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
            # Rebind originals as zero-copy views into the packed buffers so total RAM stays identical
            g.weight, p.weight = mx.split(w, 2, axis=0)
            g.scales, p.scales = mx.split(s, 2, axis=0)
            g.biases, p.biases = mx.split(b, 2, axis=0)
            self.w = w
            self.s = s
            self.b = b
            self.bits = g.bits
            self.group_size = g.group_size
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


class Qwen21HeterogeneousRunner:
    """Live GPU + ANE concurrent DiT runner for Qwen21Transformer.

    Uses a cross-block fused mx.compile pipeline:
      - `head_fn`: timestep modulation + img_in + block[0] attention + norm2 + slice(x_gpu, x_ane_t)
      - Concurrent FFN for block i: ANE runs `x_ane_t` while Metal GPU runs packed `q8` FFN on `x_gpu`
      - `bridge_fns[i]`: fuses block[i] concat+residual WITH block[i+1] attention + norm2 + next slice
      - `tail_fn`: fuses block[31] concat+residual + norm_out + proj_out
    """

    def __init__(
        self,
        transformer: Qwen21Transformer,
        cache_dir: Path,
        active_layers: int = NUM_LAYERS,
        window_size: int | None = None,
    ) -> None:
        self.transformer = transformer
        self.cache_dir = cache_dir
        self.active_layers = min(active_layers, len(transformer.transformer_blocks))
        if window_size is None:
            mem_gb = float(mx.device_info().get("memory_size", 0)) / (1024**3)
            # 4-layer modulo ring buffer uses only ~1.45 GB wired RAM (vs 11.5 GB for 32 layers)
            # while hiding ~18ms/layer loads completely behind ~110ms GPU+ANE block execution.
            window_size = self.active_layers if mem_gb >= 60.0 else 4
        self.window_size = max(1, min(window_size, self.active_layers))
        self._lib = ensure_ane_bridge()
        self._pool = self._lib.ane_pool_create(self.active_layers, C_IN, self.window_size)

        # Pack GPU q8 gate+proj once (zero extra memory, ~5% faster GPU FFN)
        self._packed_ffns = [_PackedQ8GateUp(blk.img_mlp) for blk in transformer.transformer_blocks]

        # Register all layers (preloads initial window [0..window_size-1] immediately)
        for i in range(self.active_layers):
            mlc = cache_dir / f"layer_{i:02d}.mlmodelc"
            rc = self._lib.ane_pool_load_layer(self._pool, i, str(mlc).encode("utf-8"))
            if rc != 0:
                self.unload()
                raise RuntimeError(f"Failed to load ANE layer {i} from {mlc} (rc={rc})")

        self._ane_out_bufs: dict[int, np.ndarray] = {}
        self._compiled_seq_len: int | None = None
        self._head_fn = None
        self._gpu_ffn_fns: list | None = None
        self._bridge_fns: list | None = None
        self._tail_fn = None

    def _get_out_buf(self, s_ane: int) -> np.ndarray:
        buf = self._ane_out_bufs.get(s_ane)
        if buf is None:
            buf = np.empty((C_IN, s_ane), dtype=np.float16)
            self._ane_out_bufs[s_ane] = buf
        return buf

    def _ensure_compiled(self, seq_len: int, s_ane: int) -> None:
        if self._compiled_seq_len == seq_len and self._head_fn is not None:
            return

        s_gpu = seq_len - s_ane
        tr = self.transformer
        blocks = tr.transformer_blocks
        packed_ffns = self._packed_ffns
        n_layers = len(blocks)

        def _head(hidden_states, timestep, k_txt0, v_txt0, rope_cos, rope_sin):
            timestep_rows = mx.concatenate([timestep, mx.zeros((1,), dtype=timestep.dtype)])
            temb = tr.time_text_embed(timestep_rows)
            modulation = tr.modulation(temb)
            mod1, mod2 = mx.split(modulation, 2, axis=-1)
            scale1, gate1 = mx.split(mod1[0][None, None, :], 2, axis=-1)
            scale2, gate2 = mx.split(mod2[0][None, None, :], 2, axis=-1)
            s1p = 1.0 + scale1
            s2p = 1.0 + scale2
            tg1 = nn.tanh(gate1)
            tg2 = nn.tanh(gate2)
            out_scale = tr.norm_out.linear(nn.silu(temb))[0][None, None, :]

            h = tr.img_in(hidden_states)
            b0 = blocks[0]
            h = h + tg1 * b0.attn.image_attention(b0.img_norm1(h) * s1p, k_txt0, v_txt0, rope_cos, rope_sin)
            mlp_in = b0.img_norm2(h) * s2p
            x_gpu = mlp_in[:, :s_gpu, :]
            x_ane_t = mx.contiguous(mlp_in[0, s_gpu:, :].T.astype(mx.float16))
            return h, x_gpu, x_ane_t, s1p, tg1, s2p, tg2, out_scale

        def _make_gpu_ffn(idx: int):
            fn = packed_ffns[idx]
            return mx.compile(lambda xg: fn(xg))

        def _make_bridge(next_idx: int):
            b_next = blocks[next_idx]
            use_ane_next = next_idx < self.active_layers

            def _bridge(h, y_gpu, y_ane_t, k_txt, v_txt, rope_cos, rope_sin, s1p, tg1, s2p, tg2):
                y_ane = y_ane_t.T[None, :, :].astype(y_gpu.dtype)
                y_full = mx.concatenate([y_gpu, y_ane], axis=1)
                h = h + tg2 * y_full
                h = h + tg1 * b_next.attn.image_attention(b_next.img_norm1(h) * s1p, k_txt, v_txt, rope_cos, rope_sin)
                mlp_in = b_next.img_norm2(h) * s2p
                if use_ane_next:
                    return h, mlp_in[:, :s_gpu, :], mx.contiguous(mlp_in[0, s_gpu:, :].T.astype(mx.float16))
                return h, mlp_in, mlp_in[:, :1, :]

            return mx.compile(_bridge)

        def _tail(h, y_gpu, y_ane_t, tg2, out_scale):
            y_ane = y_ane_t.T[None, :, :].astype(y_gpu.dtype)
            h = h + tg2 * mx.concatenate([y_gpu, y_ane], axis=1)
            return tr.proj_out(tr.norm_out(h, out_scale))

        # Only compile gpu_ffn_fns and tail_fn per seq_len (they are prompt-length invariant!)
        self._head_fn = mx.compile(_head)
        self._gpu_ffn_fns = [_make_gpu_ffn(i) for i in range(n_layers)]
        self._bridge_fns = [_make_bridge(i + 1) for i in range(n_layers - 1)]
        self._tail_fn = mx.compile(_tail)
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
        s_ane = SEQ_LEN_TO_ANE_TOKENS.get(seq_len, 0)

        # Fallback cleanly to stock path if resolution not in ANE map or prompt has padding mask
        if s_ane == 0 or self._pool is None or not tr.use_text_cache:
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

        self._ensure_compiled(seq_len, s_ane)
        assert self._head_fn is not None and self._gpu_ffn_fns is not None
        assert self._bridge_fns is not None and self._tail_fn is not None

        y_ane_np = self._get_out_buf(s_ane)
        out_ptr = y_ane_np.ctypes.data
        lib = self._lib
        pool = self._pool
        n_layers = len(tr.transformer_blocks)

        # Head + Block 0 Attention + Norm2 + slice
        h, x_gpu, x_ane_t, s1p, tg1, s2p, tg2, out_scale = self._head_fn(
            hidden_states, timestep, text_kvs[0][0], text_kvs[0][1], img_cos, img_sin
        )
        mx.eval(h, x_gpu, x_ane_t, s1p, tg1, s2p, tg2, out_scale)

        for i in range(n_layers):
            if i < self.active_layers:
                x_ane_np = np.array(x_ane_t, copy=False)
                rc = lib.ane_pool_submit_async(pool, i, x_ane_np.ctypes.data, out_ptr, s_ane)
                if rc != 0:
                    raise RuntimeError(f"ANE submit failed on layer {i} (rc={rc})")
                y_gpu = self._gpu_ffn_fns[i](x_gpu)
                mx.eval(y_gpu)
                rc_w = lib.ane_pool_wait(pool)
                if rc_w != 0:
                    raise RuntimeError(f"ANE wait failed on layer {i} (rc={rc_w})")
                y_ane_mx = mx.array(y_ane_np)
            else:
                y_gpu = self._gpu_ffn_fns[i](x_gpu)
                mx.eval(y_gpu)
                y_ane_mx = mx.zeros((C_IN, 0), dtype=mx.float16)

            if i < n_layers - 1:
                h, x_gpu, x_ane_t = self._bridge_fns[i](
                    h, y_gpu, y_ane_mx, text_kvs[i + 1][0], text_kvs[i + 1][1], img_cos, img_sin, s1p, tg1, s2p, tg2
                )
                mx.eval(h, x_gpu, x_ane_t)
            else:
                out = self._tail_fn(h, y_gpu, y_ane_mx, tg2, out_scale)
                mx.eval(out)
                return out

        raise RuntimeError("Unreachable")

    def clear_compile_cache(self) -> None:
        self._compiled_seq_len = None
        self._head_fn = None
        self._gpu_ffn_fns = None
        self._bridge_fns = None
        self._tail_fn = None

    def unload(self) -> None:
        self.clear_compile_cache()
        self._ane_out_bufs.clear()
        self._packed_ffns.clear()
        if self._pool is not None:
            self._lib.ane_pool_destroy(self._pool)
            self._pool = None

"""Heterogeneous Metal GPU + Apple Neural Engine Long-Context LLM SwiGLU Prefill.

Provides `HetLLMPrefillBlock`, a drop-in `mlx.nn.Module` wrapper that accelerates any SwiGLU
feed-forward network (`gate_proj`/`up_proj`/`down_proj`, `w1`/`w3`/`w2`, or `gate_layer`/`proj`/`out`)
during long-context LLM prefill (`[1, L, C]`) by partitioning tokens across:
  - Metal GPU (`simdgroup_matrix` / M5–M6 NAX) on `[0 : s_gpu]`
  - Apple Neural Engine (`HetANEPool` zero-copy IOSurface + DLPack) on `[s_gpu : L]`

Decode steps (`L < min_prefill_tokens`, e.g. `L = 1`) bypass ANE completely with zero dispatch
overhead and execute directly on Metal GPU. Token split ratios automatically use the host's
calibrated Auto-Nash profile (`core.tuner`) or generation-aware defaults (`core.chip`, M1–M6+).
"""

from __future__ import annotations

import json
import math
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
from mlx_het_turbo.core.lora import HetLoRAOverlay
from mlx_het_turbo.core.runtime import HetANEPool
from mlx_het_turbo.core.tuner import AutoNashProfile, load_calibrated_profile


class SwiGLUMLP(nn.Module):
    """Standard Llama / Qwen3 style SwiGLU MLP (`down_proj(silu(gate_proj(x)) * up_proj(x))`)."""

    def __init__(self, c_in: int, c_hid: int, bias: bool = False) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(c_in, c_hid, bias=bias)
        self.up_proj = nn.Linear(c_in, c_hid, bias=bias)
        self.down_proj = nn.Linear(c_hid, c_in, bias=bias)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


def extract_swiglu_projections(mlp: nn.Module) -> tuple[nn.Module, nn.Module, nn.Module]:
    """Resolve `(gate_proj, up_proj, down_proj)` from common MLX LLM & DiT SwiGLU modules.

    Supports:
      - Qwen2 / Qwen3 / Llama / Mistral / Gemma / DeepSeek: `(gate_proj, up_proj, down_proj)`
      - Z-Image / original Llama: `(w1, w3, w2)`
      - Qwen-Image-2.1 DiT: `(gate_layer, proj, out)`
    """
    for g_name, u_name, d_name in (
        ("gate_proj", "up_proj", "down_proj"),
        ("w1", "w3", "w2"),
        ("gate_layer", "proj", "out"),
    ):
        if hasattr(mlp, g_name) and hasattr(mlp, u_name) and hasattr(mlp, d_name):
            return getattr(mlp, g_name), getattr(mlp, u_name), getattr(mlp, d_name)
    raise TypeError(
        f"Unsupported SwiGLU module {type(mlp).__name__}: expected attributes "
        "(gate_proj, up_proj, down_proj), (w1, w3, w2), or (gate_layer, proj, out)."
    )


def _linear_dims(layer: nn.Module) -> tuple[int, int]:
    """Return `(c_out, c_in)` for `nn.Linear` or `nn.QuantizedLinear`."""
    if isinstance(layer, nn.QuantizedLinear):
        c_out = int(layer.scales.shape[0])
        c_in = int(layer.scales.shape[1]) * int(layer.group_size)
        return c_out, c_in
    w = getattr(layer, "weight", None)
    if w is None or w.ndim != 2:
        raise TypeError(f"Expected Linear or QuantizedLinear with 2D weight, got {type(layer).__name__}")
    return int(w.shape[0]), int(w.shape[1])


def _dequantize_linear_weight(
    layer: nn.Module,
    dtype: mx.Dtype = mx.float16,
    scale: float = 1.0,
) -> mx.array:
    """Return dense `(c_out, c_in)` weight matrix from `nn.Linear` or `nn.QuantizedLinear`."""
    if isinstance(layer, nn.QuantizedLinear):
        w = mx.dequantize(
            layer.weight,
            layer.scales,
            layer.biases,
            group_size=layer.group_size,
            bits=layer.bits,
        )
    else:
        w = layer.weight
    if scale != 1.0:
        w = w.astype(mx.float32) * float(scale)
    return w.astype(dtype)


def _choose_sram_chunks(c_hid: int, max_chunk_dim: int = 2048) -> int:
    """Choose the smallest divisor `n_chunks` of `c_hid` keeping each chunk `<= max_chunk_dim`."""
    if c_hid <= max_chunk_dim:
        return 1
    min_chunks = max(1, math.ceil(c_hid / max_chunk_dim))
    for n in range(min_chunks, c_hid + 1):
        if c_hid % n == 0:
            return n
    return 1


def _mlc_complete(path: Path) -> bool:
    return path.is_dir() and any(
        (path / marker).exists() for marker in ("model.espresso.net", "model.mil", "coremldata.bin")
    )


def plan_ane_token_chunks(
    seq_len: int,
    target_ane: int,
    ane_shapes: tuple[int, ...],
    *,
    min_prefill_tokens: int = 512,
    min_gpu_tokens: int = 128,
    prefer_dual: bool = False,
) -> tuple[int, ...]:
    """Plan one or more valid compiled ANE token-slice shapes summing to `<= seq_len - min_gpu_tokens`.

    Supports both single-shot prefill (`L = 1024..2048`), M6 Dual-Stream balanced pairs, and
    multi-chunk long-context prefill (`L = 4096..32768+`) without recompiling `.mlmodelc`.
    """
    if seq_len < min_prefill_tokens or target_ane <= 0 or not ane_shapes:
        return ()
    valid = tuple(sorted({int(s) for s in ane_shapes if int(s) > 0}))
    if not valid:
        return ()

    max_ane = seq_len - max(1, min_gpu_tokens)
    min_shape = valid[0]
    if max_ane < min_shape or target_ane < min_shape // 2:
        return ()

    clamped_target = min(target_ane, max_ane)

    # Evaluate best single-shot shape
    single_cands = [s for s in valid if s <= max_ane]
    best_single: tuple[int, ...] = ()
    best_single_err = 10**9
    if single_cands:
        s1 = min(single_cands, key=lambda s: (abs(s - clamped_target), -s))
        best_single = (s1,)
        best_single_err = abs(s1 - clamped_target)

    # Evaluate best balanced 2-chunk pair (for M6 dual-stream or target > max single shape)
    best_pair: tuple[int, ...] = ()
    best_pair_err = 10**9
    for a in single_cands:
        for b in single_cands:
            if a > b:
                continue
            tot = a + b
            if tot > max_ane:
                continue
            if abs(b - a) > max(512, b // 2):
                continue
            err = abs(tot - clamped_target)
            if err < best_pair_err or (err == best_pair_err and best_pair and abs(b - a) < abs(best_pair[1] - best_pair[0])):
                best_pair = (a, b)
                best_pair_err = err

    if prefer_dual and best_pair and best_pair_err <= best_single_err + 128:
        return best_pair

    if clamped_target <= valid[-1]:
        if best_pair and best_pair_err + 96 < best_single_err:
            return best_pair
        return best_single

    # Long-context greedy tiling (L = 4096, 8192, 16384, ...): tile valid shapes up to target
    chunks: list[int] = []
    remaining = clamped_target
    max_s = single_cands[-1]
    while remaining >= min_shape:
        if remaining >= max_s:
            chunks.append(max_s)
            remaining -= max_s
        else:
            fit = [s for s in single_cands if s <= remaining]
            if not fit:
                break
            pick = fit[-1]
            # Check if stepping up one shape is closer without violating max_ane
            used = sum(chunks)
            above = [s for s in single_cands if s > remaining and used + s <= max_ane]
            if above and abs(above[0] - remaining) < abs(pick - remaining):
                pick = above[0]
            chunks.append(pick)
            break

    if not chunks:
        return best_single
    return tuple(chunks)


def _swiglu_dense_raw(x: mx.array, w_gate: mx.array, w_up: mx.array, w_down: mx.array) -> mx.array:
    return (nn.silu(x @ w_gate.T) * (x @ w_up.T)) @ w_down.T


_swiglu_dense_compiled = mx.compile(_swiglu_dense_raw, shapeless=True)


class HetLLMPrefillBlock(nn.Module):
    """Drop-in heterogeneous Metal GPU + ANE SwiGLU prefill block for MLX LLMs.

    Wraps any `mlx.nn.Module` SwiGLU MLP (`gate_proj/up_proj/down_proj`, `w1/w3/w2`, or
    `gate_layer/proj/out`) and co-schedules long-context prefill `[1, L, C]` across Metal GPU
    and `HetANEPool` (zero-copy IOSurface + DLPack) using the host's Auto-Nash split ratio.
    """

    def __init__(
        self,
        mlp: nn.Module,
        ane_pool: HetANEPool | None = None,
        layer_idx: int = 0,
        ane_shapes: tuple[int, ...] = (),
        *,
        use_bf16_gpu: bool = True,
        ane_ratio: float | None = None,
        min_prefill_tokens: int = 512,
        min_gpu_tokens: int = 128,
        output_scale: float = 1.0,
        zero_copy: bool = True,
        dual_stream: bool | None = None,
        lora_overlay: HetLoRAOverlay | None = None,
        lora_target_key: str | None = None,
        chip: ChipProfile | None = None,
        calibrated_profile: AutoNashProfile | None = None,
        owns_pool: bool = False,
    ) -> None:
        super().__init__()
        self.mlp = mlp
        gate_mod, up_mod, down_mod = extract_swiglu_projections(mlp)
        c_hid, c_in = _linear_dims(gate_mod)
        c_out, c_hid_down = _linear_dims(down_mod)
        if c_out != c_in or c_hid_down != c_hid:
            raise ValueError(
                f"Inconsistent SwiGLU dims: gate=({c_hid}, {c_in}), down=({c_out}, {c_hid_down})"
            )

        self.c_in = c_in
        self.c_hid = c_hid
        self._pool = ane_pool
        self._owns_pool = owns_pool
        self._layer_idx = int(layer_idx)
        self._ane_shapes = tuple(sorted({int(s) for s in ane_shapes if int(s) > 0}))
        self._use_bf16_gpu = bool(use_bf16_gpu)
        self._explicit_ane_ratio = ane_ratio
        self._min_prefill_tokens = int(min_prefill_tokens)
        self._min_gpu_tokens = int(min_gpu_tokens)
        self._output_scale = float(output_scale)
        self._zero_copy = bool(zero_copy)
        self._lora_overlay = lora_overlay
        self._lora_target_key = lora_target_key

        self._chip = chip or detect_chip_profile()
        self._cal = calibrated_profile if calibrated_profile is not None else load_calibrated_profile(self._chip)

        if dual_stream is not None:
            self._dual_stream = bool(dual_stream)
        elif self._cal is not None:
            self._dual_stream = bool(self._cal.dual_ane_recommended)
        else:
            self._dual_stream = bool(self._chip.has_dual_ane)

        # Optional dense BF16 GPU cache when wrapping un-biased linear layers for peak simdgroup_matrix/NAX throughput
        has_bias = any(getattr(m, "bias", None) is not None for m in (gate_mod, up_mod, down_mod))
        self._dense_weights: tuple[mx.array, mx.array, mx.array] | None = None
        if self._use_bf16_gpu and not has_bias:
            wg = _dequantize_linear_weight(gate_mod, dtype=mx.bfloat16)
            wu = _dequantize_linear_weight(up_mod, dtype=mx.bfloat16)
            wd = _dequantize_linear_weight(down_mod, dtype=mx.bfloat16)
            mx.eval(wg, wu, wd)
            self._dense_weights = (wg, wu, wd)

        self.last_dispatch: dict[str, Any] = {}

    @property
    def ane_active(self) -> bool:
        return self._pool is not None and bool(self._ane_shapes)

    @property
    def chip(self) -> ChipProfile:
        return self._chip

    @property
    def ane_ratio(self) -> float:
        """Resolved Auto-Nash FFN ANE token fraction for this host."""
        if self._explicit_ane_ratio is not None:
            return float(max(0.0, min(0.90, self._explicit_ane_ratio)))
        if self._cal is not None:
            _, ffn_frac, _ = self._cal.ratios_for(use_bf16=self._use_bf16_gpu)
            return float(ffn_frac)
        _, ffn_frac, _ = self._chip.default_ane_ratios(use_bf16=self._use_bf16_gpu, is_v3=True)
        return float(ffn_frac)

    @property
    def dual_stream_active(self) -> bool:
        return bool(self._dual_stream and self._pool is not None and self._pool.supports_dual_stream)

    def plan_partition(self, seq_len: int) -> tuple[int, tuple[int, ...]]:
        """Return `(s_gpu, ane_chunks)` for a sequence of length `seq_len`."""
        if not self.ane_active or seq_len < self._min_prefill_tokens:
            return (seq_len, ())
        ratio = self.ane_ratio
        if ratio <= 0.0:
            return (seq_len, ())
        target_ane = int(round(seq_len * ratio))
        chunks = plan_ane_token_chunks(
            seq_len=seq_len,
            target_ane=target_ane,
            ane_shapes=self._ane_shapes,
            min_prefill_tokens=self._min_prefill_tokens,
            min_gpu_tokens=self._min_gpu_tokens,
            prefer_dual=self.dual_stream_active,
        )
        s_ane = sum(chunks)
        return (seq_len - s_ane, chunks)

    def forward_gpu_only(self, x: mx.array) -> mx.array:
        """Execute 100% on Metal GPU (used for decode steps and pure-GPU benchmarking)."""
        if self._dense_weights is not None:
            wg, wu, wd = self._dense_weights
            x_in = x if x.dtype == wg.dtype else x.astype(wg.dtype)
            y = _swiglu_dense_compiled(x_in, wg, wu, wd)
            y = y if y.dtype == x.dtype else y.astype(x.dtype)
        else:
            y = self.mlp(x)
        if self._lora_overlay is not None and self._lora_target_key:
            y = self._lora_overlay.apply(self._lora_target_key, x, y)
        return y

    def __call__(self, x: mx.array) -> mx.array:
        squeeze_batch = x.ndim == 2
        x3 = x[None, :, :] if squeeze_batch else x
        if x3.ndim != 3:
            raise ValueError(f"Expected 2D [L, C] or 3D [B, L, C] tensor, got shape {tuple(x.shape)}")

        batch, seq_len, dim = int(x3.shape[0]), int(x3.shape[1]), int(x3.shape[2])
        if dim != self.c_in:
            raise ValueError(f"Channel mismatch: input C={dim}, expected C={self.c_in}")

        s_gpu, ane_chunks = (self.plan_partition(seq_len) if batch == 1 else (seq_len, ()))
        if not ane_chunks or self._pool is None:
            self.last_dispatch = {
                "seq_len": seq_len,
                "s_gpu": seq_len,
                "s_ane": 0,
                "ane_chunks": (),
                "used_ane": False,
                "dual_stream": False,
            }
            out = self.forward_gpu_only(x3)
            return out[0] if squeeze_batch else out

        out = self._forward_heterogeneous(x3, s_gpu=s_gpu, ane_chunks=ane_chunks)
        return out[0] if squeeze_batch else out

    def _forward_heterogeneous(
        self,
        x3: mx.array,
        s_gpu: int,
        ane_chunks: tuple[int, ...],
    ) -> mx.array:
        assert self._pool is not None
        out_dtype = x3.dtype
        seq_len = int(x3.shape[1])
        s_ane_total = sum(ane_chunks)
        x_gpu = x3[:, :s_gpu, :]

        # 1. Materialize contiguous FP16 [C_in, s_k] slices for zero-copy IOSurface submission
        ane_inputs: list[mx.array] = []
        offset = s_gpu
        for s_k in ane_chunks:
            x_cs = mx.contiguous(x3[0, offset : offset + s_k, :].T.astype(mx.float16))
            ane_inputs.append(x_cs)
            offset += s_k
        mx.eval(*ane_inputs)

        # 2. Zero-bubble GPU-first dispatch: launch Metal GPU BEFORE CoreML/ANE submission
        if self._dense_weights is not None:
            wg, wu, wd = self._dense_weights
            xg_in = x_gpu if x_gpu.dtype == wg.dtype else x_gpu.astype(wg.dtype)
            y_gpu = _swiglu_dense_compiled(xg_in, wg, wu, wd)
            if y_gpu.dtype != out_dtype:
                y_gpu = y_gpu.astype(out_dtype)
        else:
            y_gpu = self.mlp(x_gpu)
        mx.async_eval(y_gpu)

        # 3. Execute ANE chunk(s) concurrently via zero-copy IOSurface + DLPack
        scale_arr = mx.array(self._output_scale, dtype=out_dtype) if self._output_scale != 1.0 else None
        use_dual = self.dual_stream_active and len(ane_chunks) >= 2
        y_parts: list[mx.array] = [y_gpu]

        if use_dual:
            idx = 0
            n_chunks = len(ane_chunks)
            while idx < n_chunks:
                if idx + 1 < n_chunks:
                    s0, s1 = ane_chunks[idx], ane_chunks[idx + 1]
                    is_last = (idx + 2) >= n_chunks
                    try:
                        self._pool.submit(self._layer_idx, ane_inputs[idx], slide_after=False, slot_idx=0)
                        self._pool.submit(self._layer_idx, ane_inputs[idx + 1], slide_after=is_last, slot_idx=1)
                        ya0 = self._pool.wait(s0, zero_copy=self._zero_copy, slot_idx=0)
                        ya1 = self._pool.wait(s1, zero_copy=self._zero_copy, slot_idx=1)
                        p0 = ya0.T[None, :, :].astype(out_dtype)
                        p1 = ya1.T[None, :, :].astype(out_dtype)
                        if scale_arr is not None:
                            p0 = p0 * scale_arr
                            p1 = p1 * scale_arr
                        if is_last:
                            y_parts.extend((p0, p1))
                            y_merged = mx.concatenate(y_parts, axis=1)
                            mx.eval(y_merged)
                            y_parts = [y_merged]
                        else:
                            pair_cat = mx.concatenate([p0, p1], axis=1)
                            mx.eval(pair_cat)
                            y_parts.append(pair_cat)
                    finally:
                        self._pool.release()
                    idx += 2
                else:
                    s0 = ane_chunks[idx]
                    try:
                        self._pool.submit(self._layer_idx, ane_inputs[idx], slide_after=True, slot_idx=0)
                        ya0 = self._pool.wait(s0, zero_copy=self._zero_copy, slot_idx=0)
                        p0 = ya0.T[None, :, :].astype(out_dtype)
                        if scale_arr is not None:
                            p0 = p0 * scale_arr
                        y_parts.append(p0)
                        y_merged = mx.concatenate(y_parts, axis=1)
                        mx.eval(y_merged)
                        y_parts = [y_merged]
                    finally:
                        self._pool.release()
                    idx += 1
            y_out = y_parts[0]
        else:
            n_chunks = len(ane_chunks)
            for i, (s_k, x_cs) in enumerate(zip(ane_chunks, ane_inputs)):
                is_last = i == n_chunks - 1
                try:
                    self._pool.submit(self._layer_idx, x_cs, slide_after=is_last, slot_idx=0)
                    ya = self._pool.wait(s_k, zero_copy=self._zero_copy, slot_idx=0)
                    part = ya.T[None, :, :].astype(out_dtype)
                    if scale_arr is not None:
                        part = part * scale_arr
                    if is_last:
                        y_parts.append(part)
                        y_merged = mx.concatenate(y_parts, axis=1)
                        mx.eval(y_merged)
                        y_parts = [y_merged]
                    else:
                        mx.eval(part)
                        y_parts.append(part)
                finally:
                    self._pool.release()
            y_out = y_parts[0]

        if self._lora_overlay is not None and self._lora_target_key:
            y_out = self._lora_overlay.apply(self._lora_target_key, x3, y_out)

        self.last_dispatch = {
            "seq_len": seq_len,
            "s_gpu": s_gpu,
            "s_ane": s_ane_total,
            "ane_chunks": ane_chunks,
            "used_ane": True,
            "dual_stream": use_dual,
        }
        return y_out

    @classmethod
    def from_mlmodelc(
        cls,
        mlp: nn.Module,
        mlc_path: Path | str,
        ane_shapes: tuple[int, ...],
        *,
        output_scale: float = 1.0,
        use_bf16_gpu: bool = True,
        ane_ratio: float | None = None,
        min_prefill_tokens: int = 512,
        min_gpu_tokens: int = 128,
        zero_copy: bool = True,
        dual_stream: bool | None = None,
        lora_overlay: HetLoRAOverlay | None = None,
        lora_target_key: str | None = None,
    ) -> "HetLLMPrefillBlock":
        """Attach an existing compiled `.mlmodelc` SwiGLU layer to `mlp` via an owned `HetANEPool`."""
        gate_mod, _, _ = extract_swiglu_projections(mlp)
        _, c_in = _linear_dims(gate_mod)
        pool = HetANEPool(num_layers=1, c_in=c_in, c_out=c_in, window_size=1)
        try:
            pool.register_layer(0, Path(mlc_path))
        except Exception:
            pool.close()
            raise
        return cls(
            mlp=mlp,
            ane_pool=pool,
            layer_idx=0,
            ane_shapes=ane_shapes,
            use_bf16_gpu=use_bf16_gpu,
            ane_ratio=ane_ratio,
            min_prefill_tokens=min_prefill_tokens,
            min_gpu_tokens=min_gpu_tokens,
            output_scale=output_scale,
            zero_copy=zero_copy,
            dual_stream=dual_stream,
            lora_overlay=lora_overlay,
            lora_target_key=lora_target_key,
            owns_pool=True,
        )

    @classmethod
    def from_mlp(
        cls,
        mlp: nn.Module,
        mlc_path: Path | str,
        *,
        shapes: tuple[int, ...] = (512, 768, 1024, 1536),
        n_chunks: int | None = None,
        headroom: float = 1.0,
        prefer_mil: bool | None = None,
        use_bf16_gpu: bool = True,
        ane_ratio: float | None = None,
        min_prefill_tokens: int = 512,
        min_gpu_tokens: int = 128,
        zero_copy: bool = True,
        dual_stream: bool | None = None,
        lora_overlay: HetLoRAOverlay | None = None,
        lora_target_key: str | None = None,
    ) -> tuple["HetLLMPrefillBlock", str]:
        """Export any `mlx.nn.Module` SwiGLU MLP to SRAM-chunked `.mlmodelc` and return `(block, ane_format)`."""
        from mlx_het_turbo.optimizations.qwen21_ane_ffn import compile_sram_ffn_mlc

        gate_mod, up_mod, down_mod = extract_swiglu_projections(mlp)
        c_hid, c_in = _linear_dims(gate_mod)
        chunks = n_chunks if n_chunks is not None else _choose_sram_chunks(c_hid)

        wg = np.ascontiguousarray(np.array(_dequantize_linear_weight(gate_mod, mx.float16))[:, :, None, None])
        wu = np.ascontiguousarray(
            np.array(_dequantize_linear_weight(up_mod, mx.float16, scale=1.0 / headroom))[:, :, None, None]
        )
        wd = np.ascontiguousarray(np.array(_dequantize_linear_weight(down_mod, mx.float16))[:, :, None, None])

        mlc = Path(mlc_path)
        mlc.parent.mkdir(parents=True, exist_ok=True)
        ane_fmt = compile_sram_ffn_mlc(
            w_gate_oihw=wg,
            w_up_oihw=wu,
            w_down_oihw=wd,
            c_in=c_in,
            c_hid=c_hid,
            n_chunks=chunks,
            shapes=shapes,
            tmp_stem=mlc.with_suffix(""),
            mlc_path=mlc,
            prefer_mil=prefer_mil,
        )
        block = cls.from_mlmodelc(
            mlp=mlp,
            mlc_path=mlc,
            ane_shapes=shapes,
            output_scale=headroom,
            use_bf16_gpu=use_bf16_gpu,
            ane_ratio=ane_ratio,
            min_prefill_tokens=min_prefill_tokens,
            min_gpu_tokens=min_gpu_tokens,
            zero_copy=zero_copy,
            dual_stream=dual_stream,
            lora_overlay=lora_overlay,
            lora_target_key=lora_target_key,
        )
        return block, ane_fmt

    def close(self) -> None:
        if self._owns_pool and self._pool is not None:
            self._pool.close()
            self._pool = None

    def __enter__(self) -> "HetLLMPrefillBlock":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


@dataclass(frozen=True)
class LLMPrefillBenchmarkResult:
    chip_label: str
    source: str
    ane_format: str
    seq_len: int
    c_in: int
    c_hid: int
    s_gpu: int
    s_ane: int
    ane_chunks: tuple[int, ...]
    ane_ratio: float
    dual_stream: bool
    gpu_only_ms: float
    het_gpu_ane_ms: float
    speedup: float
    gpu_tflops: float
    het_tflops: float
    max_abs_diff: float
    mean_abs_diff: float
    cosine_similarity: float
    ane_slice_cosine_similarity: float
    numerically_equivalent: bool

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["ane_chunks"] = list(self.ane_chunks)
        return d

    def format_report(self) -> str:
        status = "PASS" if self.numerically_equivalent else "WARN"
        return (
            f"[HetLLMPrefill] {self.chip_label}\n"
            f"  Source     : {self.source} ({self.ane_format})\n"
            f"  Workload   : [1, {self.seq_len}, {self.c_in}] SwiGLU (C_hid={self.c_hid})\n"
            f"  Partition  : GPU={self.s_gpu} tok + ANE={self.s_ane} tok "
            f"(chunks={list(self.ane_chunks)}, ratio={self.ane_ratio:.3f}, dual={self.dual_stream})\n"
            f"  TTFT Block : GPU-only {self.gpu_only_ms:.2f} ms ({self.gpu_tflops:.2f} TF) -> "
            f"GPU+ANE {self.het_gpu_ane_ms:.2f} ms ({self.het_tflops:.2f} TF) | "
            f"speedup={self.speedup:.2f}x\n"
            f"  Accuracy   : [{status}] max_diff={self.max_abs_diff:.5f}, "
            f"mean_diff={self.mean_abs_diff:.5f}, cos={self.cosine_similarity:.6f} "
            f"(ANE slice cos={self.ane_slice_cosine_similarity:.6f})"
        )


def _load_q8_layer_to_mlp(
    transformer_dir: Path,
    prefix: str,
    proj_names: tuple[str, str, str],
    dtype: mx.Dtype = mx.bfloat16,
) -> SwiGLUMLP:
    """Load a single layer's 3 SwiGLU projections from an mflux 8-bit safetensors shard index."""
    idx_path = transformer_dir / "model.safetensors.index.json"
    weight_map: dict[str, str] = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
    keys = [f"{prefix}.{p}.{s}" for p in proj_names for s in ("weight", "scales", "biases")]
    shard_to_keys: dict[str, list[str]] = {}
    for k in keys:
        shard_to_keys.setdefault(weight_map[k], []).append(k)

    tensors: dict[str, mx.array] = {}
    for shard_name, skeys in shard_to_keys.items():
        loaded = mx.load(str(transformer_dir / shard_name))
        for k in skeys:
            tensors[k] = loaded[k]
        del loaded

    def _deq(p: str) -> mx.array:
        return mx.dequantize(
            tensors[f"{prefix}.{p}.weight"],
            tensors[f"{prefix}.{p}.scales"],
            tensors[f"{prefix}.{p}.biases"],
            group_size=64,
            bits=8,
        ).astype(dtype)

    w_gate = _deq(proj_names[0])
    w_up = _deq(proj_names[1])
    w_down = _deq(proj_names[2])
    mx.eval(w_gate, w_up, w_down)
    tensors.clear()
    mx.clear_cache()

    c_hid, c_in = int(w_gate.shape[0]), int(w_gate.shape[1])
    mlp = SwiGLUMLP(c_in=c_in, c_hid=c_hid, bias=False)
    mlp.gate_proj.weight = w_gate
    mlp.up_proj.weight = w_up
    mlp.down_proj.weight = w_down
    return mlp


def _try_find_cached_ffn(
    models_root: Path | None,
) -> tuple[Path, Path, str, tuple[str, str, str], tuple[int, ...], float, str, str] | None:
    """Locate a cached `.mlmodelc` FFN layer AND its matching safetensors weights for zero-compile verification."""
    roots: list[Path] = []
    if models_root is not None:
        roots.append(Path(models_root))
    else:
        cwd_models = Path.cwd() / "models"
        repo_models = Path(__file__).resolve().parents[3] / "models"
        for r in (cwd_models, repo_models):
            if r.is_dir() and r not in roots:
                roots.append(r)

    specs = (
        (
            "Qwen-Image-2.1-Turbo-ane-int8",
            "layer_01.mlmodelc",
            "Qwen-Image-2.1-Turbo-mflux-8bit/transformer",
            "transformer_blocks.1.img_mlp",
            ("gate_layer", "proj", "out"),
            "shapes",
        ),
        (
            "z-image-turbo-ane-int8",
            "ffn_01.mlmodelc",
            "z-image-turbo-mflux-q8/transformer",
            "layers.1.feed_forward",
            ("w1", "w3", "w2"),
            "ffn_shapes",
        ),
    )

    for root in roots:
        if not root.is_dir():
            continue
        for ane_sub, mlc_name, tf_sub, key_prefix, proj_names, shape_key in specs:
            ane_dir = root / ane_sub
            mlc_path = ane_dir / mlc_name
            tf_dir = root / tf_sub
            mf_path = ane_dir / "manifest.json"
            if not (_mlc_complete(mlc_path) and (tf_dir / "model.safetensors.index.json").is_file() and mf_path.is_file()):
                continue
            try:
                mf = json.loads(mf_path.read_text(encoding="utf-8"))
                raw_shapes = mf.get(shape_key) or mf.get("ffn_shapes") or mf.get("shapes") or []
                shapes = tuple(int(s) for s in raw_shapes)
                if not shapes:
                    continue
                headroom = float(mf.get("ffn_headroom", 1.0))
                ane_fmt = str(mf.get("format", "cached_mlmodelc"))
                source = f"cached:{ane_sub}/{mlc_name}"
                return (mlc_path, tf_dir, key_prefix, proj_names, shapes, headroom, ane_fmt, source)
            except Exception:
                continue
    return None


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    if denom <= 1e-12:
        return 1.0 if float(np.max(np.abs(af - bf))) < 1e-6 else 0.0
    return float(np.dot(af, bf) / denom)


def benchmark_het_llm_prefill(
    models_root: Path | None = None,
    seq_len: int = 2048,
    *,
    warmup_iters: int = 2,
    bench_iters: int = 6,
    use_bf16_gpu: bool = True,
    ane_ratio: float | None = None,
) -> LLMPrefillBenchmarkResult:
    """Benchmark GPU-only vs heterogeneous GPU+ANE SwiGLU prefill (`[1, L, C]`) and verify numerical accuracy.

    Reuses an existing cached `.mlmodelc` FFN layer + matching weights under `models_root` when present;
    otherwise compiles a temporary 2x2048 (`c_in=2048, c_hid=4096`) SwiGLU layer in `/tmp` and cleans up
    all temporary artifacts before returning.
    """
    from mlx_het_turbo.optimizations.qwen21_ane_ffn import prefer_mil_for_host

    chip = detect_chip_profile()
    tmp_dir: Path | None = None
    block: HetLLMPrefillBlock | None = None

    try:
        cached = _try_find_cached_ffn(models_root)
        if cached is not None:
            mlc_path, tf_dir, key_prefix, proj_names, shapes, headroom, ane_fmt, source = cached
            mlp = _load_q8_layer_to_mlp(
                tf_dir, key_prefix, proj_names, dtype=mx.bfloat16 if use_bf16_gpu else mx.float16
            )
            block = HetLLMPrefillBlock.from_mlmodelc(
                mlp=mlp,
                mlc_path=mlc_path,
                ane_shapes=shapes,
                output_scale=headroom,
                use_bf16_gpu=use_bf16_gpu,
                ane_ratio=ane_ratio,
            )
        else:
            tmp_dir = Path(tempfile.mkdtemp(prefix="mlx_het_llm_prefill_"))
            c_in, c_hid = 2048, 4096
            mx.random.seed(7)
            mlp = SwiGLUMLP(c_in=c_in, c_hid=c_hid, bias=False)
            scale = 1.0 / math.sqrt(c_in)
            mlp.gate_proj.weight = (mx.random.normal((c_hid, c_in)) * scale).astype(mx.bfloat16)
            mlp.up_proj.weight = (mx.random.normal((c_hid, c_in)) * scale).astype(mx.bfloat16)
            mlp.down_proj.weight = (mx.random.normal((c_in, c_hid)) * (1.0 / math.sqrt(c_hid))).astype(mx.bfloat16)
            mx.eval(mlp.parameters())

            # Pick compact enumerated shapes covering both seq_len and common long-context splits
            base_shapes = sorted({s for s in (512, 768, 1024, 1536) if s < seq_len} or {max(256, seq_len // 2)})
            mlc_path = tmp_dir / "swiglu_2x2048.mlmodelc"
            block, ane_fmt = HetLLMPrefillBlock.from_mlp(
                mlp=mlp,
                mlc_path=mlc_path,
                shapes=tuple(base_shapes),
                n_chunks=2,
                headroom=1.0,
                prefer_mil=prefer_mil_for_host(),
                use_bf16_gpu=use_bf16_gpu,
                ane_ratio=ane_ratio,
            )
            source = "compiled:synthetic_2x2048_swiglu"

        assert block is not None
        x = (mx.random.normal((1, seq_len, block.c_in), key=mx.random.key(42)) * 0.25).astype(mx.bfloat16)
        mx.eval(x)

        # Warmup both paths
        for _ in range(max(1, warmup_iters)):
            y_g = block.forward_gpu_only(x)
            mx.eval(y_g)
            y_h = block(x)
            mx.eval(y_h)

        # Numerical equivalence verification
        y_ref = block.forward_gpu_only(x)
        mx.eval(y_ref)
        y_het = block(x)
        mx.eval(y_het)

        dispatch = dict(block.last_dispatch)
        s_gpu = int(dispatch.get("s_gpu", seq_len))
        s_ane = int(dispatch.get("s_ane", 0))
        ane_chunks = tuple(int(c) for c in dispatch.get("ane_chunks", ()))
        dual_used = bool(dispatch.get("dual_stream", False))

        ref_np = np.array(y_ref.astype(mx.float32))
        het_np = np.array(y_het.astype(mx.float32))
        diff = np.abs(ref_np - het_np)
        max_diff = float(np.max(diff))
        mean_diff = float(np.mean(diff))
        cos_full = _cosine_similarity(ref_np, het_np)
        if s_ane > 0:
            cos_ane = _cosine_similarity(ref_np[:, s_gpu:, :], het_np[:, s_gpu:, :])
        else:
            cos_ane = cos_full
        # INT8-quantized ANE SwiGLU vs BF16 GPU consistently achieves cosine > 0.995
        equiv = cos_ane >= 0.99 and np.isfinite(max_diff)

        del y_ref, y_het

        # Benchmark GPU-only TTFT block latency
        gpu_dts: list[float] = []
        for _ in range(max(1, bench_iters)):
            t0 = time.perf_counter()
            yg = block.forward_gpu_only(x)
            mx.eval(yg)
            gpu_dts.append(time.perf_counter() - t0)

        # Benchmark heterogeneous GPU+ANE TTFT block latency
        het_dts: list[float] = []
        for _ in range(max(1, bench_iters)):
            t0 = time.perf_counter()
            yh = block(x)
            mx.eval(yh)
            het_dts.append(time.perf_counter() - t0)

        gpu_s = float(np.median(gpu_dts))
        het_s = float(np.median(het_dts))
        flops = 6.0 * float(seq_len) * float(block.c_in) * float(block.c_hid)

        return LLMPrefillBenchmarkResult(
            chip_label=chip.label,
            source=source,
            ane_format=ane_fmt,
            seq_len=seq_len,
            c_in=block.c_in,
            c_hid=block.c_hid,
            s_gpu=s_gpu,
            s_ane=s_ane,
            ane_chunks=ane_chunks,
            ane_ratio=round(block.ane_ratio, 3),
            dual_stream=dual_used,
            gpu_only_ms=round(gpu_s * 1e3, 2),
            het_gpu_ane_ms=round(het_s * 1e3, 2),
            speedup=round(gpu_s / het_s, 3) if het_s > 0 else 1.0,
            gpu_tflops=round(flops / (gpu_s * 1e12), 2) if gpu_s > 0 else 0.0,
            het_tflops=round(flops / (het_s * 1e12), 2) if het_s > 0 else 0.0,
            max_abs_diff=round(max_diff, 6),
            mean_abs_diff=round(mean_diff, 6),
            cosine_similarity=round(cos_full, 6),
            ane_slice_cosine_similarity=round(cos_ane, 6),
            numerically_equivalent=equiv,
        )
    finally:
        if block is not None:
            block.close()
        if tmp_dir is not None:
            shutil.rmtree(tmp_dir, ignore_errors=True)
        mx.clear_cache()


__all__ = [
    "HetLLMPrefillBlock",
    "LLMPrefillBenchmarkResult",
    "SwiGLUMLP",
    "benchmark_het_llm_prefill",
    "extract_swiglu_projections",
    "plan_ane_token_chunks",
]


if __name__ == "__main__":
    res = benchmark_het_llm_prefill()
    print(res.format_report())

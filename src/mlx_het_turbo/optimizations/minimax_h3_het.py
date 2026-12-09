"""Zero-Swap Heterogeneous Metal GPU + ANE Engine for MiniMax-H3 Audio-Video (`minimax_h3_het.py`).

Built on `mlx_het_turbo.core.video_het`, delivering self-contained Apple Silicon **joint Video + 32 kHz Stereo
Audio** generation with zero external GPU server and zero swap (`vm_stat` swapouts = 0):
  1. **Zero-Swap 50-Layer NVMe `FlashQwen3VL32BEncoder` (`~1.5 GB` peak, `0.00 GB` residual)**:
     Streams `qwen3vl_32b_minimax_h3_int8_convrot.safetensors` directly from NVMe (`F_NOCACHE`), applying
     exact ConvRot inverse Hadamard rotation on Metal GPU, extracting unnormalized layer-50 hidden states
     (no chat template, matching ComfyUI `MiniMaxQwen3VL`).
  2. **ConvRot INT8 + 4-Step PDD Turbo LoRA Merger & 50-Layer Ring-Pooled ANE Shards**:
     De-rotates `minimax_h3_fl2va_pruned_int8_convrot.safetensors` (`hidden=5376, ffn=14336, 56 heads x 96d`),
     compiles static `2048`-tile SwiGLU FFN (`headroom=16.0`) and optional QKV shards, and runs with
     `VideoHetBlockPool(win=3)` on 36 GB M3 Max (`2.22x` FFN, `+0.10 ms` ring overhead) or `win=2` + NVMe
     GPU shard streaming on 16 GB M4 (`4.04x` FFN, `0` Swap).
  3. **Exact Joint Audio-Video Packed-Token DiT + 4-Step PDD Head Bank**:
     Matches ComfyUI `MiniMaxH3Model` (`[text | audio | video]`, 3D split-half RoPE `rot_dim=96`,
     `adaln_t_table` curve interpolation, dual flow shift `shift_v=12.0` / `shift_a=3.0`, `_pdd_head`).
  4. **Native MLX `MiniMaxH3VideoVAEDecoder` (ViT3D 24ch -> RGB) + `MiniMaxH3AudioVAEDecoder` (BigVGAN 32 kHz)
     + `ffmpeg` Synchronized Audio-Video MP4 Muxer**.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict, dataclass
import gc
import hashlib
import json
import math
from pathlib import Path
import random
import re
import shutil
import subprocess
import time
import wave
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mlx_het_turbo.core.video_het import (
    MINIMAX_H3_SPEC,
    ChannelShardedVideoFFN,
    HeadShardedVideoQKV,
    NVMeShardWindowReader,
    SparseAttnMode,
    VideoHetBlockPool,
    VideoHetPolicy,
    compile_video_ffn_shard_mlc,
    compile_video_qkv_shard_mlc,
    convrot_derotate_weight,
    fast_video_linear,
    load_video_ane_manifest,
    select_video_het_policy,
    video_sdpa,
    write_video_ane_manifest,
)

MINIMAX_H3_ANE_CACHE_SUBDIR = "MiniMax-H3-ane-int8"
FRAME_PER_TOKEN = (1, 4, 4, 4, 4)
FRAME_RESCALE = 5.0 / 3.0
SIGMA_SHIFT_VIDEO = 12.0
SIGMA_SHIFT_AUDIO = 3.0

H3_VIDEO_LATENTS_MEAN = np.array(
    [
        0.858090341091156, -0.9606591463088989, 1.0661640167236328, -0.5090325474739075,
        -0.2727581858634949, -1.3675414323806763, -0.2553254961967468, -0.26907554268836975,
        -0.5376840829849243, -0.0464097298681736, 0.6657370328903198, 0.19690127670764923,
        -0.5460608005523682, -0.4035342037677765, -0.23683024942874908, 0.25928452610969543,
        -0.30133944749832153, 0.211341992020607, -1.1206848621368408, 0.3581933379173279,
        -0.04225143790245056, 0.2604829967021942, 0.22864092886447906, 0.7056031823158264,
    ],
    dtype=np.float32,
)
H3_VIDEO_LATENTS_STD = np.array(
    [
        1.2223774194717407, 1.2767263650894165, 1.68317747116088865, 1.7549455165863037,
        1.5636216402053833, 2.194143533706665, 0.96531379222869875, 1.05698859691619875,
        0.841948926448822, 0.7729952931404114, 1.8955937623977661, 0.946841835975647,
        0.7996809482574463, 0.44988900423049925, 0.7197399735450745, 0.69362932443618775,
        2.961095094680786, 2.7694199085235595, 3.0496184825897215, 2.1088054180145265,
        3.276226282119751, 3.1627357006073, 2.28168129920959475, 2.6127843856811525,
    ],
    dtype=np.float32,
)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _vm_swapouts() -> int:
    try:
        out = subprocess.check_output(["vm_stat"], text=True)
        for pat in (r"Swapouts:\s+(\d+)", r"Pageouts:\s+(\d+)"):
            m = re.search(pat, out)
            if m:
                return int(m.group(1))
    except Exception:
        pass
    return 0


def time_shift_sigma(sigma: float, from_shift: float, to_shift: float) -> float:
    base = sigma / (from_shift + sigma * (1.0 - from_shift))
    return to_shift * base / (1.0 + (to_shift - 1.0) * base)


def pdd_grid(n: int, flow_shift: float) -> list[float]:
    return [time_shift_sigma(k / n, 1.0, flow_shift) for k in range(n, -1, -1)]


# ---------------------------------------------------------------------------
# 1. ConvRot INT8 + Optional PDD 4-Step LoRA Weight Loader
# ---------------------------------------------------------------------------


def _parse_comfy_quant(reader: NVMeShardWindowReader, stem: str) -> dict[str, Any]:
    qkey = f"{stem}.comfy_quant"
    if not reader.has(qkey):
        return {}
    raw = reader.get(qkey, cache=False)
    mx.eval(raw)
    data = bytes(np.array(raw, dtype=np.uint8).tolist())
    try:
        return json.loads(data.decode("utf-8"))
    except Exception:
        return {}


def read_convrot_linear_f32(reader: NVMeShardWindowReader, stem: str) -> tuple[mx.array, mx.array | None]:
    """Read a dense or ConvRot INT8 linear layer from safetensors and derotate to exact FP32 `(W, b)`."""
    w_key = f"{stem}.weight"
    meta = reader.tensor_meta(w_key)
    w = reader.get(w_key, cache=False).astype(mx.float32)

    scale_key = f"{stem}.weight_scale"
    if reader.has(scale_key):
        s = reader.get(scale_key, cache=False).astype(mx.float32)
        if s.ndim == 1 and w.ndim == 2:
            s = s[:, None]
        w = w * s
    elif meta["dtype"] == "F8_E4M3" and reader.has(f"{stem}.scale_weight"):
        w = w * reader.get(f"{stem}.scale_weight", cache=False).astype(mx.float32)

    qmeta = _parse_comfy_quant(reader, stem)
    # Apply inverse ConvRot Hadamard transform when flagged in comfy_quant
    if qmeta.get("convrot") or qmeta.get("convrot_groupsize") or "convrot" in str(qmeta.get("format", "")).lower():
        gs = int(qmeta.get("convrot_groupsize", qmeta.get("group_size", 64)))
        if w.ndim == 2 and int(w.shape[1]) % gs == 0:
            w = convrot_derotate_weight(w, group_size=gs)

    b = reader.get(f"{stem}.bias", cache=False).astype(mx.float32) if reader.has(f"{stem}.bias") else None
    return w, b


class MiniMaxH3WeightLoader:
    """Layer-by-layer ConvRot INT8 dequantizer + optional 4-step PDD Turbo LoRA online merger."""

    def __init__(
        self,
        dit_path: Path,
        lora_path: Path | None = None,
        *,
        lora_strength: float = 1.0,
        nocache: bool = True,
    ) -> None:
        self.dit_path = Path(dit_path)
        self.lora_path = Path(lora_path) if lora_path is not None else None
        self.lora_strength = float(lora_strength)
        self.nocache = bool(nocache)
        self._base: NVMeShardWindowReader | None = None
        self._lora: NVMeShardWindowReader | None = None
        self._lora_prefix: str = "diffusion_model."

    def open(self) -> "MiniMaxH3WeightLoader":
        self._base = NVMeShardWindowReader(self.dit_path, nocache=self.nocache)
        if self.lora_path is not None and self.lora_path.is_file() and self.lora_strength != 0.0:
            self._lora = NVMeShardWindowReader(self.lora_path, nocache=self.nocache)
            lkeys = self._lora.keys()
            if any(k.startswith("diffusion_model.") for k in lkeys):
                self._lora_prefix = "diffusion_model."
            else:
                self._lora_prefix = ""
        return self

    def close(self) -> None:
        if self._base is not None:
            self._base.close()
            self._base = None
        if self._lora is not None:
            self._lora.close()
            self._lora = None

    def __enter__(self) -> "MiniMaxH3WeightLoader":
        return self.open()

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def lora_signature(self) -> str:
        if self.lora_path is None or not self.lora_path.is_file() or self.lora_strength == 0.0:
            return "base"
        h = hashlib.sha256(f"{self.lora_path.name}:{self.lora_path.stat().st_size}:{self.lora_strength:.4f}".encode()).hexdigest()[:12]
        return f"pdd_{h}"

    def has_base(self, key: str) -> bool:
        assert self._base is not None
        return self._base.has(key)

    def get_base_tensor(self, key: str, dtype: mx.Dtype = mx.float32) -> mx.array:
        assert self._base is not None
        return self._base.get(key, cache=False).astype(dtype)

    def _find_lora_stem(self, base_stem: str) -> str | None:
        if self._lora is None:
            return None
        for cand in (f"{self._lora_prefix}{base_stem}", base_stem):
            for suf in (".lora_up.weight", ".lora_B.weight", ".diff", ".diff_b", ".set_weight"):
                if self._lora.has(f"{cand}{suf}"):
                    return cand
        return None

    def get_merged_weight_and_bias(
        self,
        base_stem: str,
        *,
        dtype: mx.Dtype = mx.bfloat16,
    ) -> tuple[mx.array, mx.array | None]:
        """Dequantize/derotate `base_stem` and apply optional LoRA delta (including PDD multi-head growth!)."""
        assert self._base is not None
        w, b = read_convrot_linear_f32(self._base, base_stem)

        lstem = self._find_lora_stem(base_stem)
        if self._lora is not None and lstem is not None and self.lora_strength != 0.0:
            up_k = f"{lstem}.lora_up.weight" if self._lora.has(f"{lstem}.lora_up.weight") else f"{lstem}.lora_B.weight"
            dn_k = f"{lstem}.lora_down.weight" if self._lora.has(f"{lstem}.lora_down.weight") else f"{lstem}.lora_A.weight"
            if self._lora.has(up_k) and self._lora.has(dn_k):
                up = self._lora.get(up_k, cache=False).astype(mx.float32)
                dn = self._lora.get(dn_k, cache=False).astype(mx.float32)
                # Pruned curve-form checkpoints compress adaln_proj in_dim 2688 -> 8; skip mismatched in_dim cleanly (ComfyUI behavior)
                if int(dn.shape[1]) == int(w.shape[1]):
                    rank = int(dn.shape[0])
                    alpha_k = f"{lstem}.alpha"
                    if self._lora.has(alpha_k):
                        alpha = float(np.array(self._lora.get(alpha_k, cache=False).astype(mx.float32)).item())
                        scale = (alpha / rank) * self.lora_strength
                    else:
                        scale = self.lora_strength
                    dw = mx.array(scale, dtype=mx.float32) * (up @ dn)
                    # Handle PDD multi-head expansion (e.g. final_layer.video_out growing 96 -> 384 rows!)
                    if int(dw.shape[0]) > int(w.shape[0]) and int(dw.shape[0]) % int(w.shape[0]) == 0:
                        mult = int(dw.shape[0]) // int(w.shape[0])
                        w_exp = mx.concatenate([w] + [mx.zeros_like(w) for _ in range(mult - 1)], axis=0)
                        w = w_exp + dw
                    elif int(dw.shape[0]) == int(w.shape[0]):
                        w = w + dw
            diff_k = f"{lstem}.diff"
            if self._lora.has(diff_k):
                diff = self._lora.get(diff_k, cache=False).astype(mx.float32)
                if int(diff.shape[0]) > int(w.shape[0]) and int(diff.shape[0]) % int(w.shape[0]) == 0:
                    mult = int(diff.shape[0]) // int(w.shape[0])
                    w = mx.concatenate([w] + [mx.zeros_like(w) for _ in range(mult - 1)], axis=0) + mx.array(self.lora_strength, dtype=mx.float32) * diff
                else:
                    w = w + mx.array(self.lora_strength, dtype=mx.float32) * diff
            diff_b_k = f"{lstem}.diff_b"
            if self._lora.has(diff_b_k):
                db = self._lora.get(diff_b_k, cache=False).astype(mx.float32)
                if b is None:
                    b = mx.array(self.lora_strength, dtype=mx.float32) * db
                elif int(db.shape[0]) > int(b.shape[0]) and int(db.shape[0]) % int(b.shape[0]) == 0:
                    mult = int(db.shape[0]) // int(b.shape[0])
                    b = mx.concatenate([b] + [mx.zeros_like(b) for _ in range(mult - 1)], axis=0) + mx.array(self.lora_strength, dtype=mx.float32) * db
                else:
                    b = b + mx.array(self.lora_strength, dtype=mx.float32) * db

        return w.astype(dtype), (b.astype(dtype) if b is not None else None)

    def make_linear(
        self,
        base_stem: str,
        *,
        dtype: mx.Dtype = mx.bfloat16,
        quant_bits: int | None = None,
        row_slice: tuple[int, int] | None = None,
        col_slice: tuple[int, int] | None = None,
        keep_bias: bool = True,
    ) -> nn.Module:
        w, b = self.get_merged_weight_and_bias(base_stem, dtype=dtype)
        if row_slice is not None:
            w = mx.contiguous(w[row_slice[0] : row_slice[1], :])
            if b is not None:
                b = mx.contiguous(b[row_slice[0] : row_slice[1]])
        if col_slice is not None:
            w = mx.contiguous(w[:, col_slice[0] : col_slice[1]])
        if not keep_bias:
            b = None
        out_dim, in_dim = int(w.shape[0]), int(w.shape[1])
        lin = nn.Linear(in_dim, out_dim, bias=(b is not None))
        lin.weight = w
        if b is not None:
            lin.bias = b
        if quant_bits is not None and in_dim >= 64 and (in_dim % 64 == 0):
            return nn.QuantizedLinear.from_linear(lin, group_size=64, bits=int(quant_bits))
        return lin


# ---------------------------------------------------------------------------
# 2. Zero-Swap 50-Layer NVMe FlashQwen3VL32BEncoder (No External GPU Needed!)
# ---------------------------------------------------------------------------


def _apply_qwen3_rope(x: mx.array, cos_f: mx.array, sin_f: mx.array) -> mx.array:
    d2 = int(x.shape[-1]) // 2
    x1, x2 = x[..., :d2], x[..., d2:]
    c = cos_f[None, None, :, :].astype(x.dtype)
    s = sin_f[None, None, :, :].astype(x.dtype)
    return mx.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], axis=-1)


class FlashQwen3VL32BEncoder:
    """Zero-swap 2-layer NVMe streaming Qwen3-VL-32B ConvRot INT8 encoder (`~1.5 GB` peak, `0.00 GB` residual).

    Matches ComfyUI `MiniMaxQwen3VL` (`comfy/text_encoders/minimax.py`):
      - Raw prompt tokens (NO chat template for T2VA!).
      - Runs all 50 truncated LM layers with per-head Q/K RMSNorm (`q_norm`, `k_norm`) and ConvRot INT8.
      - Returns unnormalized hidden states after layer 50 (`[1, L, 5120]`).
    """

    def __init__(
        self,
        weights_path: Path,
        tokenizer: Any,
        *,
        window_layers: int = 2,
        rope_theta: float = 5_000_000.0,
        nocache: bool = True,
        max_cache: int = 16,
    ) -> None:
        self.weights_path = Path(weights_path)
        self.tokenizer = tokenizer
        self.window_layers = max(1, int(window_layers))
        self.rope_theta = float(rope_theta)
        self.nocache = bool(nocache)
        self.max_cache = int(max_cache)
        self._cache: OrderedDict[str, mx.array] = OrderedDict()

    @staticmethod
    def _detect_layout(reader: NVMeShardWindowReader) -> tuple[str, str, int]:
        ks = reader.keys()
        for pref in ("model.language_model.layers.", "language_model.model.layers.", "model.layers.", "layers."):
            idxs = sorted({int(k[len(pref):].split(".", 1)[0]) for k in ks if k.startswith(pref)})
            if idxs:
                emb = pref.replace("layers.", "embed_tokens.weight")
                if not reader.has(emb):
                    for cand in ("model.language_model.embed_tokens.weight", "model.embed_tokens.weight", "embed_tokens.weight"):
                        if reader.has(cand):
                            emb = cand
                            break
                return pref, emb, max(idxs) + 1
        raise RuntimeError(f"Could not detect Qwen3-VL-32B layer prefix in {ks[:10]}")

    def encode_ids(self, token_ids: list[int]) -> mx.array:
        if not token_ids:
            token_ids = [151643]
        seq_len = len(token_ids)

        with NVMeShardWindowReader(self.weights_path, nocache=self.nocache) as reader:
            layer_pref, emb_key, num_layers = self._detect_layout(reader)
            q_shape = reader.tensor_meta(f"{layer_pref}0.self_attn.q_proj.weight")["shape"]
            k_shape = reader.tensor_meta(f"{layer_pref}0.self_attn.k_proj.weight")["shape"]
            hidden = int(q_shape[1])
            head_dim = int(reader.tensor_meta(f"{layer_pref}0.self_attn.q_norm.weight")["shape"][0]) if reader.has(f"{layer_pref}0.self_attn.q_norm.weight") else 128
            n_heads = int(q_shape[0]) // head_dim
            n_kv_heads = int(k_shape[0]) // head_dim
            scale = head_dim ** -0.5

            pos = np.arange(seq_len, dtype=np.float64)[:, None]
            inv_freq = 1.0 / (self.rope_theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim))
            angles = pos * inv_freq[None, :]
            cos_f = mx.array(np.cos(angles).astype(np.float32))
            sin_f = mx.array(np.sin(angles).astype(np.float32))
            causal_mask = nn.MultiHeadAttention.create_additive_causal_mask(seq_len).astype(mx.bfloat16)

            def _lin(inp: mx.array, stem: str) -> mx.array:
                w, b = read_convrot_linear_f32(reader, stem)
                y = inp @ w.astype(inp.dtype).T
                return y + b.astype(inp.dtype) if b is not None else y

            emb_stem = emb_key[:-len(".weight")] if emb_key.endswith(".weight") else emb_key
            emb_rows = reader.get_rows(emb_key, token_ids).astype(mx.float32)
            emb_scale_k = f"{emb_stem}.weight_scale"
            if reader.has(emb_scale_k):
                s_meta = reader.tensor_meta(emb_scale_k)
                if len(s_meta["shape"]) >= 1 and int(s_meta["shape"][0]) == int(reader.tensor_meta(emb_key)["shape"][0]):
                    s_rows = reader.get_rows(emb_scale_k, token_ids).astype(mx.float32)
                    if s_rows.ndim == 1:
                        s_rows = s_rows[:, None]
                    emb_rows = emb_rows * s_rows
                else:
                    emb_rows = emb_rows * reader.get(emb_scale_k, cache=False).astype(mx.float32)
            emb_qmeta = _parse_comfy_quant(reader, emb_stem)
            if emb_qmeta.get("convrot") or emb_qmeta.get("convrot_groupsize") or "convrot" in str(emb_qmeta.get("format", "")).lower():
                gs = int(emb_qmeta.get("convrot_groupsize", emb_qmeta.get("group_size", 256)))
                if int(emb_rows.shape[-1]) % gs == 0:
                    emb_rows = convrot_derotate_weight(emb_rows, group_size=gs)
            x = emb_rows.astype(mx.bfloat16)[None, :, :]
            mx.eval(x)

            for i in range(num_layers):
                p = f"{layer_pref}{i}"
                xn = mx.fast.rms_norm(x, reader.get(f"{p}.input_layernorm.weight", cache=False).astype(x.dtype), 1e-6)
                q = _lin(xn, f"{p}.self_attn.q_proj").reshape(1, seq_len, n_heads, head_dim)
                k = _lin(xn, f"{p}.self_attn.k_proj").reshape(1, seq_len, n_kv_heads, head_dim)
                v = _lin(xn, f"{p}.self_attn.v_proj").reshape(1, seq_len, n_kv_heads, head_dim).transpose(0, 2, 1, 3)

                if reader.has(f"{p}.self_attn.q_norm.weight"):
                    q = mx.fast.rms_norm(q, reader.get(f"{p}.self_attn.q_norm.weight", cache=False).astype(q.dtype), 1e-6)
                    k = mx.fast.rms_norm(k, reader.get(f"{p}.self_attn.k_norm.weight", cache=False).astype(k.dtype), 1e-6)
                q = _apply_qwen3_rope(q.transpose(0, 2, 1, 3), cos_f, sin_f)
                k = _apply_qwen3_rope(k.transpose(0, 2, 1, 3), cos_f, sin_f)

                attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=causal_mask)
                ao = attn.transpose(0, 2, 1, 3).reshape(1, seq_len, n_heads * head_dim)
                x = x + _lin(ao, f"{p}.self_attn.o_proj")

                xn2 = mx.fast.rms_norm(x, reader.get(f"{p}.post_attention_layernorm.weight", cache=False).astype(x.dtype), 1e-6)
                gate = nn.silu(_lin(xn2, f"{p}.mlp.gate_proj"))
                up = _lin(xn2, f"{p}.mlp.up_proj")
                x = x + _lin(gate * up, f"{p}.mlp.down_proj")

                if (i + 1) % self.window_layers == 0 or i == num_layers - 1:
                    mx.eval(x)
                    mx.clear_cache()

            mx.eval(x)
        gc.collect()
        mx.clear_cache()
        return x

    def __call__(self, prompt: str, *, use_cache: bool = True) -> mx.array:
        if use_cache and prompt in self._cache:
            self._cache.move_to_end(prompt)
            return self._cache[prompt]
        ids = list(self.tokenizer.encode(prompt, add_special_tokens=False)) if prompt else [151643]
        emb = self.encode_ids(ids)
        if use_cache:
            self._cache[prompt] = emb
            while len(self._cache) > self.max_cache:
                self._cache.popitem(last=False)
        return emb


# ---------------------------------------------------------------------------
# 3. 50-Layer Static `2048`-Tile ANE Cache Exporter (headroom=16.0)
# ---------------------------------------------------------------------------


def _h3_layer_ffn_headroom(layer_idx: int) -> float:
    """Exact power-of-two FP16 headroom bracket for MiniMax-H3 FFN ANE shards.

    Layers 0..29 stay well below 200k (`headroom=16.0`); layers 30..49 exhibit 1M–3M outlier spikes
    in SwiGLU `fc2` and use split `256.0` (`16x` on `w_up` × `16x` on `w_down` -> safe to `16.7M`).
    """
    return 256.0 if int(layer_idx) >= 30 else MINIMAX_H3_SPEC.ffn_headroom


def _export_h3_layer_worker(args: tuple[Any, ...]) -> tuple[int, str]:
    """Top-level spawn worker to compile one MiniMax-H3 block's FFN+QKV ANE shards."""
    (
        i,
        dit_path_str,
        lora_path_str,
        lora_strength,
        cache_dir_str,
        c_in,
        c_ffn,
        c_gpu_ffn,
        c_ane_ffn,
        c_gpu_qkv,
        c_ane_qkv,
        tile_size,
        ffn_sram_chunks,
        headroom,
        prefer_mil,
        force,
    ) = args
    cache_dir = Path(cache_dir_str)
    ffn_mlc = cache_dir / f"ffn_{i:02d}.mlmodelc"
    qkv_mlc = cache_dir / f"qkv_{i:02d}.mlmodelc"
    need_ffn = (c_ane_ffn > 0) and (force or not ffn_mlc.is_dir())
    need_qkv = (c_ane_qkv > 0) and (force or not qkv_mlc.is_dir())
    if not need_ffn and not need_qkv:
        return (i, "cached")

    lora_p = Path(lora_path_str) if lora_path_str else None
    with MiniMaxH3WeightLoader(Path(dit_path_str), lora_p, lora_strength=lora_strength, nocache=True) as loader:
        if need_ffn:
            w_fc1, _ = loader.get_merged_weight_and_bias(f"blocks.{i}.mlp.fc1", dtype=mx.float16)
            w_fc2, _ = loader.get_merged_weight_and_bias(f"blocks.{i}.mlp.fc2", dtype=mx.float16)
            mx.eval(w_fc1, w_fc2)
            w_gate = np.ascontiguousarray(np.array(w_fc1[c_gpu_ffn:c_ffn, :], dtype=np.float16)[:, :, None, None])
            w_up = np.ascontiguousarray(np.array(w_fc1[c_ffn + c_gpu_ffn :, :], dtype=np.float16)[:, :, None, None])
            w_dn = np.ascontiguousarray(np.array(w_fc2[:, c_gpu_ffn:], dtype=np.float16)[:, :, None, None])
            del w_fc1, w_fc2
            compile_video_ffn_shard_mlc(
                ffn_type="swiglu",
                w_gate_oihw=w_gate,
                w_up_oihw=w_up,
                w_down_oihw=w_dn,
                c_in=c_in,
                c_ane_hid=c_ane_ffn,
                mlc_path=ffn_mlc,
                tmp_stem=cache_dir / f"_tmp_ffn_{i:02d}",
                tile_size=tile_size,
                n_chunks=ffn_sram_chunks,
                headroom=headroom,
                prefer_mil=prefer_mil,
            )
            del w_gate, w_up, w_dn

        if need_qkv:
            wqkv, _ = loader.get_merged_weight_and_bias(f"blocks.{i}.attn.qkv_proj", dtype=mx.float16)
            mx.eval(wqkv)
            w_np = np.ascontiguousarray(np.array(wqkv[c_gpu_qkv:, :], dtype=np.float16)[:, :, None, None])
            del wqkv
            compile_video_qkv_shard_mlc(
                w_qkv_oihw=w_np,
                c_in=c_in,
                c_ane_out=c_ane_qkv,
                mlc_path=qkv_mlc,
                tmp_stem=cache_dir / f"_tmp_qkv_{i:02d}",
                tile_size=tile_size,
                prefer_mil=prefer_mil,
            )
            del w_np

    gc.collect()
    mx.clear_cache()
    return (i, "compiled")


def resolve_minimax_h3_ane_cache_dir(
    dit_path: Path,
    *,
    lora_path: Path | None = None,
    lora_strength: float = 1.0,
) -> Path:
    """Resolve the deterministic LoRA-keyed ANE cache directory for `dit_path`."""
    dit_path = Path(dit_path)
    with MiniMaxH3WeightLoader(dit_path, lora_path, lora_strength=lora_strength, nocache=True) as loader:
        sig = loader.lora_signature()
    return dit_path.parents[1] / f"{MINIMAX_H3_ANE_CACHE_SUBDIR}-{sig}"


def is_minimax_h3_ane_cache_ready(
    dit_path: Path,
    cache_dir: Path | None = None,
    *,
    lora_path: Path | None = None,
    lora_strength: float = 1.0,
) -> bool:
    """Return True when a complete 50-layer MiniMax-H3 ANE cache manifest and shards exist."""
    cdir = Path(cache_dir) if cache_dir is not None else resolve_minimax_h3_ane_cache_dir(
        dit_path, lora_path=lora_path, lora_strength=lora_strength
    )
    if not (cdir / "manifest.json").is_file():
        return False
    return (cdir / "ffn_00.mlmodelc").is_dir() and (cdir / "ffn_49.mlmodelc").is_dir()


def export_minimax_h3_ane_cache(
    dit_path: Path,
    cache_dir: Path | None = None,
    *,
    lora_path: Path | None = None,
    lora_strength: float = 1.0,
    policy: VideoHetPolicy | None = None,
    workers: int = 1,
    force: bool = False,
    progress_cb: Any | None = None,
) -> tuple[Path, VideoHetPolicy]:
    """Compile all 50 MiniMax-H3 blocks into zero-duplicate static `2048`-tile INT8 `.mlmodelc` shards."""
    from concurrent.futures import ProcessPoolExecutor, as_completed
    import multiprocessing as mp

    dit_path = Path(dit_path)
    if policy is None:
        policy = select_video_het_policy(MINIMAX_H3_SPEC)

    with MiniMaxH3WeightLoader(dit_path, lora_path, lora_strength=lora_strength, nocache=True) as loader:
        sig = loader.lora_signature()
    if cache_dir is None:
        cache_dir = dit_path.parents[1] / f"{MINIMAX_H3_ANE_CACHE_SUBDIR}-{sig}"
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    c_in = MINIMAX_H3_SPEC.hidden_size
    c_ffn = MINIMAX_H3_SPEC.ffn_dim
    c_gpu_ffn = policy.c_gpu_ffn
    c_ane_ffn = policy.c_ane_ffn
    c_gpu_qkv = policy.c_gpu_qkv
    c_ane_qkv = policy.c_ane_qkv
    assert c_gpu_ffn + c_ane_ffn == c_ffn, f"FFN shard mismatch: {c_gpu_ffn}+{c_ane_ffn} != {c_ffn}"
    assert c_gpu_qkv + c_ane_qkv == MINIMAX_H3_SPEC.qkv_dim, f"QKV shard mismatch: {c_gpu_qkv}+{c_ane_qkv} != {MINIMAX_H3_SPEC.qkv_dim}"
    prefer_mil = policy.ane_format == "mlprogram_sram_chunked"
    lora_str = str(lora_path) if lora_path is not None else ""

    tasks = [
        (
            i, str(dit_path), lora_str, float(lora_strength), str(cache_dir),
            c_in, c_ffn, c_gpu_ffn, c_ane_ffn, c_gpu_qkv, c_ane_qkv,
            policy.tile_size, policy.ffn_sram_chunks, _h3_layer_ffn_headroom(i),
            prefer_mil, bool(force),
        )
        for i in range(MINIMAX_H3_SPEC.num_layers)
    ]

    eff_workers = max(1, int(workers))
    if eff_workers == 1:
        for task in tasks:
            i, status = _export_h3_layer_worker(task)
            if progress_cb:
                progress_cb(i + 1, MINIMAX_H3_SPEC.num_layers, status)
    else:
        done = 0
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=eff_workers, mp_context=ctx) as ex:
            futs = [ex.submit(_export_h3_layer_worker, t) for t in tasks]
            for fut in as_completed(futs):
                i, status = fut.result()
                done += 1
                if progress_cb:
                    progress_cb(done, MINIMAX_H3_SPEC.num_layers, f"L{i:02d}:{status}")

    mf_path = write_video_ane_manifest(cache_dir, MINIMAX_H3_SPEC, policy)
    mf = json.loads(mf_path.read_text(encoding="utf-8"))
    mf["lora_signature"] = sig
    mf_path.write_text(json.dumps(mf, indent=2), encoding="utf-8")
    return cache_dir, policy


# ---------------------------------------------------------------------------
# 4. Exact MiniMax-H3 Packed-Token Audio-Video DiT (Ring-Pooled GPU + ANE)
# ---------------------------------------------------------------------------


def _h3_patchify_video(latent_bcthw: mx.array) -> mx.array:
    """`[1, 24, T, H, W]` -> `[T*(H/2)*(W/2), 96]` matching ComfyUI `patchify_video`."""
    b, c, t, h, w = latent_bcthw.shape
    x = latent_bcthw.reshape(b, c, t, 1, h // 2, 2, w // 2, 2)
    x = x.transpose(0, 2, 4, 6, 1, 3, 5, 7)
    return x.reshape(b * t * (h // 2) * (w // 2), c * 4)


def _h3_unpatchify_video(rows: mx.array, t: int, h2: int, w2: int, c: int = 24) -> mx.array:
    x = rows.reshape(1, t, h2, w2, c, 1, 2, 2)
    x = x.transpose(0, 4, 1, 5, 2, 6, 3, 7)
    return x.reshape(1, c, t, h2 * 2, w2 * 2)


def _h3_pack_audio(latent_bcst: mx.array) -> mx.array:
    """`[1, 32, 2, T_a]` -> `[2 * T_a, 32]` channel-major matching ComfyUI `pack_audio`."""
    _, c, ch, t = latent_bcst.shape
    return latent_bcst[0].transpose(1, 2, 0).reshape(ch * t, c)


def _h3_unpack_audio(rows: mx.array, ch: int = 2) -> mx.array:
    t = int(rows.shape[0]) // ch
    return rows.reshape(ch, t, int(rows.shape[-1])).transpose(2, 0, 1)[None, :, :, :]


def build_h3_t2va_layout(text_len: int, latent_t: int, latent_h: int, latent_w: int, audio_t: int) -> dict[str, Any]:
    """Build exact MiniMax-H3 packed-sequence `[text | audio | video]` 3D position table."""
    area = math.sqrt(latent_h * latent_w)
    ratio_h = latent_h / area
    ratio_w = latent_w / area
    nh, nw = latent_h // 2, latent_w // 2
    axis_h = (np.arange(nh, dtype=np.float64) * (ratio_h / nh) + (1.0 - ratio_h) / 2.0) * 32.0
    axis_w = (np.arange(nw, dtype=np.float64) * (ratio_w / nw) + (1.0 - ratio_w) / 2.0) * 32.0
    hh, ww = np.meshgrid(axis_h, axis_w, indexing="ij")
    frame_hw = np.stack([hh.ravel(), ww.ravel()], axis=-1)  # [nh*nw, 2]

    # Segment 0: text [0, text_len)
    pos_txt = np.zeros((text_len, 3), dtype=np.float64)
    pos_txt[:, 0] = np.arange(text_len, dtype=np.float64)

    cursor = float(text_len)
    # Segment 1: stereo audio [text_len, text_len + 2*audio_t)
    pos_aud = np.zeros((audio_t * 2, 3), dtype=np.float64)
    pos_aud[:, 0] = np.tile(cursor + np.arange(audio_t, dtype=np.float64), 2)
    pos_aud[:audio_t, 2] = float(axis_w[0])
    pos_aud[audio_t:, 2] = float(axis_w[-1])

    # Segment 2: video [text_len + 2*audio_t, seq_len)
    spans = np.array([FRAME_RESCALE * FRAME_PER_TOKEN[k % 5] for k in range(latent_t)], dtype=np.float64)
    t_grid = cursor + np.concatenate([[0.0], np.cumsum(spans[:-1])])
    n_frame_rows = nh * nw
    pos_vid = np.empty((latent_t, n_frame_rows, 3), dtype=np.float64)
    pos_vid[:, :, 0] = t_grid[:, None]
    pos_vid[:, :, 1:] = frame_hw[None, :, :]
    pos_vid = pos_vid.reshape(-1, 3)

    pos_all = np.concatenate([pos_txt, pos_aud, pos_vid], axis=0)
    a_start, a_end = text_len, text_len + audio_t * 2
    v_start, v_end = a_end, a_end + latent_t * n_frame_rows
    return {
        "seq_len": v_end,
        "position_ids": pos_all,
        "text_seg": (0, text_len),
        "audio_seg": (a_start, a_end),
        "video_seg": (v_start, v_end),
    }


@mx.compile
def _fused_qknorm_rope_h3(
    qkv: mx.array,
    q_norm: mx.array,
    k_norm: mx.array,
    cos_f: mx.array,
    sin_f: mx.array,
) -> tuple[mx.array, mx.array, mx.array]:
    """Compiled BF16 fused Q/K per-head RMSNorm + partial split-half RoPE (`rot_dim=96`, 2.7x faster, cos=0.99992)."""
    s = qkv.shape[0]
    d = q_norm.shape[0]
    h_cnt = qkv.shape[1] // (3 * d)
    q, k, v = mx.split(qkv, 3, axis=-1)
    q = mx.fast.rms_norm(q.reshape(s, h_cnt, d), q_norm, 1e-5).transpose(1, 0, 2)[None]
    k = mx.fast.rms_norm(k.reshape(s, h_cnt, d), k_norm, 1e-5).transpose(1, 0, 2)[None]
    v = v.reshape(s, h_cnt, d).transpose(1, 0, 2)[None]
    rot_half = cos_f.shape[-1]
    rot_dim = rot_half * 2
    q0, q1 = q[..., :rot_half], q[..., rot_half:rot_dim]
    k0, k1 = k[..., :rot_half], k[..., rot_half:rot_dim]
    qr = mx.concatenate([cos_f * q0 - sin_f * q1, sin_f * q0 + cos_f * q1, q[..., rot_dim:]], axis=-1)
    kr = mx.concatenate([cos_f * k0 - sin_f * k1, sin_f * k0 + cos_f * k1, k[..., rot_dim:]], axis=-1)
    return qr, kr, v


def _apply_h3_partial_split_half_rope(x: mx.array, cos_f: mx.array, sin_f: mx.array) -> mx.array:
    """Apply MiniMax-H3 partial split-half RoPE (`rot_dim = 2 * cos_f.shape[-1]`) to `[1, H, S, D]`."""
    rot_half = int(cos_f.shape[-1])
    rot_dim = rot_half * 2
    d = int(x.shape[-1])
    orig_dtype = x.dtype
    xf = x.astype(mx.float32)
    x_rot = xf[..., :rot_dim]
    x0, x1 = x_rot[..., :rot_half], x_rot[..., rot_half:]
    o0 = cos_f * x0 - sin_f * x1
    o1 = sin_f * x0 + cos_f * x1
    out = mx.concatenate([o0, o1], axis=-1)
    if d > rot_dim:
        out = mx.concatenate([out, xf[..., rot_dim:]], axis=-1)
    return out.astype(orig_dtype)


def _h3_apply_seg_mod(
    h: mx.array,
    shift: mx.array,
    scale: mx.array,
    text_end: int,
    aud_end: int,
    r_txt: int,
    r_aud: int,
    r_vid: int,
) -> mx.array:
    """Apply segment-wise `(1 + scale) * h + shift` for `[text | audio | video]` cleanly in MLX."""
    p_txt = h[:text_end] * (1.0 + scale[r_txt]) + shift[r_txt]
    p_aud = h[text_end:aud_end] * (1.0 + scale[r_aud]) + shift[r_aud]
    p_vid = h[aud_end:] * (1.0 + scale[r_vid]) + shift[r_vid]
    return mx.concatenate([p_txt, p_aud, p_vid], axis=0)


def _h3_apply_seg_gate(
    x: mx.array,
    other: mx.array,
    gate: mx.array,
    text_end: int,
    aud_end: int,
    r_txt: int,
    r_aud: int,
    r_vid: int,
) -> mx.array:
    p_txt = x[:text_end] + other[:text_end] * gate[r_txt]
    p_aud = x[text_end:aud_end] + other[text_end:aud_end] * gate[r_aud]
    p_vid = x[aud_end:] + other[aud_end:] * gate[r_vid]
    return mx.concatenate([p_txt, p_aud, p_vid], axis=0)


class _H3RefinerBlock(nn.Module):
    def __init__(self, loader: MiniMaxH3WeightLoader, prefix: str, heads: int, head_dim: int, dtype: mx.Dtype) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = head_dim
        self.norm1_w = loader.get_base_tensor(f"{prefix}.norm1.weight", dtype)
        self.norm2_w = loader.get_base_tensor(f"{prefix}.norm2.weight", dtype)
        self.qkv = loader.make_linear(f"{prefix}.attn.qkv_proj", dtype=dtype)
        self.q_norm = loader.get_base_tensor(f"{prefix}.attn.q_norm.weight", dtype)
        self.k_norm = loader.get_base_tensor(f"{prefix}.attn.k_norm.weight", dtype)
        self.out_proj = loader.make_linear(f"{prefix}.attn.out_proj", dtype=dtype)
        self.fc1 = loader.make_linear(f"{prefix}.mlp.fc1", dtype=dtype)
        self.fc2 = loader.make_linear(f"{prefix}.mlp.fc2", dtype=dtype)

    def __call__(self, x: mx.array) -> mx.array:
        s = int(x.shape[0])
        h, d = self.heads, self.head_dim
        xn = mx.fast.rms_norm(x, self.norm1_w, 1e-5)
        q, k, v = mx.split(self.qkv(xn), 3, axis=-1)
        q = mx.fast.rms_norm(q.reshape(s, h, d), self.q_norm, 1e-5).transpose(1, 0, 2)[None]
        k = mx.fast.rms_norm(k.reshape(s, h, d), self.k_norm, 1e-5).transpose(1, 0, 2)[None]
        v = v.reshape(s, h, d).transpose(1, 0, 2)[None]
        ao = mx.fast.scaled_dot_product_attention(q, k, v, scale=d ** -0.5)[0].transpose(1, 0, 2).reshape(s, h * d)
        x = x + self.out_proj(ao)
        xn2 = mx.fast.rms_norm(x, self.norm2_w, 1e-5)
        gate, up = mx.split(self.fc1(xn2), 2, axis=-1)
        return x + self.fc2(nn.silu(gate) * up)


class _H3DiTBlock(nn.Module):
    """Single MiniMax-H3 DiT block with Zero-Duplicate GPU+ANE SwiGLU FFN and optional Head-Sharded QKV."""

    def __init__(
        self,
        loader: MiniMaxH3WeightLoader,
        layer_idx: int,
        *,
        hidden: int = 5376,
        heads: int = 56,
        head_dim: int = 128,
        ffn: int = 14336,
        apply_silu: bool = False,
        dtype: mx.Dtype = mx.bfloat16,
        quant_bits: int | None = 8,
        policy: VideoHetPolicy | None = None,
        pool_mgr: VideoHetBlockPool | None = None,
        attn_mode: SparseAttnMode = "full",
        sparse_block_size: int = 512,
        sparse_top_k: int = 4,
    ) -> None:
        super().__init__()
        p = f"blocks.{layer_idx}"
        self.layer_idx = layer_idx
        self.hidden = hidden
        self.heads = heads
        self.head_dim = head_dim
        self.ffn = ffn
        self.apply_silu = apply_silu
        self.attn_mode: SparseAttnMode = attn_mode
        self.sparse_block_size = int(sparse_block_size)
        self.sparse_top_k = int(sparse_top_k)

        self.norm1_w = loader.get_base_tensor(f"{p}.norm1.weight", dtype)
        self.norm2_w = loader.get_base_tensor(f"{p}.norm2.weight", dtype)
        self.q_norm = loader.get_base_tensor(f"{p}.attn.q_norm.weight", dtype)
        self.k_norm = loader.get_base_tensor(f"{p}.attn.k_norm.weight", dtype)
        self.adaln_lin = loader.make_linear(f"{p}.adaln_proj.linear", dtype=mx.float32)
        self.out_proj = loader.make_linear(f"{p}.attn.out_proj", dtype=dtype, quant_bits=quant_bits)

        if pool_mgr is not None and pool_mgr.qkv_pool is not None and policy is not None and policy.c_ane_qkv > 0:
            gpu_qkv = loader.make_linear(f"{p}.attn.qkv_proj", dtype=dtype, quant_bits=quant_bits, row_slice=(0, policy.c_gpu_qkv))
            self.gpu_qkv = gpu_qkv
            self._het_qkv: HeadShardedVideoQKV | None = HeadShardedVideoQKV(
                gpu_qkv=gpu_qkv,
                ane_pool=pool_mgr.qkv_pool,
                layer_idx=layer_idx,
                tile_size=policy.tile_size,
                dual_ane_stream=policy.dual_ane_stream,
            )
        else:
            self.gpu_qkv = loader.make_linear(f"{p}.attn.qkv_proj", dtype=dtype, quant_bits=quant_bits)
            self._het_qkv = None

        if pool_mgr is not None and pool_mgr.ffn_pool is not None and policy is not None and policy.c_ane_ffn > 0:
            c_gpu = policy.c_gpu_ffn
            # Read & derotate fused mlp.fc1 ONCE (saves 2x I/O + 616 MB FP32 peak per layer!)
            w_fc1, _ = loader.get_merged_weight_and_bias(f"{p}.mlp.fc1", dtype=dtype)
            w_g = mx.contiguous(w_fc1[0:c_gpu, :])
            w_u = mx.contiguous(w_fc1[ffn : ffn + c_gpu, :])
            del w_fc1

            def _wrap_lin(w_mat: mx.array) -> nn.Module:
                od, id_ = int(w_mat.shape[0]), int(w_mat.shape[1])
                lin = nn.Linear(id_, od, bias=False)
                lin.weight = w_mat
                if quant_bits is not None and id_ >= 64 and (id_ % 64 == 0):
                    return nn.QuantizedLinear.from_linear(lin, group_size=64, bits=int(quant_bits))
                return lin

            gpu_gate = _wrap_lin(w_g)
            gpu_up = _wrap_lin(w_u)
            del w_g, w_u
            gpu_dn = loader.make_linear(f"{p}.mlp.fc2", dtype=dtype, quant_bits=quant_bits, col_slice=(0, c_gpu), keep_bias=False)
            self.gpu_gate = gpu_gate
            self.gpu_up = gpu_up
            self.gpu_dn = gpu_dn
            self._het_ffn: ChannelShardedVideoFFN | None = ChannelShardedVideoFFN(
                ffn_type="swiglu",
                gpu_gate=gpu_gate,
                gpu_up=gpu_up,
                gpu_down=gpu_dn,
                ane_pool=pool_mgr.ffn_pool,
                layer_idx=layer_idx,
                tile_size=policy.tile_size,
                output_scale=_h3_layer_ffn_headroom(layer_idx),
                dual_ane_stream=policy.dual_ane_stream,
            )
        else:
            self.gpu_fc1 = loader.make_linear(f"{p}.mlp.fc1", dtype=dtype, quant_bits=quant_bits)
            self.gpu_fc2 = loader.make_linear(f"{p}.mlp.fc2", dtype=dtype, quant_bits=quant_bits)
            self._het_ffn = None

    def __call__(
        self,
        x: mx.array,
        t_emb: mx.array,
        text_end: int,
        aud_end: int,
        r_txt: int,
        r_aud: int,
        r_vid: int,
        cos_f: mx.array,
        sin_f: mx.array,
        force_full_attn: bool = False,
    ) -> mx.array:
        s = int(x.shape[0])
        h_cnt, d = self.heads, self.head_dim

        # AdaLN: [M, t_dim] -> 6 tensors of [M*3, hidden]
        t_in = nn.silu(t_emb) if self.apply_silu else t_emb
        mod_raw = self.adaln_lin(t_in).reshape(int(t_emb.shape[0]) * 3, 6 * self.hidden).astype(x.dtype)
        sh_a, sc_a, g_a, sh_m, sc_m, g_m = mx.split(mod_raw, 6, axis=-1)

        # 1. Attention (compiled fused BF16 Q/K RMSNorm + partial split-half RoPE!)
        h = mx.fast.rms_norm(x, self.norm1_w, 1e-5)
        h = _h3_apply_seg_mod(h, sh_a, sc_a, text_end, aud_end, r_txt, r_aud, r_vid)
        qkv = self._het_qkv(h, slide_after=True) if self._het_qkv is not None else fast_video_linear(h, self.gpu_qkv)
        q, k, v = _fused_qknorm_rope_h3(qkv, self.q_norm, self.k_norm, cos_f, sin_f)
        eff_mode: SparseAttnMode = "full" if force_full_attn else ("block_topk" if self.attn_mode == "hybrid_sparse" else self.attn_mode)
        ao = video_sdpa(
            q, k, v,
            scale=d ** -0.5,
            mode=eff_mode,
            block_size=self.sparse_block_size,
            top_k_blocks=self.sparse_top_k,
            window_blocks=1,
            always_attend_prefix=aud_end,
        )[0].transpose(1, 0, 2).reshape(s, h_cnt * d)
        x = _h3_apply_seg_gate(x, fast_video_linear(ao, self.out_proj), g_a, text_end, aud_end, r_txt, r_aud, r_vid)

        # 2. Zero-Duplicate GPU+ANE SwiGLU FFN
        h2 = mx.fast.rms_norm(x, self.norm2_w, 1e-5)
        h2 = _h3_apply_seg_mod(h2, sh_m, sc_m, text_end, aud_end, r_txt, r_aud, r_vid)
        if self._het_ffn is not None:
            m_out = self._het_ffn(h2, slide_after=True)
        else:
            gate, up = mx.split(fast_video_linear(h2, self.gpu_fc1), 2, axis=-1)
            m_out = fast_video_linear(nn.silu(gate) * up, self.gpu_fc2)
        return _h3_apply_seg_gate(x, m_out, g_m, text_end, aud_end, r_txt, r_aud, r_vid)


def _eval_pdd_head(
    w_f32: mx.array,
    b_f32: mx.array,
    h_f32: mx.array,
    grid: list[float],
    start: int,
    stop: int,
) -> mx.array:
    """Exact ComfyUI `_pdd_head` dt-weighted multi-head projection."""
    n = len(grid) - 1
    rows = w_f32.reshape(n, -1, int(w_f32.shape[1]))
    brows = b_f32.reshape(n, -1)
    dt = np.array([grid[k] - grid[k + 1] for k in range(start, stop)], dtype=np.float32)
    wt = mx.array(dt / float(np.sum(dt)), dtype=mx.float32)
    first = max(start, 1)
    if first < stop:
        w_sel = rows[first:stop]
        b_sel = brows[first:stop]
        wt_sel = wt[first - start :]
        w_eff = rows[0] + mx.sum(wt_sel[:, None, None] * w_sel, axis=0)
        b_eff = brows[0] + mx.sum(wt_sel[:, None] * b_sel, axis=0)
    else:
        w_eff = rows[0]
        b_eff = brows[0]
    return h_f32 @ w_eff.T + b_eff


class MiniMaxH3HetRunner:
    """Ring-pooled Zero-Swap MiniMax-H3 Audio-Video DiT Runner (supports resident GPU shard OR NVMe streaming)."""

    def __init__(
        self,
        dit_path: Path,
        *,
        lora_path: Path | None = None,
        lora_strength: float = 1.0,
        use_het: bool = True,
        ane_cache_dir: Path | None = None,
        policy: VideoHetPolicy | None = None,
        gpu_quant_bits: int | None = 8,
        attn_mode: SparseAttnMode = "full",
        sparse_block_size: int = 512,
        sparse_top_k: int = 4,
    ) -> None:
        self.dit_path = Path(dit_path)
        self.lora_path = Path(lora_path) if lora_path is not None else None
        self.lora_strength = float(lora_strength)
        self.use_het = bool(use_het)
        self.ane_cache_dir = Path(ane_cache_dir) if ane_cache_dir is not None else None
        self.policy = policy if policy is not None else select_video_het_policy(MINIMAX_H3_SPEC)
        self.gpu_quant_bits = gpu_quant_bits
        self.attn_mode: SparseAttnMode = attn_mode
        self.sparse_block_size = int(sparse_block_size)
        self.sparse_top_k = int(sparse_top_k)

        self._loader: MiniMaxH3WeightLoader | None = None
        self._pool: VideoHetBlockPool | None = None
        self._blocks: list[_H3DiTBlock] | None = None  # resident when not streaming GPU from SSD

    def open(self) -> "MiniMaxH3HetRunner":
        self._loader = MiniMaxH3WeightLoader(self.dit_path, self.lora_path, lora_strength=self.lora_strength, nocache=True).open()
        ld = self._loader

        # Detect architecture parameters directly from safetensors
        self.head_dim = int(ld._base.tensor_meta("blocks.0.attn.q_norm.weight")["shape"][0])
        qkv_out = int(ld._base.tensor_meta("blocks.0.attn.qkv_proj.weight")["shape"][0])
        self.heads = qkv_out // (3 * self.head_dim)
        self.hidden = int(ld._base.tensor_meta("video_patch_proj.weight")["shape"][0])
        self.ffn = int(ld._base.tensor_meta("blocks.0.mlp.fc1.weight")["shape"][0]) // 2
        self.num_layers = len({int(k.split(".")[1]) for k in ld._base.keys() if k.startswith("blocks.")})
        self.use_adaln_curves = ld.has_base("adaln_t_table")

        self.video_patch_proj = ld.make_linear("video_patch_proj", dtype=mx.float32)
        self.audio_patch_proj = ld.make_linear("audio_patch_proj", dtype=mx.float32)
        self.condition_proj = ld.make_linear("condition_proj", dtype=mx.bfloat16)
        self.rope_inv_freq = ld.get_base_tensor("rope.inv_freq", mx.float32)
        if self.use_adaln_curves:
            self.adaln_t_table = ld.get_base_tensor("adaln_t_table", mx.float32)
            self.time_in = None
            self.time_out = None
        else:
            self.adaln_t_table = None
            self.time_in = ld.make_linear("time_embedder.proj_in", dtype=mx.float32)
            self.time_out = ld.make_linear("time_embedder.proj_out", dtype=mx.float32)

        n_ref = len({int(k.split(".")[2]) for k in ld._base.keys() if k.startswith("token_refiner.blocks.")})
        self.refiner_blocks = [
            _H3RefinerBlock(ld, f"token_refiner.blocks.{j}", self.heads, self.head_dim, mx.bfloat16)
            for j in range(n_ref)
        ]
        self.refiner_final_norm = ld.get_base_tensor("token_refiner.final_norm.weight", mx.bfloat16)

        self.final_norm = ld.get_base_tensor("final_layer.norm.weight", mx.bfloat16)
        self.final_adaln = ld.make_linear("final_layer.adaln_proj.linear", dtype=mx.float32)
        self.final_v_w, self.final_v_b = ld.get_merged_weight_and_bias("final_layer.video_out", dtype=mx.float32)
        self.final_a_w, self.final_a_b = ld.get_merged_weight_and_bias("final_layer.audio_out", dtype=mx.float32)
        self.pdd_steps = int(self.final_v_w.shape[0]) // 96

        if self.use_het and self.ane_cache_dir is not None:
            self._pool = VideoHetBlockPool(
                MINIMAX_H3_SPEC,
                self.policy,
                self.ane_cache_dir,
                enable_qkv=(self.policy.c_ane_qkv > 0),
            ).open()

        if not self.policy.stream_dit_gpu_from_ssd:
            # 32+ GB Mac: keep zero-duplicate GPU shard resident in Q8/BF16 (~13 GB) + 3-layer ANE ring!
            # Flush MLX Metal cache after EVERY block so temporary FP32 ConvRot+LoRA buffers never pile up into Swap!
            self._blocks = []
            for i in range(self.num_layers):
                blk = _H3DiTBlock(
                    ld,
                    i,
                    hidden=self.hidden,
                    heads=self.heads,
                    head_dim=self.head_dim,
                    ffn=self.ffn,
                    apply_silu=not self.use_adaln_curves,
                    dtype=mx.bfloat16,
                    quant_bits=self.gpu_quant_bits,
                    policy=self.policy if self.use_het else None,
                    pool_mgr=self._pool,
                    attn_mode=self.attn_mode,
                    sparse_block_size=self.sparse_block_size,
                    sparse_top_k=self.sparse_top_k,
                )
                mx.eval(blk.parameters())
                mx.clear_cache()
                self._blocks.append(blk)
            gc.collect()
            mx.clear_cache()
        return self

    def close(self) -> None:
        if self._pool is not None:
            self._pool.close()
            self._pool = None
        if self._blocks is not None:
            self._blocks.clear()
            self._blocks = None
        if self._loader is not None:
            self._loader.close()
            self._loader = None
        gc.collect()
        mx.clear_cache()

    def _time_embedding(self, unique_t: list[float]) -> mx.array:
        t_vals = mx.array(unique_t, dtype=mx.float32)
        if self.use_adaln_curves and self.adaln_t_table is not None:
            n_rows = int(self.adaln_t_table.shape[0])
            pos = mx.clip(t_vals, 0.0, 1.0) * (n_rows - 1)
            i0 = mx.minimum(mx.floor(pos).astype(mx.int32), mx.array(n_rows - 2, dtype=mx.int32))
            frac = (pos - i0.astype(mx.float32))[:, None]
            return self.adaln_t_table[i0] * (1.0 - frac) + self.adaln_t_table[i0 + 1] * frac
        assert self.time_in is not None and self.time_out is not None
        half = 128
        freqs = mx.exp(-math.log(10000.0) * mx.arange(half, dtype=mx.float32) / half)
        args = t_vals[:, None] * freqs[None, :]
        emb = mx.concatenate([mx.cos(args), mx.sin(args)], axis=-1)
        return self.time_out(nn.silu(self.time_in(emb)))

    def refine_text(self, text_states: mx.array) -> mx.array:
        x = self.condition_proj(text_states[0].astype(mx.bfloat16))
        for blk in self.refiner_blocks:
            x = blk(x)
        out = mx.fast.rms_norm(x, self.refiner_final_norm, 1e-5)
        mx.eval(out)
        return out

    def precompute_rope(self, position_ids: np.ndarray) -> tuple[mx.array, mx.array]:
        pos = mx.array(position_ids.astype(np.float32))  # [S, 3]
        per_axis = pos[:, :, None] * self.rope_inv_freq[None, None, :]  # [S, 3, 16]
        half = mx.concatenate([per_axis[:, 0, :], per_axis[:, 1, :], per_axis[:, 2, :]], axis=-1)  # [S, 48]
        # Compute sin/cos in FP32, cast once to BF16 for fused RoPE (matches ComfyUI rope_rotation_table)
        cos_f = mx.cos(half)[None, None, :, :].astype(mx.bfloat16)
        sin_f = mx.sin(half)[None, None, :, :].astype(mx.bfloat16)
        mx.eval(cos_f, sin_f)
        return cos_f, sin_f

    def step_forward(
        self,
        video_x: mx.array,
        audio_x: mx.array,
        refined_txt: mx.array,
        sigma_v: float,
        sigma_v_next: float,
        layout: dict[str, Any],
        rope_cos_sin: tuple[mx.array, mx.array],
        *,
        shift_video: float = SIGMA_SHIFT_VIDEO,
        shift_audio: float = SIGMA_SHIFT_AUDIO,
        force_full_step: bool = False,
    ) -> tuple[mx.array, mx.array]:
        """Run one full 50-layer MiniMax-H3 audio-video forward pass -> `(-v_vel, -a_vel)`."""
        assert self._loader is not None
        _, _, latent_t, lat_h, lat_w = video_x.shape
        t_v = 1.0 - sigma_v
        sigma_a = time_shift_sigma(sigma_v, shift_video, shift_audio)
        t_a = 1.0 - sigma_a

        unique_t = sorted({t_v, t_a})
        t_row = {tv: idx for idx, tv in enumerate(unique_t)}
        r_txt = t_row[t_v] * 3 + 1
        r_aud = t_row[t_a] * 3 + 2
        r_vid = t_row[t_v] * 3 + 0

        t_emb = self._time_embedding(unique_t)

        # Embed & pack [text | audio | video]
        v_emb = self.video_patch_proj(_h3_patchify_video(video_x.astype(mx.float32))).astype(mx.bfloat16)
        a_emb = self.audio_patch_proj(_h3_pack_audio(audio_x.astype(mx.float32))).astype(mx.bfloat16)
        h = mx.concatenate([refined_txt, a_emb, v_emb], axis=0)

        text_end = layout["text_seg"][1]
        aud_end = layout["audio_seg"][1]
        cos_f, sin_f = rope_cos_sin

        for i in range(self.num_layers):
            # In hybrid_sparse mode, pin 100% full exact attention on entry/exit layers (0..2, N-3..N-1) & edge steps!
            edge_layer = (i < 3) or (i >= self.num_layers - 3)
            force_full = bool(force_full_step or (self.attn_mode == "hybrid_sparse" and edge_layer))
            if self._blocks is not None:
                blk = self._blocks[i]
                h = blk(h, t_emb, text_end, aud_end, r_txt, r_aud, r_vid, cos_f, sin_f, force_full_attn=force_full)
                mx.eval(h)
                if (i + 1) % 10 == 0:
                    mx.clear_cache()
            else:
                # 16 GB NVMe streaming fallback: load 1 block GPU shard, compute with ANE ring, drop immediately!
                blk = _H3DiTBlock(
                    self._loader,
                    i,
                    hidden=self.hidden,
                    heads=self.heads,
                    head_dim=self.head_dim,
                    ffn=self.ffn,
                    apply_silu=not self.use_adaln_curves,
                    dtype=mx.bfloat16,
                    quant_bits=None,
                    policy=self.policy if self.use_het else None,
                    pool_mgr=self._pool,
                    attn_mode=self.attn_mode,
                    sparse_block_size=self.sparse_block_size,
                    sparse_top_k=self.sparse_top_k,
                )
                h = blk(h, t_emb, text_end, aud_end, r_txt, r_aud, r_vid, cos_f, sin_f, force_full_attn=force_full)
                mx.eval(h)
                del blk
                mx.clear_cache()

        # Final layer modulation + PDD or single head
        t_in = nn.silu(t_emb) if not self.use_adaln_curves else t_emb
        f_mod = self.final_adaln(t_in).reshape(int(t_emb.shape[0]), 2 * self.hidden)
        f_sh, f_sc = mx.split(f_mod, 2, axis=-1)

        a0, a1 = layout["audio_seg"]
        v0, v1 = layout["video_seg"]
        h_v = (mx.fast.rms_norm(h[v0:v1], self.final_norm, 1e-5).astype(mx.float32) * (1.0 + f_sc[t_row[t_v]]) + f_sh[t_row[t_v]])
        h_a = (mx.fast.rms_norm(h[a0:a1], self.final_norm, 1e-5).astype(mx.float32) * (1.0 + f_sc[t_row[t_a]]) + f_sh[t_row[t_a]])

        if self.pdd_steps > 1:
            grid_v = pdd_grid(self.pdd_steps, shift_video)
            grid_a = pdd_grid(self.pdd_steps, shift_audio)
            start = min(min(range(self.pdd_steps + 1), key=lambda k: abs(grid_v[k] - sigma_v)), self.pdd_steps - 1)
            stop = max(min(range(self.pdd_steps + 1), key=lambda k: abs(grid_v[k] - sigma_v_next)), start + 1)
            v_rows = _eval_pdd_head(self.final_v_w, self.final_v_b, h_v, grid_v, start, stop)
            a_rows = _eval_pdd_head(self.final_a_w, self.final_a_b, h_a, grid_a, start, stop)
        else:
            v_rows = h_v @ self.final_v_w.T + self.final_v_b
            a_rows = h_a @ self.final_a_w.T + self.final_a_b

        v_out = -_h3_unpatchify_video(v_rows, latent_t, lat_h // 2, lat_w // 2, 24)
        a_out = -_h3_unpack_audio(a_rows, ch=2)
        return v_out, a_out


# ---------------------------------------------------------------------------
# 5. Native MLX MiniMax-H3 Video VAE (ViT3D) & 32 kHz Stereo Audio VAE (BigVGAN)
# ---------------------------------------------------------------------------


def _kaiser_sinc_filter1d_np(cutoff: float, half_width: float, kernel_size: int) -> np.ndarray:
    even = kernel_size % 2 == 0
    half_size = kernel_size // 2
    delta_f = 4.0 * half_width
    a_val = 2.285 * (half_size - 1) * math.pi * delta_f + 7.95
    if a_val > 50.0:
        beta = 0.1102 * (a_val - 8.7)
    elif a_val >= 21.0:
        beta = 0.5842 * ((a_val - 21.0) ** 0.4) + 0.07886 * (a_val - 21.0)
    else:
        beta = 0.0
    window = np.kaiser(kernel_size, beta).astype(np.float64)
    t = (np.arange(-half_size, half_size, dtype=np.float64) + 0.5) if even else (np.arange(kernel_size, dtype=np.float64) - half_size)
    filt = 2.0 * cutoff * window * np.sinc(2.0 * cutoff * t)
    filt /= np.sum(filt)
    return filt.astype(np.float32)


def _snake_beta_mlx(x_nlc: mx.array, log_alpha: mx.array, log_beta: mx.array) -> mx.array:
    a = mx.exp(log_alpha)[None, None, :]
    b = mx.exp(log_beta)[None, None, :]
    s = mx.sin(a * x_nlc)
    return x_nlc + (s * s) / (b + 1e-9)


def _anti_aliased_snake_mlx(x_nlc: mx.array, log_alpha: mx.array, log_beta: mx.array, up_f: mx.array, dn_f: mx.array) -> mx.array:
    """Exact anti-aliased `Activation1d(SnakeBeta)` matching ComfyUI `audio_vae.py` in MLX `[B, L, C]` layout."""
    b, l, c = x_nlc.shape
    # UpSample1d(ratio=2, k=12): replicate pad (5, 5), depthwise conv_transpose1d * 2, crop [15:-15]
    pad_u = 5
    x_p = mx.concatenate([mx.repeat(x_nlc[:, :1, :], pad_u, axis=1), x_nlc, mx.repeat(x_nlc[:, -1:, :], pad_u, axis=1)], axis=1)
    # Depthwise ConvTranspose1d via reshape batch=B*C, C_in=1, C_out=1
    x_bc = x_p.transpose(0, 2, 1).reshape(b * c, l + 2 * pad_u, 1)
    u = mx.conv_transpose1d(x_bc, up_f, stride=2, padding=0) * 2.0
    u = u[:, 15:-15, :].reshape(b, c, -1).transpose(0, 2, 1)

    # Pointwise SnakeBeta
    u = _snake_beta_mlx(u, log_alpha, log_beta)

    # DownSample1d(ratio=2, k=12): replicate pad (5, 6), depthwise conv1d stride=2
    u_p = mx.concatenate([mx.repeat(u[:, :1, :], 5, axis=1), u, mx.repeat(u[:, -1:, :], 6, axis=1)], axis=1)
    u_bc = u_p.transpose(0, 2, 1).reshape(b * c, int(u_p.shape[1]), 1)
    d = mx.conv1d(u_bc, dn_f, stride=2, padding=0)
    return d.reshape(b, c, -1).transpose(0, 2, 1)


class MiniMaxH3AudioVAEDecoder:
    """Exact MLX BigVGAN 32 kHz Stereo Audio VAE Decoder matching ComfyUI `audio_vae.py`."""

    def __init__(self, audio_vae_path: Path) -> None:
        self.path = Path(audio_vae_path)
        self.sample_rate = 32000
        self.upsample_rates = (5, 5, 2, 2, 2, 2, 2)
        self.upsample_kernels = (9, 9, 4, 4, 4, 4, 4)
        self.resblock_kernels = (3, 7, 11)
        self.resblock_dilations = (1, 3, 5)
        f_np = _kaiser_sinc_filter1d_np(0.25, 0.3, 12)
        # MLX conv1d/conv_transpose1d weight shape for C_in=1, C_out=1: [1, K, 1]
        self._filt = mx.array(f_np[None, :, None])

    @staticmethod
    def _conv1d(x_nlc: mx.array, w_oik: mx.array, b: mx.array | None, *, padding: int = 0, dilation: int = 1) -> mx.array:
        w = w_oik.transpose(0, 2, 1)  # [O, K, I]
        y = mx.conv1d(x_nlc, w, stride=1, padding=padding, dilation=dilation)
        return y + b if b is not None else y

    @staticmethod
    def _conv_transpose1d(x_nlc: mx.array, w_iok: mx.array, b: mx.array | None, *, stride: int, padding: int) -> mx.array:
        # PyTorch ConvTranspose1d weight is [I, O, K]; MLX expects [O, K, I]
        w = w_iok.transpose(1, 2, 0)
        y = mx.conv_transpose1d(x_nlc, w, stride=stride, padding=padding)
        return y + b if b is not None else y

    def decode(self, z_bcst: mx.array) -> np.ndarray:
        """Decode `[1, 32, 2, T_a]` audio latent -> float32 stereo waveform `[2, L]` in `[-1, 1]` at 32 kHz."""
        with NVMeShardWindowReader(self.path, nocache=True) as r:
            mean = r.get("latents_mean", cache=False).astype(mx.float32)
            std = r.get("latents_std", cache=False).astype(mx.float32)
            # [1, 32, 2, T] -> [2, T, 32]
            z = z_bcst[0].transpose(1, 2, 0).astype(mx.float32) * std[None, None, :] + mean[None, None, :]
            x = self._conv1d(z, r.get("dec_in_proj.weight", cache=False).astype(mx.float32), r.get("dec_in_proj.bias", cache=False).astype(mx.float32))
            x = self._conv1d(x, r.get("decoder.conv_pre.weight", cache=False).astype(mx.float32), r.get("decoder.conv_pre.bias", cache=False).astype(mx.float32), padding=3)
            mx.eval(x)

            for i, (u, k) in enumerate(zip(self.upsample_rates, self.upsample_kernels)):
                x = self._conv_transpose1d(
                    x,
                    r.get(f"decoder.ups.{i}.0.weight", cache=False).astype(mx.float32),
                    r.get(f"decoder.ups.{i}.0.bias", cache=False).astype(mx.float32),
                    stride=u,
                    padding=(k - u) // 2,
                )
                xs = None
                for j, rk in enumerate(self.resblock_kernels):
                    rb_idx = i * len(self.resblock_kernels) + j
                    xr = x
                    for d_idx, dil in enumerate(self.resblock_dilations):
                        a1_idx = d_idx * 2
                        a2_idx = d_idx * 2 + 1
                        xt = _anti_aliased_snake_mlx(
                            xr,
                            r.get(f"decoder.resblocks.{rb_idx}.activations.{a1_idx}.act.alpha", cache=False).astype(mx.float32),
                            r.get(f"decoder.resblocks.{rb_idx}.activations.{a1_idx}.act.beta", cache=False).astype(mx.float32),
                            self._filt, self._filt,
                        )
                        xt = self._conv1d(
                            xt,
                            r.get(f"decoder.resblocks.{rb_idx}.convs1.{d_idx}.weight", cache=False).astype(mx.float32),
                            r.get(f"decoder.resblocks.{rb_idx}.convs1.{d_idx}.bias", cache=False).astype(mx.float32),
                            padding=(rk * dil - dil) // 2,
                            dilation=dil,
                        )
                        xt = _anti_aliased_snake_mlx(
                            xt,
                            r.get(f"decoder.resblocks.{rb_idx}.activations.{a2_idx}.act.alpha", cache=False).astype(mx.float32),
                            r.get(f"decoder.resblocks.{rb_idx}.activations.{a2_idx}.act.beta", cache=False).astype(mx.float32),
                            self._filt, self._filt,
                        )
                        xt = self._conv1d(
                            xt,
                            r.get(f"decoder.resblocks.{rb_idx}.convs2.{d_idx}.weight", cache=False).astype(mx.float32),
                            r.get(f"decoder.resblocks.{rb_idx}.convs2.{d_idx}.bias", cache=False).astype(mx.float32),
                            padding=(rk - 1) // 2,
                            dilation=1,
                        )
                        xr = xr + xt
                    xs = xr if xs is None else (xs + xr)
                x = xs / float(len(self.resblock_kernels))
                mx.eval(x)

            x = _anti_aliased_snake_mlx(
                x,
                r.get("decoder.activation_post.act.alpha", cache=False).astype(mx.float32),
                r.get("decoder.activation_post.act.beta", cache=False).astype(mx.float32),
                self._filt, self._filt,
            )
            x = self._conv1d(x, r.get("decoder.conv_post.weight", cache=False).astype(mx.float32), None, padding=3)
            x = mx.clip(x, -1.0, 1.0)
            mx.eval(x)
            wav = np.array(x[:, :, 0], dtype=np.float32)  # [2, L]
        gc.collect()
        mx.clear_cache()
        return wav


class MiniMaxH3VideoVAEDecoder:
    """Exact MLX ViT3D Video VAE Decoder (`minimax_h3_video_vae_fp16.safetensors`, spatial+temporal tiled)."""

    def __init__(self, video_vae_path: Path, *, dtype: mx.Dtype = mx.float16) -> None:
        self.path = Path(video_vae_path)
        self.dtype = dtype
        self.patch_size = 16
        self.patch_size_t = 4
        self.clip_length = 17
        self.token_drop = 3
        self.frame_pre_padding = (-self.clip_length) % self.patch_size_t  # 3
        self.tokens_chunk_size = math.ceil(self.clip_length / self.patch_size_t)  # 5
        self.token_overlap = (-self.token_drop) % self.tokens_chunk_size  # 2
        self.frame_overlap = max(self.token_overlap * self.patch_size_t - self.frame_pre_padding, 0)  # 5

    @staticmethod
    def _build_vit3d_rope(t: int, h: int, w: int, num_suffix: int, dim_head: int = 64) -> tuple[mx.array, mx.array]:
        rot_dim = int(dim_head * 0.75)  # 48
        n_dim = 3
        inv_freq = 1.0 / (100.0 ** np.arange(0.0, 1.0, (2.0 * n_dim) / rot_dim, dtype=np.float32))
        coords_list = [2.0 * ((np.arange(0.5, d, dtype=np.float32)) / d) - 1.0 for d in (t, h, w)]
        mg = np.stack(np.meshgrid(*coords_list, indexing="ij"), axis=-1).reshape(-1, 3)
        ids = np.concatenate([mg, np.zeros((num_suffix, 3), dtype=np.float32)], axis=0)
        angles = (2.0 * math.pi * ids[:, :, None] * inv_freq[None, None, :]).reshape(ids.shape[0], -1)  # [S, 24]
        return mx.array(np.cos(angles)[None, None, :, :]), mx.array(np.sin(angles)[None, None, :, :])

    def _decode_clip_tile(
        self,
        reader: NVMeShardWindowReader,
        z_tile: mx.array,
        block_prefix: str,
        num_layers: int,
        heads: int,
        dim_head: int,
        rope_cache: dict[tuple[int, int, int, int, int], tuple[mx.array, mx.array]] | None = None,
    ) -> mx.array:
        """Decode one or a batch of latent clip tiles `[B, 24, T, H, W]` -> `[B, 3, 4*T, 16*H, 16*W]`."""
        b, c, lt, lh, lw = z_tile.shape
        x_flat = z_tile.transpose(0, 2, 3, 4, 1).reshape(b, lt * lh * lw, c).astype(self.dtype)
        w_emb = reader.get("decoder.x_embedder.weight").astype(self.dtype)
        b_emb = reader.get("decoder.x_embedder.bias").astype(self.dtype)
        h = x_flat @ w_emb.T + b_emb

        reg = mx.broadcast_to(reader.get("decoder.register_tokens").astype(self.dtype), (b, int(reader.tensor_meta("decoder.register_tokens")["shape"][1]), int(h.shape[-1])))
        n_reg = int(reg.shape[1])
        h = mx.concatenate([h, reg, mx.zeros((b, 1, int(h.shape[-1])), dtype=self.dtype)], axis=1)
        rkey = (lt, lh, lw, n_reg + 1, dim_head)
        if rope_cache is not None and rkey in rope_cache:
            cos_f, sin_f = rope_cache[rkey]
        else:
            cos_f, sin_f = self._build_vit3d_rope(lt, lh, lw, n_reg + 1, dim_head=dim_head)
            if rope_cache is not None:
                rope_cache[rkey] = (cos_f, sin_f)
        qk_ones = mx.ones((dim_head,), dtype=self.dtype)
        s_tot = int(h.shape[1])

        for li in range(num_layers):
            bp = f"{block_prefix}.{li}"
            hn = mx.fast.rms_norm(h, reader.get(f"{bp}.norm1.weight").astype(self.dtype), 1e-5)
            qkv = hn @ reader.get(f"{bp}.attn.to_qkv.weight").astype(self.dtype).T + reader.get(f"{bp}.attn.to_qkv.bias").astype(self.dtype)
            qkv = qkv.reshape(b, s_tot, heads, 3 * dim_head)
            q, k, v = mx.split(qkv, 3, axis=-1)
            q = mx.fast.rms_norm(q, qk_ones, 1e-5).transpose(0, 2, 1, 3)
            k = mx.fast.rms_norm(k, qk_ones, 1e-5).transpose(0, 2, 1, 3)
            v = v.transpose(0, 2, 1, 3)
            q = _apply_h3_partial_split_half_rope(q, cos_f, sin_f)
            k = _apply_h3_partial_split_half_rope(k, cos_f, sin_f)
            ao = mx.fast.scaled_dot_product_attention(q, k, v, scale=dim_head ** -0.5).transpose(0, 2, 1, 3).reshape(b, s_tot, heads * dim_head)
            ao = ao @ reader.get(f"{bp}.attn.to_out.weight").astype(self.dtype).T + reader.get(f"{bp}.attn.to_out.bias").astype(self.dtype)
            h = h + ao * reader.get(f"{bp}.scale1").astype(self.dtype)

            hn2 = mx.fast.rms_norm(h, reader.get(f"{bp}.norm2.weight").astype(self.dtype), 1e-5)
            ff1 = hn2 @ reader.get(f"{bp}.ff.w1.weight").astype(self.dtype).T + reader.get(f"{bp}.ff.w1.bias").astype(self.dtype)
            fg, fu = mx.split(ff1, 2, axis=-1)
            ff2 = (nn.silu(fg) * fu) @ reader.get(f"{bp}.ff.w2.weight").astype(self.dtype).T + reader.get(f"{bp}.ff.w2.bias").astype(self.dtype)
            h = h + ff2 * reader.get(f"{bp}.scale2").astype(self.dtype)
            if (li + 1) % 6 == 0:
                mx.eval(h)

        h = mx.fast.layer_norm(h, reader.get("decoder.norm_out.weight").astype(self.dtype), reader.get("decoder.norm_out.bias").astype(self.dtype), 1e-5)
        out = h[:, : lt * lh * lw, :] @ reader.get("decoder.proj_out.weight").astype(self.dtype).T + reader.get("decoder.proj_out.bias").astype(self.dtype)
        out = out.reshape(b, lt, lh, lw, 3, self.patch_size_t, self.patch_size, self.patch_size)
        out = out.transpose(0, 4, 1, 5, 2, 6, 3, 7).reshape(b, 3, lt * self.patch_size_t, lh * self.patch_size, lw * self.patch_size)
        mx.eval(out)
        return out

    def _split_tiles(self, input_len: int, tile_size: int = 256, overlap_min: int = 64) -> tuple[list[int], list[int], list[int]]:
        """Exact ComfyUI `MiniMaxH3VideoVAE.split_tiles` spatial partitioning."""
        if tile_size >= input_len:
            return [0], [input_len], []
        n = math.ceil(input_len / tile_size)
        while True:
            overlaps = [overlap_min] * (n - 1)
            remaining = tile_size * n - sum(overlaps) - input_len
            if remaining < 0:
                n += 1
            else:
                break
        remaining_units = remaining // self.patch_size
        for k in range(remaining_units):
            overlaps[k % (n - 1)] += self.patch_size
        starts = [0]
        for k in range(n - 1):
            starts.append(starts[-1] + tile_size - overlaps[k])
        return starts, [tile_size] * n, overlaps

    @staticmethod
    def _linear_blend(a: np.ndarray, b: np.ndarray, blend_extent: int, axis: int) -> np.ndarray:
        """Exact ComfyUI linear-ramp overlap blend (eliminates flat-average tile seams)."""
        ext = min(a.shape[axis], b.shape[axis], blend_extent)
        if ext <= 0:
            return b
        pos = np.arange(ext, dtype=np.float32)
        wa = 1.0 - pos / float(ext)
        wb = pos / float(ext)
        sh = [1] * a.ndim
        sh[axis] = ext
        wa = wa.reshape(sh)
        wb = wb.reshape(sh)
        sa = [slice(None)] * a.ndim
        sa[axis] = slice(-ext, None)
        sb = [slice(None)] * b.ndim
        sb[axis] = slice(0, ext)
        blended = a[tuple(sa)] * wa + b[tuple(sb)] * wb
        if ext < b.shape[axis]:
            sr = [slice(None)] * b.ndim
            sr[axis] = slice(ext, None)
            return np.concatenate([blended, b[tuple(sr)]], axis=axis)
        return blended

    def _decode_temporal_pad_frames(self, z_len: int, pad_tokens: int) -> int:
        if pad_tokens <= 0:
            return 0
        intra_tail = self.clip_length % self.patch_size_t
        if intra_tail == 0:
            return pad_tokens * self.patch_size_t
        z_before = z_len - pad_tokens
        return sum(
            (intra_tail if (z_before + k) % self.tokens_chunk_size == 0 else self.patch_size_t)
            for k in range(pad_tokens)
        )

    def _decode_temporal_frame_plan(self, z_len: int, num_chunks: int, pad_tokens: int) -> int:
        chunk_dec = self.tokens_chunk_size * self.patch_size_t
        split_count = int(self.token_drop > 0) + 1
        total_frames = 0
        final_overlap = 0
        for ci in range(num_chunks):
            t0 = ci * self.tokens_chunk_size
            t1 = t0 + self.tokens_chunk_size + self.token_overlap
            clip_len = max(0, min(t1, z_len) - min(t0, z_len)) * self.patch_size_t
            for j in range(split_count):
                f0 = j * chunk_dec
                f1 = min(f0 + chunk_dec, clip_len)
                cf = max(0, f1 - f0 - self.frame_pre_padding)
                if j == 0:
                    total_frames += cf
                else:
                    final_overlap = cf
        return total_frames + final_overlap - self._decode_temporal_pad_frames(z_len, pad_tokens)

    @staticmethod
    def _build_sol_geometry(t_len: int, h_len: int, w_len: int, *, window: int = 16, block: int = 5, time_shift: int = 2, num_global: int = 5) -> dict[str, Any]:
        """Exact ComfyUI `NonCausalViT3DDecoder._build_geometry` (Sol-H3-VAE, zero spatial/temporal seams!)."""
        hw = h_len * w_len
        nb = math.ceil(t_len / block)
        starts = [min(b * block, t_len) * hw + b * num_global for b in range(nb + 1)]
        total_rows = starts[-1]
        t_arr = np.arange(t_len, dtype=np.int32)
        tblk = t_arr // block
        starts_np = np.array(starts, dtype=np.int32)
        row = (starts_np[tblk] + (t_arr - tblk * block) * hw)[:, None, None] + np.arange(hw, dtype=np.int32).reshape(1, h_len, w_len)
        glob = (starts_np[1:] - num_global)[:, None] + np.arange(num_global, dtype=np.int32)[None, :]  # [nb, 5]

        def _spans(n: int, shift: int, size: int) -> list[tuple[int, int]]:
            n_sp = math.ceil((n + shift) / size)
            return [(lo, hi) for i in range(n_sp) if (hi := min((i + 1) * size - shift, n)) > (lo := max(i * size - shift, 0))]

        rot_dim = 48
        inv_freq = 1.0 / (100.0 ** np.arange(0.0, 1.0, 6.0 / rot_dim, dtype=np.float32))
        shifts: list[dict[str, Any]] = []
        for s_sh, st_sh in ((0, 0), (window // 2, time_shift)):
            axes = [(((np.arange(n, dtype=np.float32) + o) % m) + 0.5) / m * 2.0 - 1.0 for n, o, m in ((t_len, st_sh, block), (h_len, s_sh, window), (w_len, s_sh, window))]
            ids = np.zeros((total_rows, 3), dtype=np.float32)
            ids[row.reshape(-1)] = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
            angles = (2.0 * math.pi * ids[:, :, None] * inv_freq[None, None, :]).reshape(total_rows, -1)  # [N, 24]
            cos_f = mx.array(np.cos(angles)[None, None, :, :].astype(np.float16))
            sin_f = mx.array(np.sin(angles)[None, None, :, :].astype(np.float16))
            # Group windows by (len(qi), len(ki)) for batched Metal SDPA!
            groups: dict[tuple[int, int], list[tuple[np.ndarray, np.ndarray]]] = {}
            for t_lo, t_hi in _spans(t_len, st_sh, block):
                blks = sorted({t_lo // block, (t_hi - 1) // block})
                gk = glob[blks].reshape(-1)
                for y_lo, y_hi in _spans(h_len, s_sh, window):
                    for x_lo, x_hi in _spans(w_len, s_sh, window):
                        qi = row[t_lo:t_hi, y_lo:y_hi, x_lo:x_hi].reshape(-1)
                        ki = np.concatenate([qi, gk], axis=0)
                        groups.setdefault((int(qi.shape[0]), int(ki.shape[0])), []).append((qi, ki))
            batched_wins = []
            scatter_parts: list[np.ndarray] = []
            for wins in groups.values():
                for c0 in range(0, len(wins), 32):
                    sub = wins[c0 : c0 + 32]
                    q_np = np.stack([w[0] for w in sub], axis=0)  # [W, Lq]
                    k_np = np.stack([w[1] for w in sub], axis=0)  # [W, Lk]
                    batched_wins.append((mx.array(q_np), mx.array(k_np)))
                    scatter_parts.append(q_np.reshape(-1))
            for b_idx in range(nb):
                scatter_parts.append(glob[b_idx])
            all_idx_np = np.concatenate(scatter_parts, axis=0)
            inv_perm_np = np.argsort(all_idx_np).astype(np.int32)
            shifts.append({"cos": cos_f, "sin": sin_f, "wins": batched_wins, "inv_perm": mx.array(inv_perm_np)})

        return {
            "rows": list(zip(starts[:-1], starts[1:])),
            "total_rows": total_rows,
            "tok": mx.array(row.reshape(-1)),
            "glob": mx.array(glob.reshape(-1)),
            "glob_blocks": [mx.array(glob[b]) for b in range(nb)],
            "shifts": shifts,
        }

    def _decode_sol_noncausal(
        self,
        r: NVMeShardWindowReader,
        z_bcthw: mx.array,
        num_layers: int,
        heads: int,
        dim_head: int,
    ) -> np.ndarray:
        """Decode whole clip in ONE pass via official distilled 24L Sol-H3-VAE (`NonCausalViT3DDecoder`, ~3.5x faster!)."""
        _, c, lt, lh, lw = z_bcthw.shape
        still = lt == 1
        if still:
            z_bcthw = mx.repeat(z_bcthw, 5, axis=2)
            lt = 5
        dim = heads * dim_head
        geo = self._build_sol_geometry(lt, lh, lw)
        total_rows = geo["total_rows"]
        rows = geo["rows"]
        num_global = 5

        # Embed tokens & global register rows in block-major order (exact match to ComfyUI)
        z_flat = z_bcthw[0].transpose(1, 2, 3, 0).reshape(-1, c).astype(self.dtype)
        tok_emb = z_flat @ r.get("decoder.x_embedder.weight").astype(self.dtype).T + r.get("decoder.x_embedder.bias").astype(self.dtype)
        reg = r.get("decoder.register_tokens").astype(self.dtype)[0]  # [4, D]
        glob_one = mx.concatenate([reg, mx.zeros((1, dim), dtype=self.dtype)], axis=0)  # [5, D]

        # Build contiguous block-major hidden tensor `[total_rows, D]` cleanly via concat
        blk_parts = []
        hw = lh * lw
        off = 0
        for r0, r1 in rows:
            n_tok = (r1 - r0) - num_global
            blk_parts.append(tok_emb[off : off + n_tok])
            blk_parts.append(glob_one)
            off += n_tok
        x = mx.concatenate(blk_parts, axis=0)
        mx.eval(x)

        qk_ones = mx.ones((dim_head,), dtype=self.dtype)
        scale = dim_head ** -0.5

        for li in range(num_layers):
            bp = f"decoder.blocks.{li}"
            sh = geo["shifts"][li % 2]
            hn = mx.fast.rms_norm(x, r.get(f"{bp}.norm1.weight").astype(self.dtype), 1e-5)
            qkv = hn @ r.get(f"{bp}.attn.to_qkv.weight").astype(self.dtype).T + r.get(f"{bp}.attn.to_qkv.bias").astype(self.dtype)
            qkv = qkv.reshape(total_rows, heads, 3 * dim_head)
            q, k, v = mx.split(qkv, 3, axis=-1)
            q = mx.fast.rms_norm(q, qk_ones, 1e-5).transpose(1, 0, 2)[None]  # [1, H, N, Dh]
            k = mx.fast.rms_norm(k, qk_ones, 1e-5).transpose(1, 0, 2)[None]
            v = v.transpose(1, 0, 2)[None]
            # Split-half partial RoPE (rot_dim=48)
            cf, sf = sh["cos"].astype(self.dtype), sh["sin"].astype(self.dtype)
            q0, q1 = q[..., :24], q[..., 24:48]
            k0, k1 = k[..., :24], k[..., 24:48]
            q = mx.concatenate([cf * q0 - sf * q1, sf * q0 + cf * q1, q[..., 48:]], axis=-1)[0].transpose(1, 0, 2)  # [N, H, Dh]
            k = mx.concatenate([cf * k0 - sf * k1, sf * k0 + cf * k1, k[..., 48:]], axis=-1)[0].transpose(1, 0, 2)
            v = v[0].transpose(1, 0, 2)  # [N, H, Dh]

            # Batched local window SDPA + per-block global token SDPA -> assemble full `[N, D]` via precomputed inv_perm
            scatter_val: list[mx.array] = []
            for q_mat, k_mat in sh["wins"]:
                nw, lq = int(q_mat.shape[0]), int(q_mat.shape[1])
                lk = int(k_mat.shape[1])
                qw = mx.take(q, q_mat.reshape(-1), axis=0).reshape(nw, lq, heads, dim_head).transpose(0, 2, 1, 3)
                kw = mx.take(k, k_mat.reshape(-1), axis=0).reshape(nw, lk, heads, dim_head).transpose(0, 2, 1, 3)
                vw = mx.take(v, k_mat.reshape(-1), axis=0).reshape(nw, lk, heads, dim_head).transpose(0, 2, 1, 3)
                ow = mx.fast.scaled_dot_product_attention(qw, kw, vw, scale=scale).transpose(0, 2, 1, 3).reshape(nw * lq, dim)
                scatter_val.append(ow)
            for r0, r1 in rows:
                qg = q[r1 - num_global : r1].transpose(1, 0, 2)[None]
                kg = k[r0:r1].transpose(1, 0, 2)[None]
                vg = v[r0:r1].transpose(1, 0, 2)[None]
                og = mx.fast.scaled_dot_product_attention(qg, kg, vg, scale=scale)[0].transpose(1, 0, 2).reshape(num_global, dim)
                scatter_val.append(og)

            attn_out = mx.take(mx.concatenate(scatter_val, axis=0), sh["inv_perm"], axis=0)
            del q, k, v, scatter_val

            w_out = r.get(f"{bp}.attn.to_out.weight").astype(self.dtype).T
            b_out = r.get(f"{bp}.attn.to_out.bias").astype(self.dtype)
            sc1 = r.get(f"{bp}.scale1").astype(self.dtype)
            n2_w = r.get(f"{bp}.norm2.weight").astype(self.dtype)
            w1 = r.get(f"{bp}.ff.w1.weight").astype(self.dtype).T
            b1 = r.get(f"{bp}.ff.w1.bias").astype(self.dtype)
            w2 = r.get(f"{bp}.ff.w2.weight").astype(self.dtype).T
            b2 = r.get(f"{bp}.ff.w2.bias").astype(self.dtype)
            sc2 = r.get(f"{bp}.scale2").astype(self.dtype)

            # Row-chunked post-attention + SwiGLU FFN keeps peak activation <350 MB even at 768p 124f!
            x_parts: list[mx.array] = []
            for r0, r1 in rows:
                xb = x[r0:r1] + (attn_out[r0:r1] @ w_out + b_out) * sc1
                hn2 = mx.fast.rms_norm(xb, n2_w, 1e-5)
                fg, fu = mx.split(hn2 @ w1 + b1, 2, axis=-1)
                xb = xb + ((nn.silu(fg) * fu) @ w2 + b2) * sc2
                x_parts.append(xb)
            x = mx.concatenate(x_parts, axis=0)
            mx.eval(x)
            if (li + 1) % 4 == 0:
                mx.clear_cache()

        # Unpatchify each native 5-latent block & trim first 3 pre-padding frames
        norm_w = r.get("decoder.norm_out.weight").astype(self.dtype)
        norm_b = r.get("decoder.norm_out.bias").astype(self.dtype)
        proj_w = r.get("decoder.proj_out.weight").astype(self.dtype)
        proj_b = r.get("decoder.proj_out.bias").astype(self.dtype)
        frames_out: list[np.ndarray] = []
        for r0, r1 in rows:
            n_tok = (r1 - r0) - num_global
            tb_b = n_tok // hw
            hb = mx.fast.layer_norm(x[r0 : r1 - num_global], norm_w, norm_b, 1e-5)
            yb = hb @ proj_w.T + proj_b
            yb = yb.reshape(1, tb_b, lh, lw, 3, self.patch_size_t, self.patch_size, self.patch_size)
            yb = yb.transpose(0, 4, 1, 5, 2, 6, 3, 7).reshape(1, 3, tb_b * self.patch_size_t, lh * self.patch_size, lw * self.patch_size)
            yb = yb[:, :, 3:, :, :]  # trim 3 pre-padding frames per 5-latent block
            mx.eval(yb)
            frames_out.append(np.array(yb.astype(mx.float32)))
            if still:
                break

        vid = np.concatenate(frames_out, axis=2)[0]
        if still:
            vid = vid[:, :1]
        vid = vid * IMAGENET_STD[:, None, None, None] + IMAGENET_MEAN[:, None, None, None]
        return np.clip(vid * 255.0, 0.0, 255.0).astype(np.uint8).transpose(1, 2, 3, 0)

    def decode(self, z_bcthw: mx.array, *, spatial_tile_px: int = 256) -> np.ndarray:
        """Decode `[1, 24, T_lat, H_lat, W_lat]` normalized latents -> uint8 RGB `[F, H, W, 3]`."""
        with NVMeShardWindowReader(self.path, nocache=True) as r:
            mean = mx.array(H3_VIDEO_LATENTS_MEAN.reshape(1, 24, 1, 1, 1), dtype=mx.float32)
            std = mx.array(H3_VIDEO_LATENTS_STD.reshape(1, 24, 1, 1, 1), dtype=mx.float32)
            z = z_bcthw.astype(mx.float32) * std + mean

            # post_quant_conv: 1x1x1 conv [24, 24, 1, 1, 1]
            pq_w = r.get("post_quant_conv.weight").astype(mx.float32).reshape(24, 24)
            pq_b = r.get("post_quant_conv.bias").astype(mx.float32)
            b, c, lt, lh, lw = z.shape
            z = (z.transpose(0, 2, 3, 4, 1) @ pq_w.T + pq_b).transpose(0, 4, 1, 2, 3)

            ks = r.keys()
            is_sol_noncausal = any(k.startswith("decoder.blocks.") for k in ks) and not any(k.startswith("decoder.transformer_blocks.") for k in ks)
            block_prefix = "decoder.blocks" if is_sol_noncausal else "decoder.transformer_blocks"
            num_layers = len({int(k[len(block_prefix) + 1 :].split(".", 1)[0]) for k in ks if k.startswith(f"{block_prefix}.")})
            dim = int(r.tensor_meta("decoder.x_embedder.weight")["shape"][0])
            dim_head = 64
            heads = dim // dim_head

            if is_sol_noncausal:
                vid = self._decode_sol_noncausal(r, z, num_layers, heads, dim_head)
                gc.collect()
                mx.clear_cache()
                return vid

            # Temporal chunking matching ComfyUI `MiniMaxH3VideoVAE.decode_temporal`
            pseudo_tot = lt + self.token_drop
            pad_tokens = (-pseudo_tot) % self.tokens_chunk_size
            num_chunks = (pseudo_tot + pad_tokens) // self.tokens_chunk_size - 1
            if num_chunks < 1:
                pad_tokens += self.tokens_chunk_size
                num_chunks += 1
            if pad_tokens > 0:
                z = mx.concatenate([z, mx.repeat(z[:, :, -1:, :, :], pad_tokens, axis=2)], axis=2)

            target_f = self._decode_temporal_frame_plan(lt + pad_tokens, num_chunks, pad_tokens)
            chunk_dec = self.tokens_chunk_size * self.patch_size_t
            h_px, w_px = lh * self.patch_size, lw * self.patch_size
            y_idx, y_len, y_ov = self._split_tiles(h_px, tile_size=spatial_tile_px, overlap_min=64)
            x_idx, x_len, x_ov = self._split_tiles(w_px, tile_size=spatial_tile_px, overlap_min=64)

            frames_out: list[np.ndarray] = []
            dec_overlap: np.ndarray | None = None
            rope_cache: dict[tuple[int, int, int, int, int], tuple[mx.array, mx.array]] = {}
            tile_batch = 2

            for ci in range(num_chunks):
                t0 = ci * self.tokens_chunk_size
                t1 = t0 + self.tokens_chunk_size + self.token_overlap
                clip_z = z[:, :, t0:t1, :, :]

                if len(y_idx) == 1 and len(x_idx) == 1:
                    clip_dec = np.array(
                        self._decode_clip_tile(
                            r, clip_z, block_prefix, num_layers, heads, dim_head, rope_cache=rope_cache
                        ).astype(mx.float32)
                    )
                else:
                    # Exact ComfyUI linear-blended spatial tiled decode with batched row inference (zero seams, ~2x faster!)
                    out_t = int(clip_z.shape[2]) * self.patch_size_t
                    canvas = np.empty((1, 3, out_t, h_px, w_px), dtype=np.float32)
                    strip: np.ndarray | None = None
                    out_y = 0
                    for yi, (yp, yl) in enumerate(zip(y_idx, y_len)):
                        zy0, zyl = yp // self.patch_size, yl // self.patch_size
                        row_slices = [
                            clip_z[:, :, :, zy0 : zy0 + zyl, (xp // self.patch_size) : ((xp + xl) // self.patch_size)]
                            for xp, xl in zip(x_idx, x_len)
                        ]
                        row_tiles: list[np.ndarray] = []
                        for k0 in range(0, len(row_slices), tile_batch):
                            grp = row_slices[k0 : k0 + tile_batch]
                            dec_b = np.array(
                                self._decode_clip_tile(
                                    r, mx.concatenate(grp, axis=0), block_prefix, num_layers, heads, dim_head, rope_cache=rope_cache
                                ).astype(mx.float32)
                            )
                            for bi in range(len(grp)):
                                row_tiles.append(dec_b[bi : bi + 1])

                        new_strip = np.empty((1, 3, out_t, y_ov[yi], w_px), dtype=np.float32) if yi < len(y_idx) - 1 else None
                        left_tail: np.ndarray | None = None
                        out_x = 0
                        tile_h = 0
                        for xi, ((xp, xl), tile) in enumerate(zip(zip(x_idx, x_len), row_tiles)):
                            if yi > 0 and strip is not None:
                                tile = self._linear_blend(strip[..., :, xp : xp + xl], tile, y_ov[yi - 1], axis=-2)
                            if xi > 0 and left_tail is not None:
                                tile = self._linear_blend(left_tail, tile, x_ov[xi - 1], axis=-1)
                            if xi < len(x_idx) - 1:
                                left_tail = tile[..., :, -x_ov[xi] :].copy()
                                tile = tile[..., :, : -x_ov[xi]]
                            else:
                                left_tail = None
                            if yi < len(y_idx) - 1 and new_strip is not None:
                                new_strip[..., :, out_x : out_x + tile.shape[-1]] = tile[..., -y_ov[yi] :, :]
                                tile = tile[..., : -y_ov[yi], :]
                            canvas[..., out_y : out_y + tile.shape[-2], out_x : out_x + tile.shape[-1]] = tile
                            tile_h = tile.shape[-2]
                            out_x += tile.shape[-1]
                        strip = new_strip
                        out_y += tile_h
                    clip_dec = canvas

                for j in range(2):
                    f0 = j * chunk_dec
                    f1 = min(f0 + chunk_dec, clip_dec.shape[2])
                    part = clip_dec[:, :, f0 + self.frame_pre_padding : f1, :, :]
                    if j == 0:
                        if dec_overlap is not None:
                            part = self._linear_blend(dec_overlap, part, self.frame_overlap, axis=-3)
                            dec_overlap = None
                        frames_out.append(part)
                    else:
                        dec_overlap = part.copy()
                if ci == num_chunks - 1 and dec_overlap is not None:
                    frames_out.append(dec_overlap)
                    dec_overlap = None

        vid = np.concatenate(frames_out, axis=2)  # [1, 3, F_pad, H, W]
        vid = vid[0, :, : max(1, target_f), :, :]
        vid = vid * IMAGENET_STD[:, None, None, None] + IMAGENET_MEAN[:, None, None, None]
        vid = np.clip(vid * 255.0, 0.0, 255.0).astype(np.uint8).transpose(1, 2, 3, 0)
        gc.collect()
        mx.clear_cache()
        return vid


def _save_av_mp4(frames_u8: np.ndarray, audio_2l: np.ndarray, output_path: Path, *, fps: int = 24, sr: int = 32000) -> None:
    """Write H.264 video + 32 kHz stereo AAC audio into a synchronized `.mp4` via `ffmpeg`."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_vid = output_path.with_suffix(".video_only.mp4")
    tmp_wav = output_path.with_suffix(".audio.wav")

    import imageio

    writer = imageio.get_writer(
        str(tmp_vid),
        fps=fps,
        codec="libx264",
        pixelformat="yuv420p",
        output_params=["-crf", "16", "-preset", "medium"],
    )
    for fr in frames_u8:
        writer.append_data(fr)
    writer.close()

    pcm = np.clip(audio_2l.T * 32767.0, -32768.0, 32767.0).astype(np.int16)
    with wave.open(str(tmp_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    ffmpeg = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
    if not Path(ffmpeg).is_file():
        import imageio_ffmpeg

        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

    subprocess.run(
        [
            ffmpeg, "-y", "-loglevel", "error",
            "-i", str(tmp_vid), "-i", str(tmp_wav),
            "-c:v", "copy", "-c:a", "aac", "-b:a", "256k",
            "-movflags", "+faststart", "-shortest",
            str(output_path),
        ],
        check=True,
    )
    tmp_vid.unlink(missing_ok=True)
    tmp_wav.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# 6. End-to-End Zero-Swap MiniMax-H3 Audio-Video Generator
# ---------------------------------------------------------------------------


@dataclass
class MiniMaxH3GenerationResult:
    output_path: str
    width: int
    height: int
    num_frames: int
    fps: int
    audio_seconds: float
    steps: int
    seed: int
    pdd_turbo: bool
    attn_mode: str
    heterogeneous: bool
    text_sec: float
    model_load_sec: float
    dit_sec: float
    dit_step_sec: float
    video_vae_sec: float
    audio_vae_sec: float
    total_sec: float
    peak_memory_gb: float
    swapouts_delta: int
    policy: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


MINIMAX_EXTRA_TOKENS = (
    "<d>", "</d>", "<|cutoff|>",
    "<|lyrics_start|>", "<|lyrics_end|>",
    "<|caption_start|>", "<|caption_end|>",
)


def _resolve_qwen3_tokenizer(model_root: Path) -> Any:
    from transformers import AutoTokenizer

    tok = None
    for cand in (model_root / "tokenizer", model_root / "qwen3_tokenizer"):
        if (cand / "tokenizer.json").is_file() or (cand / "vocab.json").is_file():
            tok = AutoTokenizer.from_pretrained(str(cand))
            break
    if tok is None:
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-VL-32B-Instruct")
    tok.add_special_tokens({"additional_special_tokens": list(MINIMAX_EXTRA_TOKENS)})
    return tok


def _resolve_default_lora_path(model_root: Path, *, steps: int | None = None) -> Path | None:
    """Prefer newest quality Turbo LoRA matching `steps` installed in `model_root/loras/`."""
    loras_dir = model_root / "loras"
    if steps is not None and steps <= 4:
        order = (
            "minimax_h3_fl2v_turbo_4step_v1.3_768p_comfyui_bf16.safetensors",
            "minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors",
            "minimax_h3_fl2v_turbo_8step_v1.2_768p_comfyui_bf16.safetensors",
            "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors",
        )
    else:
        order = (
            "minimax_h3_fl2v_turbo_8step_v1.2_768p_comfyui_bf16.safetensors",
            "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors",
            "minimax_h3_fl2v_turbo_4step_v1.3_768p_comfyui_bf16.safetensors",
            "minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors",
        )
    for name in order:
        cand = loras_dir / name
        if cand.is_file():
            return cand
    return None


def _default_video_shift_for_lora(lora_path: Path | None) -> float:
    """Official LightX2V/MiniMax-H3 training shifts: 6.0 for 768p Turbo LoRAs, 12.0 for 544p/base."""
    if lora_path is not None and "768p" in lora_path.name.lower():
        return 6.0
    return SIGMA_SHIFT_VIDEO


def _resolve_default_video_vae_path(model_root: Path) -> Path:
    """Prefer official distilled 24-layer Sol-H3-VAE (zero seams, ~3.5x faster) when installed."""
    vae_dir = model_root / "vae"
    for name in ("minimax_h3_sol_vae_fp16.safetensors", "minimax_h3_video_vae_fp16.safetensors"):
        cand = vae_dir / name
        if cand.is_file():
            return cand
    return vae_dir / "minimax_h3_video_vae_fp16.safetensors"


def generate_minimax_h3_video(
    model_root: Path | str,
    prompt: str,
    *,
    output_path: Path | str = "minimax_h3_out.mp4",
    width: int = 832,
    height: int = 480,
    latent_t: int = 22,
    fps: int = 24,
    steps: int = 4,
    seed: int = 42,
    use_lora: bool = True,
    lora_path: Path | str | None = None,
    lora_strength: float = 1.0,
    video_vae_path: Path | str | None = None,
    shift_video: float | None = None,
    shift_audio: float = SIGMA_SHIFT_AUDIO,
    use_het: bool = True,
    ane_cache_dir: Path | str | None = None,
    auto_export_ane: bool = True,
    policy: VideoHetPolicy | None = None,
    attn_mode: SparseAttnMode = "full",
    sparse_block_size: int = 512,
    sparse_top_k: int = 5,
    gpu_quant_bits: int | None = 8,
    verbose: bool = True,
) -> MiniMaxH3GenerationResult:
    """Generate a synchronized Video + 32 kHz Stereo Audio MP4 with MiniMax-H3 (Zero-Swap)."""
    model_root = Path(model_root)
    out_path = Path(output_path)

    dit_path = model_root / "diffusion_models" / "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
    if not use_lora:
        resolved_lora: Path | None = None
    elif lora_path is not None:
        resolved_lora = Path(lora_path)
    else:
        resolved_lora = _resolve_default_lora_path(model_root, steps=steps)
    eff_shift_v = float(shift_video) if shift_video is not None else _default_video_shift_for_lora(resolved_lora)
    eff_shift_a = float(shift_audio)
    te_path = model_root / "text_encoders" / "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
    v_vae_path = Path(video_vae_path) if video_vae_path is not None else _resolve_default_video_vae_path(model_root)
    a_vae_path = model_root / "vae" / "minimax_h3_audio_vae_fp32.safetensors"

    # Latent dims: spatial 16x (must be even latent_h, latent_w for 2x2 patch -> multiples of 32px)
    width = max(64, (width // 32) * 32)
    height = max(64, (height // 32) * 32)
    lat_h, lat_w = height // 16, width // 16
    est_frames = sum(FRAME_PER_TOKEN[k % 5] for k in range(latent_t))
    audio_t = max(16, round((est_frames / float(fps)) * 40.0))  # 40 Hz audio latents

    if seed < 0:
        seed = random.randint(0, 2**32 - 1)
    mx.random.seed(seed)
    np.random.seed(seed)

    prev_cache_limit = mx.set_cache_limit(256 * 1024 * 1024)
    mx.reset_peak_memory()
    swap_start = _vm_swapouts()
    t_total_0 = time.perf_counter()

    try:
        return _generate_minimax_h3_video_impl(
            model_root=model_root,
            out_path=out_path,
            prompt=prompt,
            dit_path=dit_path,
            resolved_lora=resolved_lora,
            eff_shift_v=eff_shift_v,
            eff_shift_a=eff_shift_a,
            te_path=te_path,
            v_vae_path=v_vae_path,
            a_vae_path=a_vae_path,
            width=width,
            height=height,
            lat_h=lat_h,
            lat_w=lat_w,
            latent_t=latent_t,
            est_frames=est_frames,
            audio_t=audio_t,
            fps=fps,
            steps=steps,
            seed=seed,
            use_lora=use_lora,
            lora_strength=lora_strength,
            use_het=use_het,
            ane_cache_dir=ane_cache_dir,
            auto_export_ane=auto_export_ane,
            policy=policy,
            attn_mode=attn_mode,
            sparse_block_size=sparse_block_size,
            sparse_top_k=sparse_top_k,
            gpu_quant_bits=gpu_quant_bits,
            verbose=verbose,
            swap_start=swap_start,
            t_total_0=t_total_0,
        )
    finally:
        mx.set_cache_limit(prev_cache_limit)


def _generate_minimax_h3_video_impl(
    *,
    model_root: Path,
    out_path: Path,
    prompt: str,
    dit_path: Path,
    resolved_lora: Path | None,
    eff_shift_v: float,
    eff_shift_a: float,
    te_path: Path,
    v_vae_path: Path,
    a_vae_path: Path,
    width: int,
    height: int,
    lat_h: int,
    lat_w: int,
    latent_t: int,
    est_frames: int,
    audio_t: int,
    fps: int,
    steps: int,
    seed: int,
    use_lora: bool,
    lora_strength: float,
    use_het: bool,
    ane_cache_dir: Path | str | None,
    auto_export_ane: bool,
    policy: VideoHetPolicy | None,
    attn_mode: SparseAttnMode,
    sparse_block_size: int,
    sparse_top_k: int,
    gpu_quant_bits: int | None,
    verbose: bool,
    swap_start: int,
    t_total_0: float,
) -> MiniMaxH3GenerationResult:

    if verbose:
        lora_lbl = resolved_lora.name if resolved_lora is not None else "none"
        print(
            f"[MiniMax-H3-Het] {width}x{height} lat_t={latent_t} ({est_frames}f, audio_t={audio_t}) "
            f"steps={steps} shift_v={eff_shift_v:g}/a={eff_shift_a:g} lora={lora_lbl} "
            f"het={use_het} attn={attn_mode} seed={seed}",
            flush=True,
        )

    # 1. Zero-Swap 50-Layer NVMe FlashQwen3VL32BEncoder (0.00 GB residual RAM!)
    t_txt_0 = time.perf_counter()
    tok = _resolve_qwen3_tokenizer(model_root)
    q3 = FlashQwen3VL32BEncoder(te_path, tok, window_layers=2, nocache=True)
    text_states = q3(prompt)
    mx.eval(text_states)
    del q3, tok
    gc.collect()
    mx.clear_cache()
    text_sec = time.perf_counter() - t_txt_0
    if verbose:
        print(f"  [1/5] FlashQwen3-VL-32B (50L NVMe): {text_sec:.2f}s (txt={tuple(text_states.shape)})", flush=True)

    # 2. Export/Open 50-Layer Ring-Pooled ANE Cache + MiniMaxH3HetRunner
    t_load_0 = time.perf_counter()
    active_policy = policy if policy is not None else select_video_het_policy(MINIMAX_H3_SPEC)
    cache_path: Path | None = None
    if use_het:
        with MiniMaxH3WeightLoader(dit_path, resolved_lora, lora_strength=lora_strength) as _l:
            sig = _l.lora_signature()
        cache_path = Path(ane_cache_dir) if ane_cache_dir is not None else (model_root / f"{MINIMAX_H3_ANE_CACHE_SUBDIR}-{sig}")
        mf = load_video_ane_manifest(cache_path)
        if mf is None or mf.get("lora_signature") != sig or not (cache_path / "ffn_00.mlmodelc").is_dir():
            if not auto_export_ane:
                raise FileNotFoundError(f"Missing MiniMax-H3 ANE cache at {cache_path}")
            if verbose:
                print(f"  [2/5] Exporting 50-layer MiniMax-H3 ANE cache to {cache_path} ...", flush=True)
            cache_path, active_policy = export_minimax_h3_ane_cache(
                dit_path,
                cache_path,
                lora_path=resolved_lora,
                lora_strength=lora_strength,
                policy=active_policy,
                progress_cb=(
                    (lambda i, n, st: print(f"        layer {i:02d}/{n} ({st})", flush=True))
                    if verbose
                    else None
                ),
            )
        elif policy is None and "policy" in mf:
            active_policy = VideoHetPolicy(**mf["policy"])

    runner = MiniMaxH3HetRunner(
        dit_path,
        lora_path=resolved_lora,
        lora_strength=lora_strength,
        use_het=use_het,
        ane_cache_dir=cache_path,
        policy=active_policy,
        gpu_quant_bits=gpu_quant_bits,
        attn_mode=attn_mode,
        sparse_block_size=sparse_block_size,
        sparse_top_k=sparse_top_k,
    ).open()
    refined_txt = runner.refine_text(text_states)
    del text_states
    model_load_sec = time.perf_counter() - t_load_0
    if verbose:
        print(
            f"  [2/5] 50-layer DiT load (win={active_policy.ane_window_size}, pdd={runner.pdd_steps}): {model_load_sec:.2f}s",
            flush=True,
        )

    # 3. Joint Audio-Video Denoising Loop (`pdd_grid` for video & audio shifts!)
    layout = build_h3_t2va_layout(int(refined_txt.shape[0]), latent_t, lat_h, lat_w, audio_t)
    rope_cos_sin = runner.precompute_rope(layout["position_ids"])

    sigmas_v = pdd_grid(steps, eff_shift_v)
    sigmas_a = pdd_grid(steps, eff_shift_a)
    v_lat = mx.random.normal((1, 24, latent_t, lat_h, lat_w), dtype=mx.float32)
    a_lat = mx.random.normal((1, 32, 2, audio_t), dtype=mx.float32)
    mx.eval(v_lat, a_lat)

    t_dit_0 = time.perf_counter()
    try:
        for si in range(steps):
            t_s0 = time.perf_counter()
            sv, sv_next = sigmas_v[si], sigmas_v[si + 1]
            sa, sa_next = sigmas_a[si], sigmas_a[si + 1]
            v_vel, a_vel = runner.step_forward(
                v_lat, a_lat, refined_txt, sv, sv_next, layout, rope_cos_sin,
                shift_video=eff_shift_v, shift_audio=eff_shift_a,
                force_full_step=(si == 0 or si == steps - 1),
            )
            v_lat = v_lat + (sv_next - sv) * v_vel
            a_lat = a_lat + (sa_next - sa) * a_vel
            del v_vel, a_vel
            mx.eval(v_lat, a_lat)
            mx.clear_cache()
            if verbose:
                print(
                    f"  [3/5] step {si + 1:02d}/{steps} sigma_v={sv:.4f}->{sv_next:.4f} "
                    f"({time.perf_counter() - t_s0:.2f}s)",
                    flush=True,
                )
    finally:
        runner.close()
        del refined_txt, rope_cos_sin
        gc.collect()
        mx.clear_cache()

    dit_sec = time.perf_counter() - t_dit_0
    dit_step_sec = dit_sec / max(1, steps)

    # 4. ViT3D Video VAE Decode
    t_vvae_0 = time.perf_counter()
    v_vae = MiniMaxH3VideoVAEDecoder(v_vae_path, dtype=mx.float16)
    frames_u8 = v_vae.decode(v_lat)
    del v_vae, v_lat
    video_vae_sec = time.perf_counter() - t_vvae_0
    if verbose:
        print(f"  [4/5] ViT3D Video VAE: {video_vae_sec:.2f}s (frames={frames_u8.shape})", flush=True)

    # 5. BigVGAN 32 kHz Stereo Audio VAE Decode + Synchronized MP4 Mux
    t_avae_0 = time.perf_counter()
    a_vae = MiniMaxH3AudioVAEDecoder(a_vae_path)
    wav_2l = a_vae.decode(a_lat)
    del a_vae, a_lat
    _save_av_mp4(frames_u8, wav_2l, out_path, fps=fps, sr=32000)
    audio_vae_sec = time.perf_counter() - t_avae_0
    total_sec = time.perf_counter() - t_total_0
    peak_gb = mx.get_peak_memory() / (1024**3)
    swap_delta = _vm_swapouts() - swap_start

    if verbose:
        print(
            f"  [5/5] BigVGAN Audio+Mux: {audio_vae_sec:.2f}s | TOTAL: {total_sec:.2f}s "
            f"(DiT {dit_sec:.2f}s = {dit_step_sec:.2f}s/step) | "
            f"peak_mlx={peak_gb:.2f}GB swapouts_delta={swap_delta} -> {out_path}",
            flush=True,
        )

    return MiniMaxH3GenerationResult(
        output_path=str(out_path),
        width=width,
        height=height,
        num_frames=int(frames_u8.shape[0]),
        fps=fps,
        audio_seconds=round(float(wav_2l.shape[1]) / 32000.0, 2),
        steps=steps,
        seed=seed,
        pdd_turbo=use_lora,
        attn_mode=attn_mode,
        heterogeneous=use_het,
        text_sec=round(text_sec, 3),
        model_load_sec=round(model_load_sec, 3),
        dit_sec=round(dit_sec, 3),
        dit_step_sec=round(dit_step_sec, 3),
        video_vae_sec=round(video_vae_sec, 3),
        audio_vae_sec=round(audio_vae_sec, 3),
        total_sec=round(total_sec, 3),
        peak_memory_gb=round(peak_gb, 3),
        swapouts_delta=int(swap_delta),
        policy=active_policy.to_dict() if use_het else None,
    )


def _cli() -> None:
    import argparse

    p = argparse.ArgumentParser(description="Zero-Swap Heterogeneous GPU+ANE MiniMax-H3 Audio-Video Runner")
    p.add_argument("--model-root", type=Path, required=True)
    p.add_argument("--ane-cache", type=Path, default=None)
    p.add_argument("--export-only", action="store_true")
    p.add_argument("--force-export", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--no-lora", action="store_true")
    p.add_argument("--lora-path", type=Path, default=None)
    p.add_argument("--lora-strength", type=float, default=1.0)
    p.add_argument("--video-vae-path", type=Path, default=None)
    p.add_argument("--shift-video", type=float, default=None)
    p.add_argument("--shift-audio", type=float, default=SIGMA_SHIFT_AUDIO)
    p.add_argument("--prompt", type=str, default="integrated_multimodal_description: [Shot 1] A cinematic golden-hour shot of a cozy alpine cabin fireplace crackling warmly as snow falls gently outside a frosty window, warm amber light reflecting on wooden beams, shallow depth of field, 35mm film texture.\n\noverall_soundscape: Crisp crackling wood embers in the hearth, soft muffled winter wind blowing outside the glass.\n\nnon_diegetic_music: N/A")
    p.add_argument("--width", type=int, default=832)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--latent-t", type=int, default=22)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--attn-mode", type=str, default="full", choices=["full", "hybrid_sparse", "block_topk", "temporal_window"])
    p.add_argument("--no-het", action="store_true")
    p.add_argument("--output", type=Path, default=Path("minimax_h3_out.mp4"))
    p.add_argument("--json-out", type=Path, default=None)
    args = p.parse_args()

    dit_path = args.model_root / "diffusion_models" / "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
    lora_path = None if args.no_lora else (args.lora_path if args.lora_path is not None else _resolve_default_lora_path(args.model_root))

    if args.export_only:
        t0 = time.perf_counter()
        cache_dir, pol = export_minimax_h3_ane_cache(
            dit_path,
            args.ane_cache,
            lora_path=lora_path,
            lora_strength=args.lora_strength,
            workers=args.workers,
            force=args.force_export,
            progress_cb=lambda i, n, st: print(f"[export] layer {i:02d}/{n} ({st}) {time.perf_counter() - t0:.1f}s", flush=True),
        )
        print(f"Exported MiniMax-H3 ANE cache to {cache_dir} in {time.perf_counter() - t0:.1f}s | policy={pol.to_dict()}")
        return

    res = generate_minimax_h3_video(
        args.model_root,
        args.prompt,
        output_path=args.output,
        width=args.width,
        height=args.height,
        latent_t=args.latent_t,
        steps=args.steps,
        seed=args.seed,
        use_lora=not args.no_lora,
        lora_path=lora_path,
        lora_strength=args.lora_strength,
        video_vae_path=args.video_vae_path,
        shift_video=args.shift_video,
        shift_audio=args.shift_audio,
        use_het=not args.no_het,
        ane_cache_dir=args.ane_cache,
        attn_mode=args.attn_mode,
    )
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(res.to_dict(), indent=2), encoding="utf-8")


if __name__ == "__main__":
    _cli()

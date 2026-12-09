"""Zero-Swap Heterogeneous Metal GPU + ANE Engine for Tencent HunyuanVideo-1.5 (`hunyuan15_het.py`).

Built on `mlx_het_turbo.core.video_het`, delivering native Apple Silicon FP8-scaled + LightX2V 4-step LoRA
end-to-end video generation with zero swap (`vm_stat` swapouts = 0):
  1. **Online FP8-Scaled (`F8_E4M3` + `scale_weight`) + LightX2V 4-Step LoRA Merger**:
     Reads `hunyuanvideo1.5_480p_t2v_cfg_distilled_fp8_scaled.safetensors` and merges
     `hunyuanvideo1.5_t2v_480p_lightx2v_4step_lora_rank_32_bf16.safetensors` (`W_fp8 * s + strength * U @ D`,
     `b + strength * diff_b`, `norm + strength * diff`) directly layer-by-layer with zero extra disk writes.
  2. **100% Resident 54-Block Static `2048`-Tile ANE Cache (`~1.1 GB` M3 Max / `~1.7 GB` M4)**:
     Compiles all 54 `double_blocks.{0..53}` `img_mlp` (2048 -> 8192 -> 2048 GELU-tanh) and optional
     `img_attn_qkv` (2048 -> 6144) into zero-duplicate GPU+ANE shards (`2.08x` M3 Max `17.20 TF`;
     `3.59x` M4 `11.49 TF`), achieving ~15–31s 4-step 480p DiT generation.
  3. **Zero-Swap 4-Layer NVMe `FlashQwen25VL7BEncoder` + `FlashByT5SmallEncoder`**:
     Streams Qwen2.5-VL-7B FP8 directly from NVMe (`F_NOCACHE`), extracts hidden layer `-3` (after layer 26
     of 28, no final RMS norm) with official HunyuanVideo-1.5 system template cropping, and drops RAM to
     `0.00 GB` before DiT loads. Streams ByT5-Small only when quoted glyph text appears in the prompt.
  4. **Native MLX 32-Channel Causal 3D `Hunyuan15VAEDecoder`**:
     Exact port of HunyuanVideo-1.5's 16x-spatial / 4x-temporal 32ch `CarriedConv3d` + `RMS_norm` +
     `UpSmpl` pixel-unshuffle decoder with 2-latent-frame streaming carry (< 3 GB peak RAM).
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
import subprocess
import time
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mlx_het_turbo.core.video_het import (
    HUNYUAN_VIDEO_15_SPEC,
    ChannelShardedVideoFFN,
    HeadShardedVideoQKV,
    NVMeShardWindowReader,
    SparseAttnMode,
    VideoHetBlockPool,
    VideoHetPolicy,
    compile_video_ffn_shard_mlc,
    compile_video_qkv_shard_mlc,
    load_video_ane_manifest,
    select_video_het_policy,
    video_sdpa,
    write_video_ane_manifest,
)

HUNYUAN15_ANE_CACHE_SUBDIR = "HunyuanVideo-1.5-ane-int8"
HUNYUAN15_LATENT_SCALE_FACTOR = 1.03682
HUNYUAN15_DEFAULT_SHIFT = 7.0
HUNYUAN15_SYSTEM_TEMPLATE = (
    "<|im_start|>system\nYou are a helpful assistant. Describe the video by detailing the following aspects:\n"
    "1. The main content and theme of the video.\n"
    "2. The color, shape, size, texture, quantity, text, and spatial relationships of the objects.\n"
    "3. Actions, events, behaviors temporal relationships, physical movement changes of the objects.\n"
    "4. background environment, light, style and atmosphere.\n"
    "5. camera angles, movements, and transitions used in the video.<|im_end|>\n"
    "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
)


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


# ---------------------------------------------------------------------------
# 1. FP8-Scaled + LightX2V 4-Step LoRA Online Weight Merger
# ---------------------------------------------------------------------------


def _base_to_lora_stem(base_stem: str) -> str:
    """Map HunyuanVideo-1.5 FP8 safetensors module stem -> ComfyUI LightX2V LoRA stem."""
    s = base_stem
    # Double-stream block mappings
    s = s.replace(".img_attn_proj", ".img_attn.proj")
    s = s.replace(".img_attn_qkv", ".img_attn.qkv")
    s = s.replace(".img_mlp.fc1", ".img_mlp.0")
    s = s.replace(".img_mlp.fc2", ".img_mlp.2")
    s = s.replace(".img_mod.linear", ".img_mod.lin")
    s = s.replace(".txt_attn_proj", ".txt_attn.proj")
    s = s.replace(".txt_attn_qkv", ".txt_attn.qkv")
    s = s.replace(".txt_mlp.fc1", ".txt_mlp.0")
    s = s.replace(".txt_mlp.fc2", ".txt_mlp.2")
    s = s.replace(".txt_mod.linear", ".txt_mod.lin")
    # Time / TokenRefiner mappings
    s = s.replace("time_in.mlp.0", "time_in.in_layer")
    s = s.replace("time_in.mlp.2", "time_in.out_layer")
    s = s.replace("txt_in.c_embedder.linear_1", "txt_in.c_embedder.in_layer")
    s = s.replace("txt_in.c_embedder.linear_2", "txt_in.c_embedder.out_layer")
    s = s.replace("txt_in.t_embedder.mlp.0", "txt_in.t_embedder.in_layer")
    s = s.replace("txt_in.t_embedder.mlp.2", "txt_in.t_embedder.out_layer")
    s = s.replace(".self_attn_proj", ".self_attn.proj")
    s = s.replace(".self_attn_qkv", ".self_attn.qkv")
    s = s.replace(".mlp.fc1", ".mlp.0")
    s = s.replace(".mlp.fc2", ".mlp.2")
    return f"diffusion_model.{s}"


class Hunyuan15WeightLoader:
    """Layer-by-layer FP8-scaled dequantizer + optional LightX2V LoRA online merger."""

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

    def open(self) -> "Hunyuan15WeightLoader":
        self._base = NVMeShardWindowReader(self.dit_path, nocache=self.nocache)
        if self.lora_path is not None and self.lora_path.is_file() and self.lora_strength != 0.0:
            self._lora = NVMeShardWindowReader(self.lora_path, nocache=self.nocache)
        return self

    def close(self) -> None:
        if self._base is not None:
            self._base.close()
            self._base = None
        if self._lora is not None:
            self._lora.close()
            self._lora = None

    def __enter__(self) -> "Hunyuan15WeightLoader":
        return self.open()

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def lora_signature(self) -> str:
        if self.lora_path is None or not self.lora_path.is_file() or self.lora_strength == 0.0:
            return "base"
        h = hashlib.sha256(f"{self.lora_path.name}:{self.lora_path.stat().st_size}:{self.lora_strength:.4f}".encode()).hexdigest()[:12]
        return f"lora_{h}"

    def _read_base_tensor_f32(self, key: str) -> mx.array:
        assert self._base is not None
        meta = self._base.tensor_meta(key)
        raw = self._base.get(key, cache=False)
        w = raw.astype(mx.float32)
        if meta["dtype"] == "F8_E4M3":
            # Look up ComfyUI scaled FP8 weight scale: `*.scale_weight`
            scale_key = key[:-len(".weight")] + ".scale_weight" if key.endswith(".weight") else f"{key}.scale_weight"
            if self._base.has(scale_key):
                s = self._base.get(scale_key, cache=False).astype(mx.float32)
                w = w * s
        return w

    def get_merged_weight_and_bias(
        self,
        base_stem: str,
        *,
        dtype: mx.Dtype = mx.bfloat16,
    ) -> tuple[mx.array, mx.array | None]:
        """Return merged `(weight, bias)` for `base_stem` with FP8 scale + LoRA delta applied in FP32."""
        assert self._base is not None
        w = self._read_base_tensor_f32(f"{base_stem}.weight")
        b = self._read_base_tensor_f32(f"{base_stem}.bias") if self._base.has(f"{base_stem}.bias") else None

        if self._lora is not None and self.lora_strength != 0.0:
            lstem = _base_to_lora_stem(base_stem)
            up_k = f"{lstem}.lora_up.weight"
            dn_k = f"{lstem}.lora_down.weight"
            if self._lora.has(up_k) and self._lora.has(dn_k):
                up = self._lora.get(up_k, cache=False).astype(mx.float32)
                dn = self._lora.get(dn_k, cache=False).astype(mx.float32)
                rank = int(dn.shape[0])
                alpha_k = f"{lstem}.alpha"
                if self._lora.has(alpha_k):
                    alpha = float(np.array(self._lora.get(alpha_k, cache=False).astype(mx.float32)).item())
                    scale = (alpha / rank) * self.lora_strength
                else:
                    scale = self.lora_strength
                orig_shape = w.shape
                w2 = w.reshape(int(orig_shape[0]), -1)
                up2 = up.reshape(int(up.shape[0]), rank)
                dn2 = dn.reshape(rank, -1)
                w = (w2 + mx.array(scale, dtype=mx.float32) * (up2 @ dn2)).reshape(orig_shape)
            diff_k = f"{lstem}.diff"
            if self._lora.has(diff_k):
                diff = self._lora.get(diff_k, cache=False).astype(mx.float32)
                w = w + mx.array(self.lora_strength, dtype=mx.float32) * diff
            diff_b_k = f"{lstem}.diff_b"
            if self._lora.has(diff_b_k):
                db = self._lora.get(diff_b_k, cache=False).astype(mx.float32)
                if b is None:
                    b = mx.array(self.lora_strength, dtype=mx.float32) * db
                else:
                    b = b + mx.array(self.lora_strength, dtype=mx.float32) * db

        w_out = w.astype(dtype)
        b_out = b.astype(dtype) if b is not None else None
        return w_out, b_out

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
        """Build an MLX `nn.Linear` or `nn.QuantizedLinear` from `base_stem`, optionally sharded."""
        w, b = self.get_merged_weight_and_bias(base_stem, dtype=dtype)
        if row_slice is not None:
            r0, r1 = row_slice
            w = mx.contiguous(w[r0:r1, :])
            if b is not None:
                b = mx.contiguous(b[r0:r1])
        if col_slice is not None:
            c0, c1 = col_slice
            w = mx.contiguous(w[:, c0:c1])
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
# 2. 54-Block Static `2048`-Tile ANE Cache Exporter (~1.1–1.7 GB Total!)
# ---------------------------------------------------------------------------


def export_hunyuan15_ane_cache(
    dit_path: Path,
    cache_dir: Path | None = None,
    *,
    lora_path: Path | None = None,
    lora_strength: float = 1.0,
    policy: VideoHetPolicy | None = None,
    force: bool = False,
    progress_cb: Any | None = None,
) -> tuple[Path, VideoHetPolicy]:
    """Compile all 54 HunyuanVideo-1.5 `double_blocks` into zero-duplicate static `2048`-tile `.mlmodelc`."""
    dit_path = Path(dit_path)
    if policy is None:
        policy = select_video_het_policy(HUNYUAN_VIDEO_15_SPEC)

    with Hunyuan15WeightLoader(dit_path, lora_path, lora_strength=lora_strength, nocache=True) as loader:
        sig = loader.lora_signature()
        if cache_dir is None:
            cache_dir = dit_path.parents[2] / f"{HUNYUAN15_ANE_CACHE_SUBDIR}-{sig}"
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)

        c_in = HUNYUAN_VIDEO_15_SPEC.hidden_size
        c_gpu_ffn = policy.c_gpu_ffn
        c_ane_ffn = policy.c_ane_ffn
        c_gpu_qkv = policy.c_gpu_qkv
        c_ane_qkv = policy.c_ane_qkv
        prefer_mil = policy.ane_format == "mlprogram_sram_chunked"

        for i in range(HUNYUAN_VIDEO_15_SPEC.num_layers):
            ffn_mlc = cache_dir / f"ffn_{i:02d}.mlmodelc"
            qkv_mlc = cache_dir / f"qkv_{i:02d}.mlmodelc"
            need_ffn = (c_ane_ffn > 0) and (force or not ffn_mlc.is_dir())
            need_qkv = (c_ane_qkv > 0) and (force or not qkv_mlc.is_dir())
            if not need_ffn and not need_qkv:
                if progress_cb:
                    progress_cb(i + 1, HUNYUAN_VIDEO_15_SPEC.num_layers, "cached")
                continue

            if need_ffn:
                w1, b1 = loader.get_merged_weight_and_bias(f"double_blocks.{i}.img_mlp.fc1", dtype=mx.float16)
                w2, _ = loader.get_merged_weight_and_bias(f"double_blocks.{i}.img_mlp.fc2", dtype=mx.float16)
                mx.eval(w1, w2) if b1 is None else mx.eval(w1, b1, w2)
                w1_np = np.ascontiguousarray(np.array(w1[c_gpu_ffn:, :], dtype=np.float16)[:, :, None, None])
                b1_np = np.ascontiguousarray(np.array(b1[c_gpu_ffn:], dtype=np.float16)) if b1 is not None else None
                w2_np = np.ascontiguousarray(np.array(w2[:, c_gpu_ffn:], dtype=np.float16)[:, :, None, None])
                del w1, b1, w2
                compile_video_ffn_shard_mlc(
                    ffn_type="gelu_tanh",
                    w_up_oihw=w1_np,
                    w_down_oihw=w2_np,
                    b_up=b1_np,
                    c_in=c_in,
                    c_ane_hid=c_ane_ffn,
                    mlc_path=ffn_mlc,
                    tmp_stem=cache_dir / f"_tmp_ffn_{i:02d}",
                    tile_size=policy.tile_size,
                    n_chunks=policy.ffn_sram_chunks,
                    headroom=HUNYUAN_VIDEO_15_SPEC.ffn_headroom,
                    prefer_mil=prefer_mil,
                )
                del w1_np, b1_np, w2_np

            if need_qkv:
                wqkv, bqkv = loader.get_merged_weight_and_bias(f"double_blocks.{i}.img_attn_qkv", dtype=mx.float16)
                mx.eval(wqkv) if bqkv is None else mx.eval(wqkv, bqkv)
                w_np = np.ascontiguousarray(np.array(wqkv[c_gpu_qkv:, :], dtype=np.float16)[:, :, None, None])
                b_np = np.ascontiguousarray(np.array(bqkv[c_gpu_qkv:], dtype=np.float16)) if bqkv is not None else None
                del wqkv, bqkv
                compile_video_qkv_shard_mlc(
                    w_qkv_oihw=w_np,
                    b_qkv=b_np,
                    c_in=c_in,
                    c_ane_out=c_ane_qkv,
                    mlc_path=qkv_mlc,
                    tmp_stem=cache_dir / f"_tmp_qkv_{i:02d}",
                    tile_size=policy.tile_size,
                    prefer_mil=prefer_mil,
                )
                del w_np, b_np

            gc.collect()
            mx.clear_cache()
            if progress_cb:
                progress_cb(i + 1, HUNYUAN_VIDEO_15_SPEC.num_layers, "compiled")

    mf_path = write_video_ane_manifest(cache_dir, HUNYUAN_VIDEO_15_SPEC, policy)
    mf = json.loads(mf_path.read_text(encoding="utf-8"))
    mf["lora_signature"] = sig
    mf_path.write_text(json.dumps(mf, indent=2), encoding="utf-8")
    return cache_dir, policy


# ---------------------------------------------------------------------------
# 3. Zero-Swap 4-Layer NVMe FlashQwen25VL7BEncoder + FlashByT5SmallEncoder
# ---------------------------------------------------------------------------


def _apply_1d_rope(x: mx.array, freqs_cos: mx.array, freqs_sin: mx.array) -> mx.array:
    """NeoX half-split 1D RoPE for Qwen2.5-VL `[B, H, L, D]`."""
    d2 = int(x.shape[-1]) // 2
    x1 = x[..., :d2]
    x2 = x[..., d2:]
    c = freqs_cos[None, None, :, :].astype(x.dtype)
    s = freqs_sin[None, None, :, :].astype(x.dtype)
    return mx.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], axis=-1)


class FlashQwen25VL7BEncoder:
    """Zero-swap 4-layer NVMe direct-`pread` Qwen2.5-VL-7B FP8/BF16 text encoder (`0.00 GB` residual RAM).

    Matches ComfyUI `HunyuanVideo15Tokenizer` + `Qwen25_7BVLIModel(layer='hidden', layer_idx=-3,
    layer_norm_hidden_state=False)` exactly: stops after layer 26 of 28 (index 25, before final norm)
    and slices off the system template up to `<|im_start|>user\\n`.
    """

    def __init__(
        self,
        weights_path: Path,
        tokenizer: Any,
        *,
        target_layer_idx: int = -3,
        window_layers: int = 4,
        rope_theta: float = 1_000_000.0,
        nocache: bool = True,
        max_cache: int = 32,
    ) -> None:
        self.weights_path = Path(weights_path)
        self.tokenizer = tokenizer
        self.target_layer_idx = int(target_layer_idx)
        self.window_layers = max(1, int(window_layers))
        self.rope_theta = float(rope_theta)
        self.nocache = bool(nocache)
        self.max_cache = int(max_cache)
        self._cache: OrderedDict[str, mx.array] = OrderedDict()

    @staticmethod
    def _detect_layout(reader: NVMeShardWindowReader) -> tuple[str, int]:
        ks = reader.keys()
        for pref in ("model.layers.", "language_model.model.layers.", "model.language_model.layers.", "layers."):
            idxs = sorted({int(k[len(pref):].split(".", 1)[0]) for k in ks if k.startswith(pref)})
            if idxs:
                return pref, max(idxs) + 1
        raise RuntimeError(f"Could not detect Qwen2.5-VL layer prefix in {ks[:10]}")

    @staticmethod
    def _read_scaled_linear(reader: NVMeShardWindowReader, x: mx.array, prefix: str) -> mx.array:
        w_key = f"{prefix}.weight"
        meta = reader.tensor_meta(w_key)
        w = reader.get(w_key)
        if meta["dtype"] == "F8_E4M3":
            s_key = f"{prefix}.scale_weight"
            if reader.has(s_key):
                w = (w.astype(mx.float32) * reader.get(s_key).astype(mx.float32)).astype(x.dtype)
            else:
                w = w.astype(x.dtype)
        elif w.dtype != x.dtype:
            w = w.astype(x.dtype)
        y = x @ w.T
        if reader.has(f"{prefix}.bias"):
            y = y + reader.get(f"{prefix}.bias").astype(y.dtype)
        return y

    def encode_tokens(self, token_ids: list[int], slice_start: int = 0) -> mx.array:
        seq_len = len(token_ids)
        with NVMeShardWindowReader(self.weights_path, nocache=self.nocache) as reader:
            layer_pref, num_layers = self._detect_layout(reader)
            # Determine embedding key
            emb_key = None
            for cand in (
                layer_pref.replace("layers.", "embed_tokens.weight"),
                "model.embed_tokens.weight",
                "embed_tokens.weight",
            ):
                if reader.has(cand):
                    emb_key = cand
                    break
            if emb_key is None:
                raise RuntimeError("Missing embed_tokens.weight in Qwen2.5-VL checkpoint")

            # ComfyUI layer_idx=-3 on 28 layers means hidden_states[-3]:
            # hidden_states has length 29 (index 0 = input embeds, 1..28 = after layer 0..27).
            # So index -3 = index 26 = output AFTER layer 25 (26 layers executed: 0..25)!
            stop_after_layer = (num_layers + 1 + self.target_layer_idx) - 1
            stop_after_layer = max(0, min(num_layers - 1, stop_after_layer))

            # Infer head dims from layer 0 shapes
            q_shape = reader.tensor_meta(f"{layer_pref}0.self_attn.q_proj.weight")["shape"]
            k_shape = reader.tensor_meta(f"{layer_pref}0.self_attn.k_proj.weight")["shape"]
            hidden = int(q_shape[1])
            head_dim = 128
            n_heads = int(q_shape[0]) // head_dim
            n_kv_heads = int(k_shape[0]) // head_dim
            scale = head_dim ** -0.5

            # Precompute 1D RoPE frequencies in FP64 -> FP32
            pos = np.arange(seq_len, dtype=np.float64)[:, None]
            inv_freq = 1.0 / (self.rope_theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim))
            angles = pos * inv_freq[None, :]
            cos_f = mx.array(np.cos(angles).astype(np.float32))
            sin_f = mx.array(np.sin(angles).astype(np.float32))

            # Causal attention mask [1, 1, L, L]
            causal_mask = nn.MultiHeadAttention.create_additive_causal_mask(seq_len).astype(mx.bfloat16)

            x = reader.get_rows(emb_key, token_ids).astype(mx.bfloat16)[None, :, :]
            mx.eval(x)

            for i in range(stop_after_layer + 1):
                p = f"{layer_pref}{i}"
                norm1_w = reader.get(f"{p}.input_layernorm.weight").astype(x.dtype)
                xn = mx.fast.rms_norm(x, norm1_w, 1e-6)

                q = self._read_scaled_linear(reader, xn, f"{p}.self_attn.q_proj").reshape(1, seq_len, n_heads, head_dim).transpose(0, 2, 1, 3)
                k = self._read_scaled_linear(reader, xn, f"{p}.self_attn.k_proj").reshape(1, seq_len, n_kv_heads, head_dim).transpose(0, 2, 1, 3)
                v = self._read_scaled_linear(reader, xn, f"{p}.self_attn.v_proj").reshape(1, seq_len, n_kv_heads, head_dim).transpose(0, 2, 1, 3)

                q = _apply_1d_rope(q, cos_f, sin_f)
                k = _apply_1d_rope(k, cos_f, sin_f)
                attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=causal_mask)
                ao = attn.transpose(0, 2, 1, 3).reshape(1, seq_len, hidden)
                x = x + self._read_scaled_linear(reader, ao, f"{p}.self_attn.o_proj")

                norm2_w = reader.get(f"{p}.post_attention_layernorm.weight").astype(x.dtype)
                xn2 = mx.fast.rms_norm(x, norm2_w, 1e-6)
                gate = nn.silu(self._read_scaled_linear(reader, xn2, f"{p}.mlp.gate_proj"))
                up = self._read_scaled_linear(reader, xn2, f"{p}.mlp.up_proj")
                x = x + self._read_scaled_linear(reader, gate * up, f"{p}.mlp.down_proj")

                if (i + 1) % self.window_layers == 0 or i == stop_after_layer:
                    mx.eval(x)
                    for j in range(max(0, i - self.window_layers + 1), i + 1):
                        reader.drop_prefix(f"{layer_pref}{j}.")
                    mx.clear_cache()

            out = x[:, slice_start:, :]
            mx.eval(out)
        gc.collect()
        mx.clear_cache()
        return out

    def __call__(self, prompt: str, *, use_cache: bool = True) -> mx.array:
        key = prompt if prompt else " "
        if use_cache and key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]

        formatted = prompt if prompt.startswith("<|im_start|>") else HUNYUAN15_SYSTEM_TEMPLATE.format(key)
        ids: list[int] = list(self.tokenizer.encode(formatted, add_special_tokens=False))
        # Match ComfyUI QwenImageTEModel template cropping: drop up to 2nd `<|im_start|>user\n` (151644, 872, 198)
        template_end = 0
        im_starts = 0
        for idx, tok in enumerate(ids):
            if tok == 151644 and im_starts < 2:
                template_end = idx
                im_starts += 1
        if len(ids) > template_end + 3 and ids[template_end + 1] == 872 and ids[template_end + 2] == 198:
            template_end += 3

        emb = self.encode_tokens(ids, slice_start=template_end)
        if use_cache:
            self._cache[key] = emb
            while len(self._cache) > self.max_cache:
                self._cache.popitem(last=False)
        return emb


def _extract_byt5_quoted_text(prompt: str) -> str | None:
    """Match ComfyUI HunyuanImageTokenizer quoted glyph extraction."""
    matches: list[str] = []
    for pat in (r'"(.*?)"', r"‘(.*?)’", r"“(.*?)”"):
        matches.extend(re.findall(pat, prompt))
    if not matches:
        return None
    return "".join(f'Text "{m}". ' for m in matches)


class FlashByT5SmallEncoder:
    """Zero-swap streaming ByT5-Small GlyphXL encoder (runs ONLY when prompt contains quoted text)."""

    def __init__(self, weights_path: Path, *, nocache: bool = True) -> None:
        self.weights_path = Path(weights_path)
        self.nocache = bool(nocache)

    @staticmethod
    def _t5_rel_bucket(rel_pos: mx.array, num_buckets: int = 32, max_dist: int = 128) -> mx.array:
        half_b = num_buckets // 2
        rel_buckets = (rel_pos > 0).astype(mx.int32) * half_b
        rel_pos = mx.abs(rel_pos)
        max_exact = half_b // 2
        is_small = rel_pos < max_exact
        rp_f = mx.maximum(rel_pos.astype(mx.float32), mx.array(1.0, dtype=mx.float32))
        rp_large = max_exact + (
            mx.log(rp_f / max_exact) / math.log(max_dist / max_exact) * (half_b - max_exact)
        ).astype(mx.int32)
        rp_large = mx.minimum(rp_large, mx.full(rp_large.shape, half_b - 1, dtype=mx.int32))
        return rel_buckets + mx.where(is_small, rel_pos.astype(mx.int32), rp_large)

    def encode_prompt_quotes(self, prompt: str) -> mx.array | None:
        glyph_str = _extract_byt5_quoted_text(prompt)
        if not glyph_str or not self.weights_path.is_file():
            return None
        # ByT5 byte tokenization: UTF-8 bytes + 3 offset, terminated by EOS=1
        token_ids = [b + 3 for b in glyph_str.encode("utf-8")] + [1]
        seq_len = len(token_ids)

        with NVMeShardWindowReader(self.weights_path, nocache=self.nocache) as reader:
            emb_key = "shared.weight" if reader.has("shared.weight") else "encoder.embed_tokens.weight"
            x = reader.get_rows(emb_key, token_ids).astype(mx.bfloat16)[None, :, :]
            # Detect layer count and heads from layer 0
            num_layers = len({int(k.split(".")[2]) for k in reader.keys() if k.startswith("encoder.block.")})
            q_shape = reader.tensor_meta("encoder.block.0.layer.0.SelfAttention.q.weight")["shape"]
            dim = int(q_shape[1])
            dim_attn = int(q_shape[0])
            pos_key = "encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight"
            pos_w = reader.get(pos_key).astype(mx.float32)  # [32, n_heads]
            n_heads = int(pos_w.shape[1])
            head_dim = dim_attn // n_heads

            pos_k = mx.arange(seq_len)[None, :]
            pos_q = mx.arange(seq_len)[:, None]
            buckets = self._t5_rel_bucket(pos_k - pos_q, num_buckets=int(pos_w.shape[0]))
            pos_bias = mx.take(pos_w, buckets, axis=0).transpose(2, 0, 1)[None, :, :, :]
            mx.eval(x, pos_bias)

            for i in range(num_layers):
                p0 = f"encoder.block.{i}.layer.0"
                p1 = f"encoder.block.{i}.layer.1"
                xn = mx.fast.rms_norm(x, reader.get(f"{p0}.layer_norm.weight").astype(x.dtype), 1e-6)
                q = (xn @ reader.get(f"{p0}.SelfAttention.q.weight").astype(x.dtype).T).reshape(1, seq_len, n_heads, head_dim).transpose(0, 2, 1, 3)
                k = (xn @ reader.get(f"{p0}.SelfAttention.k.weight").astype(x.dtype).T).reshape(1, seq_len, n_heads, head_dim).transpose(0, 2, 1, 3)
                v = (xn @ reader.get(f"{p0}.SelfAttention.v.weight").astype(x.dtype).T).reshape(1, seq_len, n_heads, head_dim).transpose(0, 2, 1, 3)
                attn = (q.astype(mx.float32) @ k.astype(mx.float32).transpose(0, 1, 3, 2)) + pos_bias
                attn = mx.softmax(attn, axis=-1).astype(v.dtype)
                ao = (attn @ v).transpose(0, 2, 1, 3).reshape(1, seq_len, dim_attn)
                x = x + (ao @ reader.get(f"{p0}.SelfAttention.o.weight").astype(x.dtype).T)

                xn2 = mx.fast.rms_norm(x, reader.get(f"{p1}.layer_norm.weight").astype(x.dtype), 1e-6)
                wi0 = xn2 @ reader.get(f"{p1}.DenseReluDense.wi_0.weight").astype(x.dtype).T
                wi1 = xn2 @ reader.get(f"{p1}.DenseReluDense.wi_1.weight").astype(x.dtype).T
                h = nn.gelu_approx(wi0) * wi1
                x = x + (h @ reader.get(f"{p1}.DenseReluDense.wo.weight").astype(x.dtype).T)
                if (i + 1) % 4 == 0 or i == num_layers - 1:
                    mx.eval(x)
                    for j in range(max(0, i - 3), i + 1):
                        reader.drop_prefix(f"encoder.block.{j}.")

            out = mx.fast.rms_norm(x, reader.get("encoder.final_layer_norm.weight").astype(x.dtype), 1e-6)
            mx.eval(out)
        gc.collect()
        mx.clear_cache()
        return out


# ---------------------------------------------------------------------------
# 4. Native MLX + Heterogeneous GPU/ANE HunyuanVideo-1.5 Dual-Stream DiT
# ---------------------------------------------------------------------------


def _hy_timestep_embedding(t: mx.array, dim: int = 256, max_period: float = 10000.0, time_factor: float = 1.0) -> mx.array:
    t_s = t.astype(mx.float32) * time_factor
    half = dim // 2
    freqs = mx.exp(-math.log(max_period) * mx.arange(0, half, dtype=mx.float32) / half)
    args = t_s[:, None] * freqs[None, :]
    return mx.concatenate([mx.cos(args), mx.sin(args)], axis=-1)


def _hy_rope_1d(pos: np.ndarray, dim: int, theta: float) -> tuple[np.ndarray, np.ndarray]:
    """Exact ComfyUI `flux/math.py:rope()` frequency cos/sin arrays in float64 -> float32."""
    scale = np.linspace(0.0, (dim - 2) / dim, num=dim // 2, dtype=np.float64)
    omega = 1.0 / (theta ** scale)
    ang = pos.astype(np.float64)[..., None] * omega[None, :]
    return np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)


def precompute_hy15_3d_rope(
    n_txt: int,
    t_lat: int,
    h_lat: int,
    w_lat: int,
    *,
    axes_dim: tuple[int, int, int] = (16, 56, 56),
    theta: float = 256.0,
) -> tuple[mx.array, mx.array]:
    """Precompute exact 3D RoPE `(cos, sin)` of shape `[1, 1, n_txt + T*H*W, 64]` for `[txt, img]`."""
    n_img = t_lat * h_lat * w_lat
    tot = n_txt + n_img
    ids = np.zeros((tot, 3), dtype=np.float64)
    grid_t, grid_h, grid_w = np.meshgrid(
        np.arange(t_lat, dtype=np.float64),
        np.arange(h_lat, dtype=np.float64),
        np.arange(w_lat, dtype=np.float64),
        indexing="ij",
    )
    ids[n_txt:, 0] = grid_t.ravel()
    ids[n_txt:, 1] = grid_h.ravel()
    ids[n_txt:, 2] = grid_w.ravel()

    cos_parts, sin_parts = [], []
    for axis in range(3):
        c, s = _hy_rope_1d(ids[:, axis], axes_dim[axis], theta)
        cos_parts.append(c)
        sin_parts.append(s)
    cos_all = mx.array(np.concatenate(cos_parts, axis=-1)[None, None, :, :])  # [1, 1, L, 64]
    sin_all = mx.array(np.concatenate(sin_parts, axis=-1)[None, None, :, :])  # [1, 1, L, 64]
    return cos_all, sin_all


def _apply_interleaved_rope(x: mx.array, cos_f: mx.array, sin_f: mx.array) -> mx.array:
    """Apply ComfyUI/Flux pairwise interleaved 2x2 rotation `[[c,-s],[s,c]]` to `[B, H, L, D]`."""
    orig_dtype = x.dtype
    xf = x.astype(mx.float32)
    x0 = xf[..., 0::2]
    x1 = xf[..., 1::2]
    out0 = cos_f * x0 - sin_f * x1
    out1 = sin_f * x0 + cos_f * x1
    out = mx.stack([out0, out1], axis=-1).reshape(x.shape)
    return out.astype(orig_dtype)


def _layer_norm_no_affine(x: mx.array, eps: float = 1e-6) -> mx.array:
    return mx.fast.layer_norm(x.astype(mx.float32), None, None, eps).astype(x.dtype)


class _HyTokenRefinerBlock(nn.Module):
    def __init__(self, loader: Hunyuan15WeightLoader, prefix: str, num_heads: int, dtype: mx.Dtype) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.ada_lin = loader.make_linear(f"{prefix}.adaLN_modulation.1", dtype=dtype)
        self.norm1_w, self.norm1_b = loader.get_merged_weight_and_bias(f"{prefix}.norm1", dtype=dtype)
        self.qkv = loader.make_linear(f"{prefix}.self_attn_qkv", dtype=dtype)
        self.proj = loader.make_linear(f"{prefix}.self_attn_proj", dtype=dtype)
        self.norm2_w, self.norm2_b = loader.get_merged_weight_and_bias(f"{prefix}.norm2", dtype=dtype)
        self.fc1 = loader.make_linear(f"{prefix}.mlp.fc1", dtype=dtype)
        self.fc2 = loader.make_linear(f"{prefix}.mlp.fc2", dtype=dtype)

    def __call__(self, x: mx.array, c: mx.array) -> mx.array:
        b, s, d = x.shape
        hd = d // self.num_heads
        mod = self.ada_lin(nn.silu(c))
        mod1, mod2 = mx.split(mod, 2, axis=-1)
        nx = mx.fast.layer_norm(x, self.norm1_w, self.norm1_b, 1e-6)
        qkv = self.qkv(nx).reshape(b, s, 3, self.num_heads, hd)
        q = qkv[:, :, 0].transpose(0, 2, 1, 3)
        k = qkv[:, :, 1].transpose(0, 2, 1, 3)
        v = qkv[:, :, 2].transpose(0, 2, 1, 3)
        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=hd ** -0.5)
        attn = attn.transpose(0, 2, 1, 3).reshape(b, s, d)
        x = x + self.proj(attn) * mod1[:, None, :]
        nx2 = mx.fast.layer_norm(x, self.norm2_w, self.norm2_b, 1e-6)
        x = x + self.fc2(nn.silu(self.fc1(nx2))) * mod2[:, None, :]
        return x


class _HyDoubleStreamBlock(nn.Module):
    """HunyuanVideo-1.5 Dual-Stream Block with Zero-Duplicate GPU+ANE `img_mlp` and optional `img_attn_qkv`."""

    def __init__(
        self,
        loader: Hunyuan15WeightLoader,
        layer_idx: int,
        *,
        num_heads: int = 16,
        hidden_size: int = 2048,
        dtype: mx.Dtype = mx.bfloat16,
        quant_bits: int | None = None,
        policy: VideoHetPolicy | None = None,
        pool_mgr: VideoHetBlockPool | None = None,
        attn_mode: SparseAttnMode = "full",
        sparse_block_size: int = 512,
        sparse_top_k: int = 4,
    ) -> None:
        super().__init__()
        p = f"double_blocks.{layer_idx}"
        self.layer_idx = layer_idx
        self.num_heads = num_heads
        self.hidden_size = hidden_size
        self.head_dim = hidden_size // num_heads
        self.scale = self.head_dim ** -0.5
        self.attn_mode: SparseAttnMode = attn_mode
        self.sparse_block_size = int(sparse_block_size)
        self.sparse_top_k = int(sparse_top_k)

        self.img_mod = loader.make_linear(f"{p}.img_mod.linear", dtype=dtype, quant_bits=quant_bits)
        self.txt_mod = loader.make_linear(f"{p}.txt_mod.linear", dtype=dtype, quant_bits=quant_bits)

        self.img_q_norm, _ = loader.get_merged_weight_and_bias(f"{p}.img_attn_q_norm", dtype=dtype)
        self.img_k_norm, _ = loader.get_merged_weight_and_bias(f"{p}.img_attn_k_norm", dtype=dtype)
        self.txt_q_norm, _ = loader.get_merged_weight_and_bias(f"{p}.txt_attn_q_norm", dtype=dtype)
        self.txt_k_norm, _ = loader.get_merged_weight_and_bias(f"{p}.txt_attn_k_norm", dtype=dtype)

        self.img_attn_proj = loader.make_linear(f"{p}.img_attn_proj", dtype=dtype, quant_bits=quant_bits)
        self.txt_attn_qkv = loader.make_linear(f"{p}.txt_attn_qkv", dtype=dtype, quant_bits=quant_bits)
        self.txt_attn_proj = loader.make_linear(f"{p}.txt_attn_proj", dtype=dtype, quant_bits=quant_bits)
        self.txt_fc1 = loader.make_linear(f"{p}.txt_mlp.fc1", dtype=dtype, quant_bits=quant_bits)
        self.txt_fc2 = loader.make_linear(f"{p}.txt_mlp.fc2", dtype=dtype, quant_bits=quant_bits)

        # Zero-duplicate GPU+ANE `img_attn_qkv`
        if pool_mgr is not None and pool_mgr.qkv_pool is not None and policy is not None and policy.c_ane_qkv > 0:
            gpu_qkv = loader.make_linear(
                f"{p}.img_attn_qkv",
                dtype=dtype,
                quant_bits=quant_bits,
                row_slice=(0, policy.c_gpu_qkv),
            )
            self.img_attn_qkv_gpu = gpu_qkv
            self._het_qkv: HeadShardedVideoQKV | None = HeadShardedVideoQKV(
                gpu_qkv=gpu_qkv,
                ane_pool=pool_mgr.qkv_pool,
                layer_idx=layer_idx,
                tile_size=policy.tile_size,
            )
        else:
            self.img_attn_qkv_gpu = loader.make_linear(f"{p}.img_attn_qkv", dtype=dtype, quant_bits=quant_bits)
            self._het_qkv = None

        # Zero-duplicate GPU+ANE `img_mlp` (fc1 -> GELU-tanh -> fc2)
        if pool_mgr is not None and pool_mgr.ffn_pool is not None and policy is not None and policy.c_ane_ffn > 0:
            gpu_fc1 = loader.make_linear(
                f"{p}.img_mlp.fc1",
                dtype=dtype,
                quant_bits=quant_bits,
                row_slice=(0, policy.c_gpu_ffn),
            )
            gpu_fc2 = loader.make_linear(
                f"{p}.img_mlp.fc2",
                dtype=dtype,
                quant_bits=quant_bits,
                col_slice=(0, policy.c_gpu_ffn),
                keep_bias=True,
            )
            self.img_fc1_gpu = gpu_fc1
            self.img_fc2_gpu = gpu_fc2
            self._het_ffn: ChannelShardedVideoFFN | None = ChannelShardedVideoFFN(
                ffn_type="gelu_tanh",
                gpu_up=gpu_fc1,
                gpu_down=gpu_fc2,
                ane_pool=pool_mgr.ffn_pool,
                layer_idx=layer_idx,
                tile_size=policy.tile_size,
                output_scale=HUNYUAN_VIDEO_15_SPEC.ffn_headroom,
            )
        else:
            self.img_fc1_gpu = loader.make_linear(f"{p}.img_mlp.fc1", dtype=dtype, quant_bits=quant_bits)
            self.img_fc2_gpu = loader.make_linear(f"{p}.img_mlp.fc2", dtype=dtype, quant_bits=quant_bits)
            self._het_ffn = None

    def __call__(
        self,
        img: mx.array,
        txt: mx.array,
        vec: mx.array,
        cos_f: mx.array,
        sin_f: mx.array,
    ) -> tuple[mx.array, mx.array]:
        b = int(img.shape[0])
        n_img = int(img.shape[1])
        n_txt = int(txt.shape[1])
        h, d = self.num_heads, self.head_dim

        vec_silu = nn.silu(vec[:, None, :])
        im_sh1, im_sc1, im_g1, im_sh2, im_sc2, im_g2 = mx.split(self.img_mod(vec_silu), 6, axis=-1)
        tx_sh1, tx_sc1, tx_g1, tx_sh2, tx_sc2, tx_g2 = mx.split(self.txt_mod(vec_silu), 6, axis=-1)

        # Image QKV (GPU + ANE heterogeneous when enabled!)
        img_mod1 = _layer_norm_no_affine(img) * (1.0 + im_sc1) + im_sh1
        img_qkv = self._het_qkv(img_mod1, slide_after=True) if self._het_qkv is not None else self.img_attn_qkv_gpu(img_mod1)
        img_qkv = img_qkv.reshape(b, n_img, 3, h, d)
        img_q = mx.fast.rms_norm(img_qkv[:, :, 0].transpose(0, 2, 1, 3), self.img_q_norm, 1e-6)
        img_k = mx.fast.rms_norm(img_qkv[:, :, 1].transpose(0, 2, 1, 3), self.img_k_norm, 1e-6)
        img_v = img_qkv[:, :, 2].transpose(0, 2, 1, 3)

        # Text QKV (small sequence on GPU)
        txt_mod1 = _layer_norm_no_affine(txt) * (1.0 + tx_sc1) + tx_sh1
        txt_qkv = self.txt_attn_qkv(txt_mod1).reshape(b, n_txt, 3, h, d)
        txt_q = mx.fast.rms_norm(txt_qkv[:, :, 0].transpose(0, 2, 1, 3), self.txt_q_norm, 1e-6)
        txt_k = mx.fast.rms_norm(txt_qkv[:, :, 1].transpose(0, 2, 1, 3), self.txt_k_norm, 1e-6)
        txt_v = txt_qkv[:, :, 2].transpose(0, 2, 1, 3)

        # Joint [txt, img] + 3D RoPE + Flash/Sparse SDPA
        q = _apply_interleaved_rope(mx.concatenate([txt_q, img_q], axis=2), cos_f, sin_f)
        k = _apply_interleaved_rope(mx.concatenate([txt_k, img_k], axis=2), cos_f, sin_f)
        v = mx.concatenate([txt_v, img_v], axis=2)

        if self.attn_mode == "full":
            attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
        else:
            # SSTA-style sparse attention: ALWAYS pin all `n_txt` prompt tokens + frame-0 anchor + local window!
            attn = video_sdpa(
                q, k, v,
                scale=self.scale,
                mode=self.attn_mode,
                block_size=self.sparse_block_size,
                top_k_blocks=self.sparse_top_k,
                always_attend_prefix=n_txt,
            )

        attn = attn.transpose(0, 2, 1, 3).reshape(b, n_txt + n_img, self.hidden_size)
        txt_attn = attn[:, :n_txt, :]
        img_attn = attn[:, n_txt:, :]

        # Image residual + Zero-Duplicate GPU+ANE FFN
        img = img + self.img_attn_proj(img_attn) * im_g1
        img_mod2 = _layer_norm_no_affine(img) * (1.0 + im_sc2) + im_sh2
        if self._het_ffn is not None:
            img_mlp_out = self._het_ffn(img_mod2, slide_after=True)
        else:
            img_mlp_out = self.img_fc2_gpu(nn.gelu_approx(self.img_fc1_gpu(img_mod2)))
        img = img + img_mlp_out * im_g2

        # Text residual + FFN
        txt = txt + self.txt_attn_proj(txt_attn) * tx_g1
        txt_mod2 = _layer_norm_no_affine(txt) * (1.0 + tx_sc2) + tx_sh2
        txt = txt + self.txt_fc2(nn.gelu_approx(self.txt_fc1(txt_mod2))) * tx_g2
        return img, txt


class Hunyuan15HetDiT(nn.Module):
    """Complete 54-Block Dual-Stream HunyuanVideo-1.5 DiT with Zero-Duplicate GPU+ANE Acceleration."""

    def __init__(
        self,
        loader: Hunyuan15WeightLoader,
        *,
        dtype: mx.Dtype = mx.bfloat16,
        quant_bits: int | None = None,
        policy: VideoHetPolicy | None = None,
        pool_mgr: VideoHetBlockPool | None = None,
        attn_mode: SparseAttnMode = "full",
        sparse_block_size: int = 512,
        sparse_top_k: int = 4,
    ) -> None:
        super().__init__()
        self.dtype = dtype
        self.hidden_size = 2048
        self.num_heads = 16
        self.in_channels = 65
        self.out_channels = 32

        # img_in: [2048, 65, 1, 1, 1] -> linear [65 -> 2048]
        w_in, b_in = loader.get_merged_weight_and_bias("img_in.proj", dtype=dtype)
        self.img_in = nn.Linear(self.in_channels, self.hidden_size, bias=(b_in is not None))
        self.img_in.weight = w_in.reshape(self.hidden_size, self.in_channels)
        if b_in is not None:
            self.img_in.bias = b_in

        # time_in
        self.time_fc0 = loader.make_linear("time_in.mlp.0", dtype=dtype)
        self.time_fc2 = loader.make_linear("time_in.mlp.2", dtype=dtype)

        # txt_in (TokenRefiner)
        self.txt_input_emb = loader.make_linear("txt_in.input_embedder", dtype=dtype)
        self.txt_t_fc0 = loader.make_linear("txt_in.t_embedder.mlp.0", dtype=dtype)
        self.txt_t_fc2 = loader.make_linear("txt_in.t_embedder.mlp.2", dtype=dtype)
        self.txt_c_fc1 = loader.make_linear("txt_in.c_embedder.linear_1", dtype=dtype)
        self.txt_c_fc2 = loader.make_linear("txt_in.c_embedder.linear_2", dtype=dtype)
        self.txt_refiner_blocks = [
            _HyTokenRefinerBlock(loader, f"txt_in.individual_token_refiner.blocks.{j}", self.num_heads, dtype)
            for j in range(2)
        ]

        # cond_type_embedding [3, 2048]
        self.cond_type_embedding, _ = loader.get_merged_weight_and_bias("cond_type_embedding", dtype=dtype)

        # byt5_in (ByT5Mapper: LayerNorm(1472) -> fc1(2048) -> GELU -> fc2(2048) -> GELU -> fc3(2048))
        self.byt5_ln_w, self.byt5_ln_b = loader.get_merged_weight_and_bias("byt5_in.layernorm", dtype=dtype)
        self.byt5_fc1 = loader.make_linear("byt5_in.fc1", dtype=dtype)
        self.byt5_fc2 = loader.make_linear("byt5_in.fc2", dtype=dtype)
        self.byt5_fc3 = loader.make_linear("byt5_in.fc3", dtype=dtype)

        # 54 Double-Stream Blocks
        self.double_blocks = [
            _HyDoubleStreamBlock(
                loader,
                i,
                num_heads=self.num_heads,
                hidden_size=self.hidden_size,
                dtype=dtype,
                quant_bits=quant_bits,
                policy=policy,
                pool_mgr=pool_mgr,
                attn_mode=attn_mode,
                sparse_block_size=sparse_block_size,
                sparse_top_k=sparse_top_k,
            )
            for i in range(HUNYUAN_VIDEO_15_SPEC.num_layers)
        ]

        # final_layer (LastLayer)
        self.final_ada = loader.make_linear("final_layer.adaLN_modulation.1", dtype=dtype)
        self.final_linear = loader.make_linear("final_layer.linear", dtype=dtype)

    def __call__(
        self,
        latents_32ch: mx.array,
        timestep_1000: mx.array,
        txt_emb: mx.array,
        *,
        txt_byt5: mx.array | None = None,
        rope_cos_sin: tuple[mx.array, mx.array] | None = None,
    ) -> mx.array:
        """Forward pass: `[B, 32, T, H, W]` noisy latent -> `[B, 32, T, H, W]` velocity prediction."""
        b, c, t_lat, h_lat, w_lat = latents_32ch.shape
        # Pad T2V conditioning: [32 noisy, 32 zero cond, 1 zero mask] -> 65 channels
        zeros_cond = mx.zeros((b, 33, t_lat, h_lat, w_lat), dtype=self.dtype)
        x65 = mx.concatenate([latents_32ch.astype(self.dtype), zeros_cond], axis=1)
        x_seq = x65.transpose(0, 2, 3, 4, 1).reshape(b, t_lat * h_lat * w_lat, 65)
        img = self.img_in(x_seq)

        # Timestep embedding (`time_factor=1.0` since `timestep_1000` is in [0, 1000])
        t_emb = _hy_timestep_embedding(timestep_1000, dim=256, time_factor=1.0).astype(self.dtype)
        vec = self.time_fc2(nn.silu(self.time_fc0(t_emb)))

        # TokenRefiner on Qwen2.5-VL hidden states
        txt_in = txt_emb.astype(self.dtype)
        c_mean = mx.mean(txt_in.astype(mx.float32), axis=1).astype(self.dtype)
        c_txt = self.txt_t_fc2(nn.silu(self.txt_t_fc0(t_emb))) + self.txt_c_fc2(nn.silu(self.txt_c_fc1(c_mean)))
        txt = self.txt_input_emb(txt_in)
        for blk in self.txt_refiner_blocks:
            txt = blk(txt, c_txt)
        txt = txt + self.cond_type_embedding[0][None, None, :]

        # Optional ByT5 glyph tokens prepended before Qwen text tokens (exact HunyuanVideo-1.5 order)
        if txt_byt5 is not None:
            bt = mx.fast.layer_norm(txt_byt5.astype(self.dtype), self.byt5_ln_w, self.byt5_ln_b, 1e-5)
            bt = self.byt5_fc3(nn.gelu(self.byt5_fc2(nn.gelu(self.byt5_fc1(bt)))))
            bt = bt + self.cond_type_embedding[1][None, None, :]
            txt = mx.concatenate([bt, txt], axis=1)

        if rope_cos_sin is None:
            cos_f, sin_f = precompute_hy15_3d_rope(int(txt.shape[1]), t_lat, h_lat, w_lat)
        else:
            cos_f, sin_f = rope_cos_sin

        for blk in self.double_blocks:
            img, txt = blk(img, txt, vec, cos_f, sin_f)

        # Final LastLayer modulation & projection
        sh, sc = mx.split(self.final_ada(nn.silu(vec[:, None, :])), 2, axis=-1)
        img = _layer_norm_no_affine(img) * (1.0 + sc) + sh
        out = self.final_linear(img)  # [B, T*H*W, 32]
        return out.reshape(b, t_lat, h_lat, w_lat, 32).transpose(0, 4, 1, 2, 3).astype(mx.float32)


# ---------------------------------------------------------------------------
# 5. Native MLX 32-Channel Causal 3D HunyuanVideo-1.5 VAE Decoder
# ---------------------------------------------------------------------------


def _replicate_pad_nthwc(x: mx.array, pad_t_left: int, pad_hw: int = 1) -> mx.array:
    """Replicate-pad 5D `[B, T, H, W, C]` tensor on temporal-left and spatial sides."""
    if pad_t_left > 0:
        t0 = mx.repeat(x[:, :1, :, :, :], pad_t_left, axis=1)
        x = mx.concatenate([t0, x], axis=1)
    if pad_hw > 0:
        h0 = mx.repeat(x[:, :, :1, :, :], pad_hw, axis=2)
        h1 = mx.repeat(x[:, :, -1:, :, :], pad_hw, axis=2)
        x = mx.concatenate([h0, x, h1], axis=2)
        w0 = mx.repeat(x[:, :, :, :1, :], pad_hw, axis=3)
        w1 = mx.repeat(x[:, :, :, -1:, :], pad_hw, axis=3)
        x = mx.concatenate([w0, x, w1], axis=3)
    return x


class _HyCarriedConv3d(nn.Module):
    """Causal 3x3x3 Conv3d in MLX `[B, T, H, W, C]` layout matching ComfyUI `CarriedConv3d`."""

    def __init__(self, weight_oithw: mx.array, bias: mx.array | None = None) -> None:
        super().__init__()
        # PyTorch [C_out, C_in, kT, kH, kW] -> MLX [C_out, kT, kH, kW, C_in]
        w_mlx = mx.contiguous(weight_oithw.transpose(0, 2, 3, 4, 1))
        self.k_t = int(w_mlx.shape[1])
        self.k_hw = int(w_mlx.shape[2])
        # Pre-split contiguous 2D temporal taps [C_out, kH, kW, C_in] for fast zero-bloat Metal conv2d
        self.w_taps = [mx.contiguous(w_mlx[:, d, :, :, :]) for d in range(self.k_t)]
        self.bias = bias

    def __call__(
        self,
        x: mx.array,
        carry_in: list[mx.array] | None = None,
        carry_out: list[mx.array] | None = None,
    ) -> mx.array:
        b, t, h, w_sp, c_in = x.shape
        if self.k_t == 1 and self.k_hw == 1:
            y = mx.conv2d(x.reshape(b * t, h, w_sp, c_in), self.w_taps[0], stride=1, padding=0)
            y = y.reshape(b, t, int(y.shape[1]), int(y.shape[2]), -1)
            return y + self.bias if self.bias is not None else y

        pad_hw = self.k_hw // 2
        if carry_in is None:
            xp = _replicate_pad_nthwc(x, pad_t_left=self.k_t - 1, pad_hw=pad_hw)
        else:
            prev = carry_in.pop(0)
            need = max(0, (self.k_t - 1) - int(prev.shape[1]))
            xp = _replicate_pad_nthwc(x, pad_t_left=need, pad_hw=pad_hw)
            # prev already has spatial padding applied (matching ComfyUI `conv_carry_causal_3d`)
            xp = mx.concatenate([prev, xp], axis=1)

        if carry_out is not None:
            # Materialize a detached contiguous copy of ONLY the trailing (k_t-1) frames so `xp` frees immediately!
            c_buf = mx.contiguous(xp[:, -(self.k_t - 1) :, :, :, :])
            mx.eval(c_buf)
            carry_out.append(c_buf)

        # Decompose 3D conv into k_t batched 2D convs (avoids MLX conv3d's 23 GB 3D im2col scratch -> 15x faster!)
        t_out = int(xp.shape[1]) - self.k_t + 1
        hp, wp = int(xp.shape[2]), int(xp.shape[3])
        acc = None
        for d in range(self.k_t):
            fr = xp[:, d : d + t_out].reshape(b * t_out, hp, wp, c_in)
            yd = mx.conv2d(fr, self.w_taps[d], stride=1, padding=0)
            acc = yd if acc is None else (acc + yd)
        del xp
        assert acc is not None
        if self.bias is not None:
            acc = acc + self.bias
        out = acc.reshape(b, t_out, int(acc.shape[1]), int(acc.shape[2]), -1)
        mx.eval(out)
        return out


class _HyVaeRMSNorm(nn.Module):
    """Matches ComfyUI `vae_refiner.py:RMS_norm`: `F.normalize(x, dim=C) * sqrt(C) * gamma`."""

    def __init__(self, gamma: mx.array) -> None:
        super().__init__()
        self.gamma = gamma.reshape(-1)
        self.scale = math.sqrt(int(self.gamma.shape[0]))

    def __call__(self, x: mx.array) -> mx.array:
        xf = x.astype(mx.float32)
        norm = mx.sqrt(mx.maximum(mx.sum(xf * xf, axis=-1, keepdims=True), mx.array(1e-12, dtype=mx.float32)))
        y = (xf / norm) * self.scale * self.gamma.astype(mx.float32)
        return y.astype(x.dtype)


class _HyVaeResBlock(nn.Module):
    def __init__(self, reader: NVMeShardWindowReader, prefix: str, dtype: mx.Dtype) -> None:
        super().__init__()
        self.norm1 = _HyVaeRMSNorm(reader.get(f"{prefix}.norm1.gamma", cache=False).astype(dtype))
        self.conv1 = _HyCarriedConv3d(
            reader.get(f"{prefix}.conv1.conv.weight", cache=False).astype(dtype),
            reader.get(f"{prefix}.conv1.conv.bias", cache=False).astype(dtype) if reader.has(f"{prefix}.conv1.conv.bias") else None,
        )
        self.norm2 = _HyVaeRMSNorm(reader.get(f"{prefix}.norm2.gamma", cache=False).astype(dtype))
        self.conv2 = _HyCarriedConv3d(
            reader.get(f"{prefix}.conv2.conv.weight", cache=False).astype(dtype),
            reader.get(f"{prefix}.conv2.conv.bias", cache=False).astype(dtype) if reader.has(f"{prefix}.conv2.conv.bias") else None,
        )
        if reader.has(f"{prefix}.nin_shortcut.conv.weight"):
            self.shortcut: _HyCarriedConv3d | None = _HyCarriedConv3d(
                reader.get(f"{prefix}.nin_shortcut.conv.weight", cache=False).astype(dtype),
                reader.get(f"{prefix}.nin_shortcut.conv.bias", cache=False).astype(dtype) if reader.has(f"{prefix}.nin_shortcut.conv.bias") else None,
            )
        else:
            self.shortcut = None

    def __call__(self, x: mx.array, carry_in: list[mx.array] | None, carry_out: list[mx.array] | None) -> mx.array:
        h = self.conv1(nn.silu(self.norm1(x)), carry_in, carry_out)
        h = self.conv2(nn.silu(self.norm2(h)), carry_in, carry_out)
        res = self.shortcut(x, carry_in, carry_out) if self.shortcut is not None else x
        return res + h


class _HyVaeMidAttn(nn.Module):
    def __init__(self, reader: NVMeShardWindowReader, prefix: str, dtype: mx.Dtype) -> None:
        super().__init__()
        self.norm = _HyVaeRMSNorm(reader.get(f"{prefix}.norm.gamma", cache=False).astype(dtype))
        self.q = _HyCarriedConv3d(reader.get(f"{prefix}.q.weight", cache=False).astype(dtype), reader.get(f"{prefix}.q.bias", cache=False).astype(dtype))
        self.k = _HyCarriedConv3d(reader.get(f"{prefix}.k.weight", cache=False).astype(dtype), reader.get(f"{prefix}.k.bias", cache=False).astype(dtype))
        self.v = _HyCarriedConv3d(reader.get(f"{prefix}.v.weight", cache=False).astype(dtype), reader.get(f"{prefix}.v.bias", cache=False).astype(dtype))
        self.proj = _HyCarriedConv3d(reader.get(f"{prefix}.proj_out.weight", cache=False).astype(dtype), reader.get(f"{prefix}.proj_out.bias", cache=False).astype(dtype))

    def __call__(self, x: mx.array) -> mx.array:
        b, t, h, w, c = x.shape
        xn = self.norm(x)
        q = self.q(xn).reshape(b, 1, t * h * w, c)
        k = self.k(xn).reshape(b, 1, t * h * w, c)
        v = self.v(xn).reshape(b, 1, t * h * w, c)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=c ** -0.5)
        out = out.reshape(b, t, h, w, c)
        return x + self.proj(out)


class _HyVaeUpSmpl(nn.Module):
    """Exact MLX NTHWC port of ComfyUI `vae_refiner.py:UpSmpl` (spatial 2x + optional temporal 2x)."""

    def __init__(self, reader: NVMeShardWindowReader, prefix: str, ic: int, oc: int, tus: bool, dtype: mx.Dtype) -> None:
        super().__init__()
        self.tus = bool(tus)
        fct = 8 if self.tus else 4
        self.rp = (fct * oc) // ic
        self.conv = _HyCarriedConv3d(
            reader.get(f"{prefix}.conv.conv.weight", cache=False).astype(dtype),
            reader.get(f"{prefix}.conv.conv.bias", cache=False).astype(dtype) if reader.has(f"{prefix}.conv.conv.bias") else None,
        )

    def __call__(self, x: mx.array, carry_in: list[mx.array] | None, carry_out: list[mx.array] | None) -> mx.array:
        r1 = 2 if self.tus else 1
        h = self.conv(x, carry_in, carry_out)  # [B, T, H, W, C_h]
        is_first = self.tus and (carry_in is None)

        if is_first:
            # First latent frame is NOT temporally doubled (produces 4*T_lat - 3 frames total!)
            hf = h[:, :1, :, :, :]
            b, f, ht, wd, c = hf.shape
            nc = c // 4
            # Channel layout matches PyTorch `(2, 2, nc)` -> `(nc, ht*2, wd*2)` then keep `nc//2`
            hf = hf.reshape(b, f, ht, wd, 2, 2, nc).transpose(0, 1, 2, 4, 3, 5, 6).reshape(b, f, ht * 2, wd * 2, nc)
            hf = hf[:, :, :, :, : nc // 2]
            h = h[:, 1:, :, :, :]

            xf = x[:, :1, :, :, :]
            xf = mx.repeat(xf, self.rp // 2, axis=-1)
            b, f, ht, wd, cx = xf.shape
            ncx = cx // 4
            xf = xf.reshape(b, f, ht, wd, 2, 2, ncx).transpose(0, 1, 2, 4, 3, 5, 6).reshape(b, f, ht * 2, wd * 2, ncx)
            x = x[:, 1:, :, :, :]
            if int(h.shape[1]) == 0:
                return hf + xf

        b, frms, ht, wd, c = h.shape
        nc = c // (r1 * 4)
        # PyTorch `(r1, 2, 2, nc)` in channel dim -> MLX NTHWC reshape & transpose
        h = h.reshape(b, frms, ht, wd, r1, 2, 2, nc).transpose(0, 1, 4, 2, 5, 3, 6, 7).reshape(b, frms * r1, ht * 2, wd * 2, nc)

        xr = mx.repeat(x, self.rp, axis=-1)
        b, frms, ht, wd, cx = xr.shape
        ncx = cx // (r1 * 4)
        xr = xr.reshape(b, frms, ht, wd, r1, 2, 2, ncx).transpose(0, 1, 4, 2, 5, 3, 6, 7).reshape(b, frms * r1, ht * 2, wd * 2, ncx)

        if is_first:
            return mx.concatenate([hf, h], axis=1) + mx.concatenate([xf, xr], axis=1)
        return h + xr


class Hunyuan15VAEDecoder(nn.Module):
    """32-channel 16x-spatial / 4x-temporal Causal 3D VAE Decoder with 2-frame streaming carry."""

    def __init__(self, vae_path: Path, *, dtype: mx.Dtype = mx.float16) -> None:
        super().__init__()
        self.dtype = dtype
        self.z_channels = 32
        self.block_out_channels = [1024, 1024, 512, 256, 128]  # reversed [128, 256, 512, 1024, 1024]
        depth = 4  # ffactor_spatial=16 -> 4 upsample stages
        depth_temporal = 2  # ffactor_temporal=4 -> first 2 stages upsample temporally

        with NVMeShardWindowReader(Path(vae_path), nocache=True) as r:
            self.conv_in = _HyCarriedConv3d(
                r.get("decoder.conv_in.conv.weight", cache=False).astype(dtype),
                r.get("decoder.conv_in.conv.bias", cache=False).astype(dtype),
            )
            self.mid_block_1 = _HyVaeResBlock(r, "decoder.mid.block_1", dtype)
            self.mid_attn_1 = _HyVaeMidAttn(r, "decoder.mid.attn_1", dtype)
            self.mid_block_2 = _HyVaeResBlock(r, "decoder.mid.block_2", dtype)

            self.stages: list[tuple[list[_HyVaeResBlock], _HyVaeUpSmpl | None]] = []
            ch = self.block_out_channels[0]
            for i, tgt in enumerate(self.block_out_channels):
                blks = [_HyVaeResBlock(r, f"decoder.up.{i}.block.{j}", dtype) for j in range(3)]
                ch = tgt
                up: _HyVaeUpSmpl | None = None
                if i < depth:
                    nxt = self.block_out_channels[i + 1]
                    up = _HyVaeUpSmpl(r, f"decoder.up.{i}.upsample", ch, nxt, tus=(i < depth_temporal), dtype=dtype)
                    ch = nxt
                self.stages.append((blks, up))

            self.norm_out = _HyVaeRMSNorm(r.get("decoder.norm_out.gamma", cache=False).astype(dtype))
            self.conv_out = _HyCarriedConv3d(
                r.get("decoder.conv_out.conv.weight", cache=False).astype(dtype),
                r.get("decoder.conv_out.conv.bias", cache=False).astype(dtype),
            )

    def decode(self, z_bcthw: mx.array, *, chunk_frames: int = 1) -> mx.array:
        """Decode `[B, 32, T_lat, H_lat, W_lat]` scaled latents -> `[B, 4*T_lat-3, H_lat*16, W_lat*16, 3]`."""
        z = (z_bcthw / HUNYUAN15_LATENT_SCALE_FACTOR).transpose(0, 2, 3, 4, 1).astype(self.dtype)
        # conv_in + channel-repeated residual skip (1024 // 32 = 32)
        x = self.conv_in(z) + mx.repeat(z, self.block_out_channels[0] // self.z_channels, axis=-1)
        x = self.mid_block_1(x, None, None)
        x = self.mid_attn_1(x)
        x = self.mid_block_2(x, None, None)
        mx.eval(x)

        t_total = int(x.shape[1])
        outs: list[mx.array] = []
        carry_in: list[mx.array] | None = None

        for t0 in range(0, t_total, chunk_frames):
            t1 = min(t_total, t0 + chunk_frames)
            is_last = t1 >= t_total
            carry_out: list[mx.array] | None = None if is_last else []
            x1 = x[:, t0:t1, :, :, :]
            for blks, up in self.stages:
                for blk in blks:
                    x1 = blk(x1, carry_in, carry_out)
                if up is not None:
                    x1 = up(x1, carry_in, carry_out)
            x1 = self.conv_out(nn.silu(self.norm_out(x1)), carry_in, carry_out)
            mx.eval(x1)
            outs.append(x1)
            carry_in = carry_out
            mx.clear_cache()

        return mx.clip(mx.concatenate(outs, axis=1), -1.0, 1.0)


# ---------------------------------------------------------------------------
# 6. End-to-End Zero-Swap HunyuanVideo-1.5 Generation Driver
# ---------------------------------------------------------------------------


@dataclass
class Hunyuan15GenerationResult:
    output_path: str
    width: int
    height: int
    num_frames: int
    fps: int
    steps: int
    seed: int
    shift: float
    lora_enabled: bool
    attn_mode: str
    heterogeneous: bool
    text_sec: float
    model_load_sec: float
    dit_sec: float
    dit_step_sec: float
    vae_sec: float
    total_sec: float
    peak_memory_gb: float
    swapouts_delta: int
    policy: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _resolve_qwen25_tokenizer(model_root: Path) -> Any:
    from transformers import AutoTokenizer

    for cand in (model_root / "tokenizer", model_root / "qwen25_tokenizer"):
        if (cand / "tokenizer.json").is_file() or (cand / "vocab.json").is_file():
            return AutoTokenizer.from_pretrained(str(cand))
    return AutoTokenizer.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct")


def _flow_match_sigmas(steps: int, shift: float) -> list[float]:
    """Flow-matching shifted sigma schedule from 1.0 -> 0.0 (`steps + 1` values)."""
    ts = np.linspace(1.0, 0.0, steps + 1, dtype=np.float64)
    sigmas = (shift * ts) / (1.0 + (shift - 1.0) * ts)
    return [float(s) for s in sigmas]


def generate_hunyuan15_video(
    model_root: Path | str,
    prompt: str,
    *,
    output_path: Path | str = "hunyuan15_out.mp4",
    width: int = 832,
    height: int = 480,
    num_frames: int = 49,
    fps: int = 24,
    steps: int = 4,
    shift: float = HUNYUAN15_DEFAULT_SHIFT,
    seed: int = 42,
    use_lora: bool = True,
    lora_strength: float = 1.0,
    use_het: bool = True,
    ane_cache_dir: Path | str | None = None,
    auto_export_ane: bool = True,
    policy: VideoHetPolicy | None = None,
    attn_mode: SparseAttnMode = "full",
    sparse_block_size: int = 512,
    sparse_top_k: int = 4,
    gpu_quant_bits: int | None = None,
    vae_dtype: mx.Dtype = mx.float16,
    verbose: bool = True,
) -> Hunyuan15GenerationResult:
    """Generate a T2V video with Tencent HunyuanVideo-1.5 FP8 + LightX2V 4-step LoRA (Zero-Swap)."""
    model_root = Path(model_root)
    out_path = Path(output_path)

    sf = model_root / "split_files"
    dit_path = sf / "diffusion_models" / "hunyuanvideo1.5_480p_t2v_cfg_distilled_fp8_scaled.safetensors"
    lora_path = (sf / "loras" / "hunyuanvideo1.5_t2v_480p_lightx2v_4step_lora_rank_32_bf16.safetensors") if use_lora else None
    qwen_path = sf / "text_encoders" / "qwen_2.5_vl_7b_fp8_scaled.safetensors"
    byt5_path = sf / "text_encoders" / "byt5_small_glyphxl_fp16.safetensors"
    vae_path = sf / "vae" / "hunyuanvideo15_vae_fp16.safetensors"

    if (num_frames - 1) % 4 != 0:
        raise ValueError(f"num_frames must be 4n+1 (e.g. 17, 33, 49, 81), got {num_frames}")
    height = max(16, (height // 16) * 16)
    width = max(16, (width // 16) * 16)
    t_lat = (num_frames - 1) // 4 + 1
    h_lat = height // 16
    w_lat = width // 16

    if seed < 0:
        seed = random.randint(0, 2**32 - 1)
    mx.random.seed(seed)
    np.random.seed(seed)

    mx.reset_peak_memory()
    swap_start = _vm_swapouts()
    t_total_0 = time.perf_counter()

    if verbose:
        print(
            f"[HunyuanVideo-1.5-Het] {width}x{height} {num_frames}f (lat={t_lat}x{h_lat}x{w_lat}, S={t_lat*h_lat*w_lat}) "
            f"steps={steps} shift={shift} lora={use_lora} het={use_het} attn={attn_mode} seed={seed}",
            flush=True,
        )

    # 1. Zero-Swap Streaming Text Encoding (Qwen2.5-VL-7B + optional ByT5) -> 0.00 GB residual RAM!
    t_txt_0 = time.perf_counter()
    tok = _resolve_qwen25_tokenizer(model_root)
    qwen_enc = FlashQwen25VL7BEncoder(qwen_path, tok, target_layer_idx=-3, window_layers=4, nocache=True)
    txt_emb = qwen_enc(prompt)
    byt5_enc = FlashByT5SmallEncoder(byt5_path, nocache=True)
    txt_byt5 = byt5_enc.encode_prompt_quotes(prompt)
    mx.eval(txt_emb) if txt_byt5 is None else mx.eval(txt_emb, txt_byt5)
    del qwen_enc, byt5_enc, tok
    gc.collect()
    mx.clear_cache()
    text_sec = time.perf_counter() - t_txt_0
    if verbose:
        print(f"  [1/4] FlashQwen2.5-VL (+ByT5): {text_sec:.2f}s (txt={tuple(txt_emb.shape)}, byt5={None if txt_byt5 is None else tuple(txt_byt5.shape)})", flush=True)

    # 2. Export/Open 54-Block ANE Cache & Load Zero-Duplicate DiT
    t_load_0 = time.perf_counter()
    active_policy = policy if policy is not None else select_video_het_policy(HUNYUAN_VIDEO_15_SPEC)
    if gpu_quant_bits is None and not active_policy.use_bf16_gpu:
        gpu_quant_bits = 8

    pool_mgr: VideoHetBlockPool | None = None
    if use_het:
        with Hunyuan15WeightLoader(dit_path, lora_path, lora_strength=lora_strength) as _l:
            sig = _l.lora_signature()
        cache_path = Path(ane_cache_dir) if ane_cache_dir is not None else (model_root / f"{HUNYUAN15_ANE_CACHE_SUBDIR}-{sig}")
        mf = load_video_ane_manifest(cache_path)
        if mf is None or mf.get("lora_signature") != sig or not (cache_path / "ffn_00.mlmodelc").is_dir():
            if not auto_export_ane:
                raise FileNotFoundError(f"Missing HunyuanVideo-1.5 ANE cache at {cache_path}")
            if verbose:
                print(f"  [2/4] Exporting 54-block ANE cache to {cache_path} ...", flush=True)
            cache_path, active_policy = export_hunyuan15_ane_cache(
                dit_path,
                cache_path,
                lora_path=lora_path,
                lora_strength=lora_strength,
                policy=active_policy,
                progress_cb=(
                    (lambda i, n, st: print(f"        block {i:02d}/{n} ({st})", flush=True))
                    if verbose
                    else None
                ),
            )
        elif policy is None and "policy" in mf:
            active_policy = VideoHetPolicy(**mf["policy"])
        pool_mgr = VideoHetBlockPool(
            HUNYUAN_VIDEO_15_SPEC,
            active_policy,
            cache_path,
            enable_qkv=(active_policy.c_ane_qkv > 0),
        ).open()

    with Hunyuan15WeightLoader(dit_path, lora_path, lora_strength=lora_strength, nocache=True) as loader:
        dit = Hunyuan15HetDiT(
            loader,
            dtype=mx.bfloat16,
            quant_bits=gpu_quant_bits,
            policy=active_policy if use_het else None,
            pool_mgr=pool_mgr,
            attn_mode=attn_mode,
            sparse_block_size=sparse_block_size,
            sparse_top_k=sparse_top_k,
        )
        mx.eval(dit.parameters())
    model_load_sec = time.perf_counter() - t_load_0
    if verbose:
        print(f"  [2/4] 54-block DiT load: {model_load_sec:.2f}s (het={use_het}, gpu_q={gpu_quant_bits or 'bf16'})", flush=True)

    # 3. 4-Step (or N-Step) Flow-Matching Euler Denoising
    n_txt_total = int(txt_emb.shape[1]) + (0 if txt_byt5 is None else int(txt_byt5.shape[1]))
    rope_cos_sin = precompute_hy15_3d_rope(n_txt_total, t_lat, h_lat, w_lat)
    mx.eval(*rope_cos_sin)

    sigmas = _flow_match_sigmas(steps, shift)
    latents = mx.random.normal((1, 32, t_lat, h_lat, w_lat), dtype=mx.float32)
    mx.eval(latents)

    t_dit_0 = time.perf_counter()
    try:
        for si in range(steps):
            t_step_0 = time.perf_counter()
            sigma = sigmas[si]
            sigma_next = sigmas[si + 1]
            t_arr = mx.array([sigma * 1000.0], dtype=mx.float32)
            v_pred = dit(latents, t_arr, txt_emb, txt_byt5=txt_byt5, rope_cos_sin=rope_cos_sin)
            latents = latents + (sigma_next - sigma) * v_pred
            del v_pred
            mx.eval(latents)
            if verbose:
                print(
                    f"  [3/4] step {si + 1:02d}/{steps} sigma={sigma:.4f}->{sigma_next:.4f} "
                    f"({time.perf_counter() - t_step_0:.2f}s)",
                    flush=True,
                )
    finally:
        if pool_mgr is not None:
            pool_mgr.close()
            pool_mgr = None
        del dit, txt_emb, txt_byt5, rope_cos_sin
        gc.collect()
        mx.clear_cache()

    dit_sec = time.perf_counter() - t_dit_0
    dit_step_sec = dit_sec / max(1, steps)

    # 4. 32-Channel Causal 3D VAE Streaming Decode + MP4 Export
    t_vae_0 = time.perf_counter()
    vae = Hunyuan15VAEDecoder(vae_path, dtype=vae_dtype)
    mx.eval(vae.parameters())
    vid_mx = vae.decode(latents, chunk_frames=1)
    mx.eval(vid_mx)
    vid_np = np.array(vid_mx[0].astype(mx.float32))
    vid_u8 = np.clip(((vid_np + 1.0) * 0.5) * 255.0, 0.0, 255.0).astype(np.uint8)
    del vae, vid_mx, vid_np, latents
    gc.collect()
    mx.clear_cache()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    import imageio

    writer = imageio.get_writer(str(out_path), fps=fps, codec="libx264", quality=8)
    for frame in vid_u8:
        writer.append_data(frame)
    writer.close()

    vae_sec = time.perf_counter() - t_vae_0
    total_sec = time.perf_counter() - t_total_0
    peak_gb = mx.get_peak_memory() / (1024**3)
    swap_delta = _vm_swapouts() - swap_start

    if verbose:
        print(
            f"  [4/4] 32ch VAE+MP4: {vae_sec:.2f}s | TOTAL: {total_sec:.2f}s "
            f"(DiT {dit_sec:.2f}s = {dit_step_sec:.2f}s/step) | "
            f"peak_mlx={peak_gb:.2f}GB swapouts_delta={swap_delta} -> {out_path}",
            flush=True,
        )

    return Hunyuan15GenerationResult(
        output_path=str(out_path),
        width=width,
        height=height,
        num_frames=int(vid_u8.shape[0]),
        fps=fps,
        steps=steps,
        seed=seed,
        shift=shift,
        lora_enabled=use_lora,
        attn_mode=attn_mode,
        heterogeneous=use_het,
        text_sec=round(text_sec, 3),
        model_load_sec=round(model_load_sec, 3),
        dit_sec=round(dit_sec, 3),
        dit_step_sec=round(dit_step_sec, 3),
        vae_sec=round(vae_sec, 3),
        total_sec=round(total_sec, 3),
        peak_memory_gb=round(peak_gb, 3),
        swapouts_delta=int(swap_delta),
        policy=active_policy.to_dict() if use_het else None,
    )


def _cli() -> None:
    import argparse

    p = argparse.ArgumentParser(description="Zero-Swap Heterogeneous GPU+ANE HunyuanVideo-1.5 Runner")
    p.add_argument("--model-root", type=Path, required=True)
    p.add_argument("--ane-cache", type=Path, default=None)
    p.add_argument("--export-only", action="store_true")
    p.add_argument("--force-export", action="store_true")
    p.add_argument("--no-lora", action="store_true")
    p.add_argument("--lora-strength", type=float, default=1.0)
    p.add_argument("--prompt", type=str, default="A golden retriever puppy running across sunlit green meadow, shallow depth of field, cinematic 4k")
    p.add_argument("--width", type=int, default=832)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--num-frames", type=int, default=49)
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--shift", type=float, default=HUNYUAN15_DEFAULT_SHIFT)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--attn-mode", type=str, default="full", choices=["full", "block_topk", "temporal_window"])
    p.add_argument("--no-het", action="store_true")
    p.add_argument("--gpu-q8", action="store_true")
    p.add_argument("--output", type=Path, default=Path("hunyuan15_out.mp4"))
    p.add_argument("--json-out", type=Path, default=None)
    args = p.parse_args()

    sf = args.model_root / "split_files"
    dit_path = sf / "diffusion_models" / "hunyuanvideo1.5_480p_t2v_cfg_distilled_fp8_scaled.safetensors"
    lora_path = None if args.no_lora else (sf / "loras" / "hunyuanvideo1.5_t2v_480p_lightx2v_4step_lora_rank_32_bf16.safetensors")

    if args.export_only:
        t0 = time.perf_counter()
        cache_dir, pol = export_hunyuan15_ane_cache(
            dit_path,
            args.ane_cache,
            lora_path=lora_path,
            lora_strength=args.lora_strength,
            force=args.force_export,
            progress_cb=lambda i, n, st: print(f"[export] block {i:02d}/{n} ({st}) {time.perf_counter() - t0:.1f}s", flush=True),
        )
        print(f"Exported HunyuanVideo-1.5 ANE cache to {cache_dir} in {time.perf_counter() - t0:.1f}s | policy={pol.to_dict()}")
        return

    res = generate_hunyuan15_video(
        args.model_root,
        args.prompt,
        output_path=args.output,
        width=args.width,
        height=args.height,
        num_frames=args.num_frames,
        steps=args.steps,
        shift=args.shift,
        seed=args.seed,
        use_lora=not args.no_lora,
        lora_strength=args.lora_strength,
        use_het=not args.no_het,
        ane_cache_dir=args.ane_cache,
        attn_mode=args.attn_mode,
        gpu_quant_bits=(8 if args.gpu_q8 else None),
    )
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(res.to_dict(), indent=2), encoding="utf-8")


if __name__ == "__main__":
    _cli()

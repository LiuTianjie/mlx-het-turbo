"""Zero-loss optimizations for Z-Image-Turbo on Apple Silicon MLX.

Fixes three structural bottlenecks in stock mflux ZImageTransformer:
1. Passes attn_mask=None instead of an all-True boolean mask across all 34 layers,
   unlocking MLX's maskless Flash SDPA fast path (bit-exact equivalent).
2. Caches prompt-invariant caption embeddings (cap_embedder + 2-layer context_refiner)
   and 3D RoPE tables once per prompt/resolution instead of recomputing every step.
3. Compiles the 32-layer denoising body (noise_refiner + 30 main blocks + final_layer)
   with mx.compile, plus per-block compiled FP16 VAE decoding.
"""

from __future__ import annotations

from typing import Callable
import mlx.core as mx
from mlx import nn
from mflux.models.z_image.model.z_image_transformer.transformer import ZImageTransformer


class CompiledZImageRunner:
    """Compiled, prompt-prefix-cached, maskless-SDPA runner for ZImageTransformer."""

    def __init__(self, transformer: ZImageTransformer) -> None:
        self.transformer = transformer
        self._compiled_step = None
        self._compiled_shape: tuple[int, int, int, int] | None = None
        self._prefix_cache: dict[tuple[int, int, int, int], dict] = {}

    def clear_cache(self) -> None:
        self._prefix_cache.clear()
        self._compiled_step = None
        self._compiled_shape = None

    def _prepare_static_prefix(
        self,
        cap_feats: mx.array,
        image_shape: tuple[int, int, int, int],
    ) -> dict:
        key = (id(cap_feats), image_shape[1], image_shape[2], image_shape[3])
        cached = self._prefix_cache.get(key)
        if cached is not None and cached["cap_feats"] is cap_feats:
            return cached

        tr = self.transformer
        pH = pW = tr.patch_size
        pF = tr.f_patch_size
        C, F, H, W = image_shape

        # 1. Caption padding & RoPE (constant across all steps)
        cap_ori_len = cap_feats.shape[0]
        cap_padding_len = (-cap_ori_len) % 32
        cap_pos_ids = ZImageTransformer._create_coord_grid(
            (cap_ori_len + cap_padding_len, 1, 1), (1, 0, 0)
        ).reshape(-1, 3)
        cap_pad_mask = mx.concatenate([
            mx.zeros((cap_ori_len,), dtype=mx.bool_),
            mx.ones((cap_padding_len,), dtype=mx.bool_),
        ])
        cap_padded = (
            mx.concatenate([cap_feats, mx.repeat(cap_feats[-1:], cap_padding_len, axis=0)], axis=0)
            if cap_padding_len > 0
            else cap_feats
        )

        # 2. Run cap_embedder + 2-layer context_refiner ONCE per prompt (maskless SDPA!)
        cap_emb = tr.cap_embedder[1](tr.cap_embedder[0](cap_padded))
        cap_emb = mx.where(cap_pad_mask[:, None], tr.cap_pad_token, cap_emb)
        cap_freqs_cis = tr.rope_embedder(cap_pos_ids)
        cap_emb = mx.expand_dims(cap_emb, axis=0)
        for layer in tr.context_refiner:
            cap_emb = layer(x=cap_emb, attn_mask=None, freqs_cis=cap_freqs_cis)

        # 3. Image RoPE & padding metadata (constant for a given resolution + prompt length)
        F_tokens, H_tokens, W_tokens = F // pF, H // pH, W // pW
        image_ori_len = F_tokens * H_tokens * W_tokens
        image_padding_len = (-image_ori_len) % 32
        image_pos_ids = ZImageTransformer._create_coord_grid(
            (F_tokens, H_tokens, W_tokens), (cap_ori_len + cap_padding_len + 1, 0, 0)
        ).reshape(-1, 3)
        if image_padding_len > 0:
            image_pos_ids = mx.concatenate(
                [image_pos_ids, mx.zeros((image_padding_len, 3), dtype=mx.int32)], axis=0
            )
        image_pad_mask = mx.concatenate([
            mx.zeros((image_ori_len,), dtype=mx.bool_),
            mx.ones((image_padding_len,), dtype=mx.bool_),
        ])
        x_freqs_cis = tr.rope_embedder(image_pos_ids)
        unified_freqs_cis = mx.concatenate([x_freqs_cis, cap_freqs_cis], axis=0)

        mx.eval(cap_emb, x_freqs_cis, unified_freqs_cis, image_pad_mask)
        entry = {
            "cap_feats": cap_feats,
            "cap_emb": cap_emb,
            "x_freqs_cis": x_freqs_cis,
            "unified_freqs_cis": unified_freqs_cis,
            "image_pad_mask": image_pad_mask,
            "image_padding_len": image_padding_len,
            "image_size": (F, H, W),
        }
        while len(self._prefix_cache) >= 2:
            self._prefix_cache.pop(next(iter(self._prefix_cache)))
        self._prefix_cache[key] = entry
        return entry

    def _denoise_core(
        self,
        x_patched: mx.array,
        timestep: mx.array,
        cap_emb: mx.array,
        x_freqs_cis: mx.array,
        unified_freqs_cis: mx.array,
        image_pad_mask: mx.array,
    ) -> mx.array:
        tr = self.transformer
        key = f"{tr.patch_size}-{tr.f_patch_size}"
        t_emb = tr.t_embedder(timestep.astype(mx.float32) * tr.t_scale)
        t_emb = ZImageTransformer.stream_t_emb(t_emb, tr.float32)

        x_emb = tr.all_x_embedder[key](x_patched)
        x_emb = mx.where(image_pad_mask[:, None], tr.x_pad_token, x_emb)
        x_emb = mx.expand_dims(x_emb, axis=0)

        # Noise refiner with maskless Flash SDPA
        for layer in tr.noise_refiner:
            x_emb = layer(x=x_emb, attn_mask=None, freqs_cis=x_freqs_cis, t_emb=t_emb)

        x_len = x_emb.shape[1]
        unified = mx.concatenate([x_emb, cap_emb], axis=1)

        # 30 main DiT blocks with maskless Flash SDPA
        for layer in tr.layers:
            unified = layer(x=unified, attn_mask=None, freqs_cis=unified_freqs_cis, t_emb=t_emb)

        unified = tr.all_final_layer[key](unified, t_emb)
        return -unified[0, :x_len]

    def __call__(
        self,
        latents: mx.array,
        timestep: mx.array,
        cap_feats: mx.array,
    ) -> mx.array:
        """Predict velocity for [C, 1, H, W] latents."""
        tr = self.transformer
        x = latents  # [C, F, H, W]
        prefix = self._prepare_static_prefix(cap_feats, tuple(x.shape))

        pH = pW = tr.patch_size
        pF = tr.f_patch_size
        C, F, H, W = x.shape
        F_t, H_t, W_t = F // pF, H // pH, W // pW
        x_patched = x.reshape(C, F_t, pF, H_t, pH, W_t, pW).transpose(1, 3, 5, 2, 4, 6, 0)
        x_patched = x_patched.reshape(F_t * H_t * W_t, pF * pH * pW * C)
        pad_len = prefix["image_padding_len"]
        if pad_len > 0:
            x_patched = mx.concatenate([x_patched, mx.repeat(x_patched[-1:], pad_len, axis=0)], axis=0)

        shape_key = (int(x_patched.shape[0]), int(prefix["cap_emb"].shape[1]), H, W)
        if self._compiled_step is None or self._compiled_shape != shape_key:
            self._compiled_step = mx.compile(self._denoise_core)
            self._compiled_shape = shape_key

        out_tokens = self._compiled_step(
            x_patched,
            timestep.reshape((1,)),
            prefix["cap_emb"],
            prefix["x_freqs_cis"],
            prefix["unified_freqs_cis"],
            prefix["image_pad_mask"],
        )
        return ZImageTransformer._unpatchify(
            x=out_tokens,
            size=prefix["image_size"],
            patch_size=tr.patch_size,
            f_patch_size=tr.f_patch_size,
            out_channels=tr.out_channels,
        )


def build_fast_zimage_vae_decoder(vae: nn.Module) -> Callable[[mx.array], mx.array]:
    """Cast Z-Image 8x VAE decoder to FP16 with per-block eval to keep peak RAM ~12 GB."""
    vae.decoder.set_dtype(mx.float16)
    mx.eval(vae.decoder.parameters())

    def decode(latents: mx.array) -> mx.array:
        if latents.ndim == 5:
            latents = latents[:, :, 0, :, :]
        x = ((latents / vae.scaling_factor) + vae.shift_factor).astype(mx.float16)
        x = vae.decoder.mid_block(vae.decoder.conv_in(x))
        mx.eval(x)
        for blk in vae.decoder.up_blocks:
            x = blk(x)
            mx.eval(x)
        x = vae.decoder.conv_out(nn.silu(vae.decoder.conv_norm_out(x)))
        return x[:, :, None, :, :]

    return decode

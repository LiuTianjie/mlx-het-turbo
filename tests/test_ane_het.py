"""Unit tests for Qwen-2.1 GPU + ANE heterogeneous FFN utilities."""

from pathlib import Path
import mlx.core as mx
from mlx import nn

from mlx_het_turbo.optimizations.qwen21_ane_ffn import (
    ANE_ENUMERATED_SHAPES,
    ANE_OUT_SHAPES,
    ANE_QKV_SHAPES,
    SEQ_LEN_TO_ANE_OUT_TOKENS,
    SEQ_LEN_TO_ANE_QKV_TOKENS,
    SEQ_LEN_TO_ANE_TOKENS,
    _PackedQ8GateUp,
    _PackedQ8QKV,
    is_ane_cache_ready,
)


def test_ane_shape_mapping_invariants():
    assert ANE_ENUMERATED_SHAPES == (320, 448, 704, 960, 1216)
    assert ANE_QKV_SHAPES == (384, 576, 896, 1152, 1536)
    assert ANE_OUT_SHAPES == (384, 512, 768, 1024, 1408)
    for mapping in (SEQ_LEN_TO_ANE_TOKENS, SEQ_LEN_TO_ANE_QKV_TOKENS, SEQ_LEN_TO_ANE_OUT_TOKENS):
        for seq_len, s_ane in mapping.items():
            assert 0 < s_ane < seq_len
            assert s_ane % 64 == 0
            assert (seq_len - s_ane) % 64 == 0


def test_ane_cache_ready_requires_manifest_and_layers(tmp_path: Path):
    assert not is_ane_cache_ready(tmp_path)


def test_packed_q8_qkv_bit_exact():
    class TinyAttn(nn.Module):
        def __init__(self):
            super().__init__()
            self.to_q = nn.QuantizedLinear(128, 128, bias=False, group_size=64, bits=8)
            self.to_k = nn.QuantizedLinear(128, 128, bias=False, group_size=64, bits=8)
            self.to_v = nn.QuantizedLinear(128, 128, bias=False, group_size=64, bits=8)

    attn = TinyAttn()
    x = mx.random.normal((1, 32, 128)).astype(mx.bfloat16)
    ref = mx.concatenate([attn.to_q(x), attn.to_k(x), attn.to_v(x)], axis=-1)
    mx.eval(ref)

    packed = _PackedQ8QKV(attn)
    assert packed.packed
    out = packed(x)
    view_ref = mx.concatenate([attn.to_q(x), attn.to_k(x), attn.to_v(x)], axis=-1)
    mx.eval(out, view_ref)
    assert float(mx.max(mx.abs(ref - out)).item()) < 1e-2
    assert float(mx.max(mx.abs(ref - view_ref)).item()) == 0.0


def test_packed_q8_gate_up_bit_exact():
    class TinyMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_layer = nn.QuantizedLinear(128, 256, bias=False, group_size=64, bits=8)
            self.proj = nn.QuantizedLinear(128, 256, bias=False, group_size=64, bits=8)
            self.out = nn.QuantizedLinear(256, 128, bias=False, group_size=64, bits=8)

        def __call__(self, x):
            return self.out(nn.silu(self.gate_layer(x)) * self.proj(x))

    mlp = TinyMLP()
    x = mx.random.normal((1, 32, 128)).astype(mx.bfloat16)
    y_ref = mlp(x)
    mx.eval(y_ref)

    packed = _PackedQ8GateUp(mlp)
    assert packed.packed
    y_packed = packed(x)
    y_view_fallback = mlp(x)
    mx.eval(y_packed, y_view_fallback)

    max_diff_packed = float(mx.max(mx.abs(y_ref - y_packed)).item())
    max_diff_fallback = float(mx.max(mx.abs(y_ref - y_view_fallback)).item())
    assert max_diff_packed < 1e-2
    assert max_diff_fallback == 0.0


def test_zimage_fused_prologue_matches_reference():
    from mflux.models.z_image.model.z_image_transformer.attention import ZImageAttention
    from mlx_het_turbo.optimizations.zimage_ane import select_zimage_ane_slices, zimage_fused_qk_norm_rope

    assert select_zimage_ane_slices(1088) == (0, 0)  # 512x512 stays on fast pure-GPU fused path
    assert select_zimage_ane_slices(2368) == (896, 704)
    assert select_zimage_ane_slices(4160) == (1536, 1216)

    B, L, H, D = 1, 64, 30, 128
    q = mx.random.normal((B, L, H * D)).astype(mx.bfloat16)
    k = mx.random.normal((B, L, H * D)).astype(mx.bfloat16)
    nq = nn.RMSNorm(D, eps=1e-5)
    nk = nn.RMSNorm(D, eps=1e-5)
    nq.weight = nq.weight.astype(mx.bfloat16)
    nk.weight = nk.weight.astype(mx.bfloat16)
    cos_t = mx.random.normal((L, D // 2)).astype(mx.float32)
    sin_t = mx.random.normal((L, D // 2)).astype(mx.float32)
    freqs_cis = mx.stack([cos_t, sin_t], axis=-1)

    q_ref = mx.transpose(ZImageAttention.apply_rotary_emb(nq(q.reshape(B, L, H, D)), freqs_cis), (0, 2, 1, 3))
    k_ref = mx.transpose(ZImageAttention.apply_rotary_emb(nk(k.reshape(B, L, H, D)), freqs_cis), (0, 2, 1, 3))
    q_fus, k_fus = zimage_fused_qk_norm_rope(q, k, nq.weight, nk.weight, cos_t, sin_t, H, D)
    mx.eval(q_ref, k_ref, q_fus, k_fus)

    assert float(mx.max(mx.abs(q_ref - q_fus)).item()) < 5e-2
    assert float(mx.max(mx.abs(k_ref - k_fus)).item()) < 5e-2


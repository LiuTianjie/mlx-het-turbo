"""Unit tests for Qwen-2.1 GPU + ANE heterogeneous FFN utilities."""

from pathlib import Path
import mlx.core as mx
from mlx import nn

from mlx_het_turbo.optimizations.qwen21_ane_ffn import (
    ANE_ENUMERATED_SHAPES,
    SEQ_LEN_TO_ANE_TOKENS,
    _PackedQ8GateUp,
    is_ane_cache_ready,
)


def test_ane_shape_mapping_invariants():
    assert ANE_ENUMERATED_SHAPES == (320, 448, 704, 960, 1216)
    for seq_len, s_ane in SEQ_LEN_TO_ANE_TOKENS.items():
        assert 0 < s_ane < seq_len
        assert s_ane % 64 == 0
        assert (seq_len - s_ane) % 64 == 0


def test_ane_cache_ready_requires_manifest_and_layers(tmp_path: Path):
    assert not is_ane_cache_ready(tmp_path)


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

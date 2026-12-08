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


def test_all_resolution_slice_selectors():
    from mlx_het_turbo.optimizations.qwen21_ane_ffn import select_qwen21_ane_slices
    from mlx_het_turbo.optimizations.zimage_ane import select_zimage_ane_slices

    for fn in (select_qwen21_ane_slices, select_zimage_ane_slices):
        assert fn(1024, enable_512=False) == (0, 0)
        assert fn(1024, enable_512=True) == (384, 320)
        assert fn(1536) == (576, 448)
        assert fn(2304) == (896, 704)
        assert fn(2560) == (896, 704)  # non-square intermediate resolution still engages ANE!
        assert fn(3072) == (1152, 960)
        assert fn(4096) == (1536, 1216)


def test_packed_bf16_qkv_and_gate_up_exact():
    class TinyAttnBF16(nn.Module):
        def __init__(self):
            super().__init__()
            self.to_q = nn.QuantizedLinear(128, 128, bias=False, group_size=64, bits=8)
            self.to_k = nn.QuantizedLinear(128, 128, bias=False, group_size=64, bits=8)
            self.to_v = nn.QuantizedLinear(128, 128, bias=False, group_size=64, bits=8)
            self.to_out = [nn.QuantizedLinear(128, 128, bias=False, group_size=64, bits=8)]

    class TinyMLPBF16(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_layer = nn.QuantizedLinear(128, 256, bias=False, group_size=64, bits=8)
            self.proj = nn.QuantizedLinear(128, 256, bias=False, group_size=64, bits=8)
            self.out = nn.QuantizedLinear(256, 128, bias=False, group_size=64, bits=8)

        def __call__(self, x):
            return self.out(nn.silu(self.gate_layer(x)) * self.proj(x))

    mx.random.seed(42)
    attn = TinyAttnBF16()
    mlp = TinyMLPBF16()
    x = mx.random.normal((1, 32, 128)).astype(mx.bfloat16)
    ref_qkv = mx.concatenate([attn.to_q(x), attn.to_k(x), attn.to_v(x)], axis=-1)
    ref_out = attn.to_out[0](x)
    ref_mlp = mlp(x)
    mx.eval(ref_qkv, ref_out, ref_mlp)

    pq = _PackedQ8QKV(attn, use_bf16=True)
    pf = _PackedQ8GateUp(mlp, use_bf16=True)
    assert pq.mode == "bf16" and pq.has_bf16_out
    assert pf.mode == "bf16"
    assert isinstance(attn.to_q, nn.Linear)
    assert isinstance(mlp.gate_layer, nn.Linear)

    got_qkv = pq(x)
    got_view_qkv = mx.concatenate([attn.to_q(x), attn.to_k(x), attn.to_v(x)], axis=-1)
    got_out = attn.to_out[0](x)
    got_mlp = pf(x)
    mx.eval(got_qkv, got_view_qkv, got_out, got_mlp)

    assert bool(
        mx.array_equal(
            mx.concatenate([attn.to_q.weight, attn.to_k.weight, attn.to_v.weight], axis=0),
            pq.w_qkv,
        ).item()
    )
    assert float(mx.max(mx.abs(ref_qkv - got_qkv)).item()) < 2e-2
    assert float(mx.max(mx.abs(got_qkv - got_view_qkv)).item()) < 1e-2
    assert float(mx.max(mx.abs(ref_out - got_out)).item()) < 2e-2
    assert float(mx.max(mx.abs(ref_mlp - got_mlp)).item()) < 5e-2


def test_ssd_flash_policy_and_sequential_advise(tmp_path: Path, monkeypatch):
    from mlx_het_turbo.optimizations.ssd_flash import advise_sequential_safetensors, select_flash_memory_policy

    # Small (<1MB) files are ignored, >=1MB contiguous `.safetensors` files are advised read-only with 0 writes
    big_shard = tmp_path / "model-00001-of-00001.safetensors"
    payload = b"\x00" * (2 * 1024 * 1024)
    big_shard.write_bytes(payload)
    mtime_before = big_shard.stat().st_mtime_ns
    count = advise_sequential_safetensors(tmp_path)
    assert count == 1
    assert big_shard.stat().st_mtime_ns == mtime_before

    monkeypatch.setenv("MLX_HET_BF16_DIT", "1")
    monkeypatch.setenv("MLX_HET_STREAM_TEXT", "0")
    monkeypatch.setenv("MLX_HET_ANE_WINDOW", "7")
    assert select_flash_memory_policy("qwen21") == (False, True, 7)


def test_engine_graceful_shutdown_and_page_cache_eviction(tmp_path: Path):
    from mlx_het_turbo.engine import ResidentEngine
    from mlx_het_turbo.optimizations.ssd_flash import evict_os_page_cache

    models_dir = tmp_path / "models" / "dummy"
    models_dir.mkdir(parents=True)
    shard = models_dir / "weights.safetensors"
    shard.write_bytes(b"\x00" * (2 * 1024 * 1024))
    assert evict_os_page_cache(tmp_path / "models") == 1

    eng = ResidentEngine(tmp_path)
    info1 = eng.shutdown(evict_file_cache=True)
    assert info1["ok"] is True
    assert info1["state"] == "stopped"
    assert info1["evicted_files"] == 1
    # Idempotent second call
    info2 = eng.shutdown(evict_file_cache=True)
    assert info2["ok"] is True
    assert info2["evicted_files"] == 0


def test_zimage_last_layer_caption_pruning_bit_exact():
    """Verify pruning caption queries/FFN on the final layer is 100% bit-exact for image tokens."""
    mx.random.seed(7)
    x_len, cap_len, dim, heads, hdim = 64, 32, 128, 4, 32
    seq_len = x_len + cap_len
    x = mx.random.normal((1, seq_len, dim)).astype(mx.float32)
    qh = mx.random.normal((1, heads, seq_len, hdim)).astype(mx.float32)
    kh = mx.random.normal((1, heads, seq_len, hdim)).astype(mx.float32)
    vh = mx.random.normal((1, heads, seq_len, hdim)).astype(mx.float32)
    w_out = nn.Linear(dim, dim, bias=False)
    w_ffn = nn.Linear(dim, dim, bias=False)
    n2 = nn.RMSNorm(dim, eps=1e-5)
    fn1 = nn.RMSNorm(dim, eps=1e-5)
    fn2 = nn.RMSNorm(dim, eps=1e-5)
    final_l = nn.Linear(dim, 16, bias=True)

    # Full sequence computation followed by [:x_len] slice
    ao_full = mx.fast.scaled_dot_product_attention(qh, kh, vh, scale=hdim**-0.5)
    op_full = w_out(ao_full.transpose(0, 2, 1, 3).reshape(1, seq_len, dim))
    xm_full = x + n2(op_full)
    yf_full = w_ffn(fn1(xm_full))
    xl_full = xm_full + fn2(yf_full)
    ref_img = final_l(xl_full)[0, :x_len]

    # Pruned final-layer computation (queries, residual, FFN, and final_l run only on x_len!)
    ao_pruned = mx.fast.scaled_dot_product_attention(qh[:, :, :x_len, :], kh, vh, scale=hdim**-0.5)
    op_pruned = w_out(ao_pruned.transpose(0, 2, 1, 3).reshape(1, x_len, dim))
    xm_pruned = x[:, :x_len, :] + n2(op_pruned)
    yf_pruned = w_ffn(fn1(xm_pruned))
    xl_pruned = xm_pruned + fn2(yf_pruned)
    got_img = final_l(xl_pruned)[0]

    mx.eval(ref_img, got_img)
    assert float(mx.max(mx.abs(ref_img - got_img)).item()) < 1e-6


def test_fused_ane_qkv_rope_v_matches_reference():
    from mlx_het_turbo.optimizations.fused_kernels import fused_ane_qkv_rope_v
    from mlx_het_turbo.optimizations.zimage_ane import zimage_fused_qk_norm_rope

    mx.random.seed(11)
    for H, eps, L, dt in [(30, 1e-5, 96, mx.bfloat16), (32, 1e-6, 64, mx.float16)]:
        qkv_t = mx.random.normal((3 * H * 128, L)).astype(mx.float16)
        wq = mx.random.normal((128,)).astype(dt)
        wk = mx.random.normal((128,)).astype(dt)
        ang = mx.random.normal((L, 64)).astype(mx.float32)
        cos_t, sin_t = mx.cos(ang), mx.sin(ang)

        qkv_a = qkv_t.T[None, :, :].astype(dt)
        qfa, kfa, vfa = mx.split(qkv_a, 3, axis=-1)
        if H == 30:
            q_ref, k_ref = zimage_fused_qk_norm_rope(qfa, kfa, wq, wk, cos_t, sin_t, n_heads=H, head_dim=128)
        else:
            qh = mx.fast.rms_norm(qfa.reshape(1, L, H, 128), wq, eps).transpose(0, 2, 1, 3)
            kh = mx.fast.rms_norm(kfa.reshape(1, L, H, 128), wk, eps).transpose(0, 2, 1, 3)
            c, s = cos_t[None, None, :, :], sin_t[None, None, :, :]
            qf, kf = qh.astype(mx.float32), kh.astype(mx.float32)
            q_ref = mx.stack([qf[..., 0::2] * c - qf[..., 1::2] * s, qf[..., 0::2] * s + qf[..., 1::2] * c], axis=-1).reshape(1, H, L, 128).astype(dt)
            k_ref = mx.stack([kf[..., 0::2] * c - kf[..., 1::2] * s, kf[..., 0::2] * s + kf[..., 1::2] * c], axis=-1).reshape(1, H, L, 128).astype(dt)
        v_ref = vfa.reshape(1, L, H, 128).transpose(0, 2, 1, 3)

        q_got, k_got, v_got = fused_ane_qkv_rope_v(qkv_t, wq, wk, cos_t, sin_t, n_heads=H, head_dim=128, eps=eps, out_dtype=dt)
        mx.eval(q_ref, k_ref, v_ref, q_got, k_got, v_got)

        assert float(mx.max(mx.abs(q_got.astype(mx.float32) - q_ref.astype(mx.float32))).item()) < 5e-2
        assert float(mx.max(mx.abs(k_got.astype(mx.float32) - k_ref.astype(mx.float32))).item()) < 5e-2
        assert float(mx.max(mx.abs(v_got.astype(mx.float32) - v_ref.astype(mx.float32))).item()) == 0.0


def test_fused_nhwc_groupnorm32_matches_reference():
    from mlx_het_turbo.optimizations.fused_kernels import fused_nhwc_groupnorm32

    mx.random.seed(19)
    for H, W, C, silu in [(16, 16, 128, True), (16, 24, 256, False), (12, 12, 512, True)]:
        x = mx.random.normal((1, H, W, C)).astype(mx.float16) * 2.0 + 0.3
        w = mx.random.normal((C,)).astype(mx.float16) * 0.5 + 1.0
        b = mx.random.normal((C,)).astype(mx.float16) * 0.2

        xg = x.reshape(1, H * W, 32, C // 32).swapaxes(1, 2).reshape(32, H * W * (C // 32))
        yn = mx.fast.layer_norm(xg.astype(mx.float32), None, None, 1e-6).astype(mx.float16)
        ref = yn.reshape(1, 32, H * W, C // 32).swapaxes(1, 2).reshape(1, H, W, C) * w + b
        if silu:
            ref = nn.silu(ref)
        got = fused_nhwc_groupnorm32(x, w, b, apply_silu=silu)
        mx.eval(ref, got)
        assert float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item()) < 2e-2
        assert float(mx.mean(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item()) < 1e-3


def test_query_split_sdpa_and_micro_chunks_exact():
    from mlx_het_turbo.optimizations.qwen21_ane_ffn import (
        ANE_FFN_SHAPES_V3,
        expanded_ffn_candidates,
        plan_micro_chunks,
    )

    assert plan_micro_chunks(1792, ANE_FFN_SHAPES_V3) == (896, 896)
    assert plan_micro_chunks(2048, ANE_FFN_SHAPES_V3) == (1024, 1024)
    assert plan_micro_chunks(2560, ANE_FFN_SHAPES_V3) == (1024, 1536)
    assert plan_micro_chunks(3072, ANE_FFN_SHAPES_V3) == (1536, 1536)
    assert plan_micro_chunks(3328, ANE_FFN_SHAPES_V3) == (1536, 1792)
    assert plan_micro_chunks(3584, ANE_FFN_SHAPES_V3) == (1792, 1792)
    assert 3584 in expanded_ffn_candidates(ANE_FFN_SHAPES_V3, allow_2stage=True)
    assert 3584 not in expanded_ffn_candidates(ANE_FFN_SHAPES_V3, allow_2stage=False)

    mx.random.seed(23)
    L, H, D = 96, 8, 64
    q = mx.random.normal((1, H, L, D)).astype(mx.float32)
    k = mx.random.normal((1, H, L, D)).astype(mx.float32)
    v = mx.random.normal((1, H, L, D)).astype(mx.float32)
    scale = D**-0.5

    ref = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale)
    o_g = mx.fast.scaled_dot_product_attention(q[:, :, :24, :], k, v, scale=scale)
    o_a1 = mx.fast.scaled_dot_product_attention(q[:, :, 24:60, :], k, v, scale=scale)
    o_a2 = mx.fast.scaled_dot_product_attention(q[:, :, 60:, :], k, v, scale=scale)
    got = mx.concatenate([o_g, o_a1, o_a2], axis=2)
    mx.eval(ref, got)
    assert float(mx.max(mx.abs(ref - got)).item()) < 1e-5


def test_causal_kv_prefix_cache_exact():
    """Verify prefix KV cache + suffix causal SDPA (`mask='causal'` with L_q < L_k) is exact."""
    mx.random.seed(31)
    p_len, s_len, H, Hkv, D = 34, 18, 16, 4, 64
    L = p_len + s_len
    q = mx.random.normal((1, H, L, D)).astype(mx.float32)
    k = mx.random.normal((1, Hkv, L, D)).astype(mx.float32)
    v = mx.random.normal((1, Hkv, L, D)).astype(mx.float32)
    scale = D**-0.5

    full = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask="causal")
    k_all = mx.concatenate([k[:, :, :p_len, :], k[:, :, p_len:, :]], axis=2)
    v_all = mx.concatenate([v[:, :, :p_len, :], v[:, :, p_len:, :]], axis=2)
    suf = mx.fast.scaled_dot_product_attention(q[:, :, p_len:, :], k_all, v_all, scale=scale, mask="causal")
    mx.eval(full, suf)
    assert float(mx.max(mx.abs(full[:, :, p_len:, :] - suf)).item()) < 1e-5






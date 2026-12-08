"""Custom Apple Silicon Metal kernels eliminating transpose/concat/norm DRAM round-trips.

Kernels:
1. `fused_ane_qkv_rope_v`: Reads channel-major FP16 `[3*H*D, L]` directly from an ANE
   zero-copy `IOSurface`/`DLPack` buffer using 16.5 KB padded threadgroup SRAM tiles
   (100% coalesced reads along `L`, 100% coalesced writes along `D`), fusing
   FP16 -> BF16/FP16 promotion, per-head RMSNorm (`eps=1e-5` or `1e-6`), FP32 RoPE,
   and V head-major layout conversion in a single Metal dispatch.
2. `fused_nhwc_groupnorm32`: Two-pass 100%-coalesced NHWC GroupNorm(32) + optional SiLU
   kernel for `ZImageVAE` (`C in {128, 256, 512}`), eliminating 29 full-frame NCHW/group
   transposes and >5 GB of intermediate DRAM bandwidth at 1024x1024.
"""

from __future__ import annotations

import mlx.core as mx

# ---------------------------------------------------------------------------
# 1. Tiled Coalesced ANE QKV [3*H*D, L] FP16 -> Head-Major [1, H, L, D] Q/K/V
# ---------------------------------------------------------------------------

_ANE_QKV_ROPE_V_SRC = """
    constexpr float eps = (EPS_EXP == 6) ? 1e-6f : 1e-5f;
    // One threadgroup (32 x 8 = 256 threads) processes 1 head `h` x up to 32 tokens `l0..l0+31`.
    // D is fixed at 128 (4 adjacent channels per SIMD lane). L is read at runtime via qkv_t_shape[1].
    uint L = qkv_t_shape[1];
    size_t s0 = qkv_t_strides[0];
    size_t s1 = qkv_t_strides[1];
    uint tg_id = threadgroup_position_in_grid.x;
    uint tiles_l = (L + 31) / 32;
    uint h = tg_id / tiles_l;
    uint l0 = (tg_id % tiles_l) * 32;
    if (h >= H) return;

    uint tid = thread_index_in_threadgroup;
    uint lx = tid & 31;          // 0..31: token offset during coalesced load, SIMD lane during norm
    uint ly = tid >> 5;          // 0..7:  stripe index during load, SIMD group index during norm
    uint l_load = l0 + lx;

    threadgroup half sh_q[32][129];
    threadgroup half sh_k[32][129];

    uint q_ch_base = h * 128;
    uint k_ch_base = (H + h) * 128;
    uint v_ch_base = (2 * H + h) * 128;

    // Phase A: 100% coalesced loads along contiguous L dimension for Q and K
    if (l_load < L) {
        for (uint r = 0; r < 16; ++r) {
            uint c = ly + r * 8;
            sh_q[lx][c] = half(qkv_t[(size_t)(q_ch_base + c) * s0 + (size_t)l_load * s1]);
            sh_k[lx][c] = half(qkv_t[(size_t)(k_ch_base + c) * s0 + (size_t)l_load * s1]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase B: Each of 8 SIMD groups processes 4 tokens (`tok = ly*4 + t`), lane `lx` holds 4 channels
    for (uint t = 0; t < 4; ++t) {
        uint tok = ly * 4 + t;
        uint l = l0 + tok;
        if (l >= L) break;

        float qv[4], kv[4];
        float sq = 0.0f, sk = 0.0f;
        uint c0 = lx * 4;
        for (uint j = 0; j < 4; ++j) {
            qv[j] = float(TOUT(sh_q[tok][c0 + j]));
            kv[j] = float(TOUT(sh_k[tok][c0 + j]));
            sq += qv[j] * qv[j];
            sk += kv[j] * kv[j];
        }
        float rrq = metal::precise::rsqrt(simd_sum(sq) / 128.0f + eps);
        float rrk = metal::precise::rsqrt(simd_sum(sk) / 128.0f + eps);

        size_t out_off = ((size_t)h * L + l) * 128 + c0;
        for (uint pair = 0; pair < 2; ++pair) {
            #pragma STDC FP_CONTRACT OFF
            uint j = pair * 2;
            uint c = c0 + j;
            uint p = c >> 1;
            float nqa = float(TOUT(float(TOUT(qv[j] * rrq)) * float(TOUT(wq[c * wq_strides[0]]))));
            float nqb = float(TOUT(float(TOUT(qv[j + 1] * rrq)) * float(TOUT(wq[(c + 1) * wq_strides[0]]))));
            float nka = float(TOUT(float(TOUT(kv[j] * rrk)) * float(TOUT(wk[c * wk_strides[0]]))));
            float nkb = float(TOUT(float(TOUT(kv[j + 1] * rrk)) * float(TOUT(wk[(c + 1) * wk_strides[0]]))));
            float cosine = float(cos_t[l * cos_t_strides[0] + p * cos_t_strides[1]]);
            float sine = float(sin_t[l * sin_t_strides[0] + p * sin_t_strides[1]]);
            out_q[out_off + j]     = TOUT(nqa * cosine - nqb * sine);
            out_q[out_off + j + 1] = TOUT(nqa * sine + nqb * cosine);
            out_k[out_off + j]     = TOUT(nka * cosine - nkb * sine);
            out_k[out_off + j + 1] = TOUT(nka * sine + nkb * cosine);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase C: Reuse sh_q for 100% coalesced load + store of V (zero extra DRAM round-trip)
    if (l_load < L) {
        for (uint r = 0; r < 16; ++r) {
            uint c = ly + r * 8;
            sh_q[lx][c] = half(qkv_t[(size_t)(v_ch_base + c) * s0 + (size_t)l_load * s1]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t = 0; t < 4; ++t) {
        uint tok = ly * 4 + t;
        uint l = l0 + tok;
        if (l >= L) break;
        uint c0 = lx * 4;
        size_t out_off = ((size_t)h * L + l) * 128 + c0;
        for (uint j = 0; j < 4; ++j) {
            out_v[out_off + j] = TOUT(sh_q[tok][c0 + j]);
        }
    }
"""

_ANE_QKV_KERNEL = None


def _get_ane_qkv_kernel():
    global _ANE_QKV_KERNEL
    if _ANE_QKV_KERNEL is None and mx.metal.is_available() and mx.default_device() == mx.gpu:
        _ANE_QKV_KERNEL = mx.fast.metal_kernel(
            name="fused_ane_qkv_rope_v",
            input_names=["qkv_t", "wq", "wk", "cos_t", "sin_t"],
            output_names=["out_q", "out_k", "out_v"],
            source=_ANE_QKV_ROPE_V_SRC,
            ensure_row_contiguous=False,
            compile_options={"math_mode": "safe"},
        )
    return _ANE_QKV_KERNEL


def fused_ane_qkv_rope_v(
    qkv_ane_t: mx.array,
    wq: mx.array,
    wk: mx.array,
    cos_t: mx.array,
    sin_t: mx.array,
    n_heads: int,
    head_dim: int = 128,
    eps: float = 1e-5,
    out_dtype: mx.Dtype = mx.bfloat16,
) -> tuple[mx.array, mx.array, mx.array]:
    """Direct `[3*H*D, L]` FP16 ANE output -> `[1, H, L, D]` Q/K (RMSNorm+RoPE) & V."""
    assert head_dim == 128, f"fused_ane_qkv_rope_v requires head_dim=128, got {head_dim}"
    L = int(qkv_ane_t.shape[1])
    kernel = _get_ane_qkv_kernel()
    if kernel is None:
        qkv_a = qkv_ane_t.T[None, :, :].astype(out_dtype)
        qfa, kfa, vfa = mx.split(qkv_a, 3, axis=-1)
        qh = mx.fast.rms_norm(qfa.reshape(1, L, n_heads, 128), wq.astype(out_dtype), eps).transpose(0, 2, 1, 3)
        kh = mx.fast.rms_norm(kfa.reshape(1, L, n_heads, 128), wk.astype(out_dtype), eps).transpose(0, 2, 1, 3)
        vh = vfa.reshape(1, L, n_heads, 128).transpose(0, 2, 1, 3)
        c = cos_t[None, None, :, :].astype(mx.float32)
        s = sin_t[None, None, :, :].astype(mx.float32)
        q_f, k_f = qh.astype(mx.float32), kh.astype(mx.float32)
        qe, qo = q_f[..., 0::2], q_f[..., 1::2]
        ke, ko = k_f[..., 0::2], k_f[..., 1::2]
        q_rot = mx.stack([qe * c - qo * s, qe * s + qo * c], axis=-1).reshape(1, n_heads, L, 128).astype(out_dtype)
        k_rot = mx.stack([ke * c - ko * s, ke * s + ko * c], axis=-1).reshape(1, n_heads, L, 128).astype(out_dtype)
        return q_rot, k_rot, vh
    tiles_l = (L + 31) // 32
    eps_exp = 6 if eps <= 2e-6 else 5
    return kernel(
        inputs=[qkv_ane_t, wq, wk, cos_t, sin_t],
        template=[
            ("TOUT", out_dtype),
            ("H", n_heads),
            ("EPS_EXP", eps_exp),
        ],
        output_shapes=[(1, n_heads, L, 128), (1, n_heads, L, 128), (1, n_heads, L, 128)],
        output_dtypes=[out_dtype, out_dtype, out_dtype],
        grid=(n_heads * tiles_l * 256, 1, 1),
        threadgroup=(256, 1, 1),
    )


# ---------------------------------------------------------------------------
# 2. Coalesced 2-Pass NHWC GroupNorm(32) + Optional SiLU for ZImageVAE
# ---------------------------------------------------------------------------

_GN32_REDUCE_SRC = """
    // Coalesced NHWC partial reduction for GroupNorm(32), C in {128, 256, 512}.
    // Grid: (B * NB * 256, 1, 1), threadgroup: (256, 1, 1).
    uint tg = threadgroup_position_in_grid.x;
    uint b = tg / NB;
    uint blk = tg % NB;
    uint tid = thread_index_in_threadgroup;

    uint pix_per_blk = (uint(N) + uint(NB) - 1u) / uint(NB);
    uint p0 = blk * pix_per_blk;
    uint p1 = min(p0 + pix_per_blk, uint(N));
    size_t b_off = (size_t)b * N * C;

    threadgroup float tg_sum[32];
    threadgroup float tg_sq[32];
    if (tid < 32) {
        tg_sum[tid] = 0.0f;
        tg_sq[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (C == 128) {
        // 2 pixels per 256 threads, Cg = 4 (8 groups per 32-lane SIMD)
        uint c = tid & 127;
        uint half_idx = tid >> 7;
        uint g = c >> 2;
        float s = 0.0f, q = 0.0f;
        for (uint p = p0 + half_idx; p < p1; p += 2) {
            float v = float(x[b_off + (size_t)p * 128 + c]);
            s += v;
            q += v * v;
        }
        // Reduce 4 contiguous lanes belonging to the same group g
        s += simd_shuffle_xor(s, 1); s += simd_shuffle_xor(s, 2);
        q += simd_shuffle_xor(q, 1); q += simd_shuffle_xor(q, 2);
        if ((c & 3) == 0) {
            // Two halves write cleanly without atomics via separate passes
            if (half_idx == 0) {
                tg_sum[g] = s;
                tg_sq[g] = q;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((c & 3) == 0 && half_idx == 1) {
            tg_sum[g] += s;
            tg_sq[g] += q;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else if (C == 256) {
        // 1 pixel per 256 threads, Cg = 8 (4 groups per 32-lane SIMD)
        uint c = tid;
        uint g = c >> 3;
        float s = 0.0f, q = 0.0f;
        for (uint p = p0; p < p1; ++p) {
            float v = float(x[b_off + (size_t)p * 256 + c]);
            s += v;
            q += v * v;
        }
        s += simd_shuffle_xor(s, 1); s += simd_shuffle_xor(s, 2); s += simd_shuffle_xor(s, 4);
        q += simd_shuffle_xor(q, 1); q += simd_shuffle_xor(q, 2); q += simd_shuffle_xor(q, 4);
        if ((c & 7) == 0) {
            tg_sum[g] = s;
            tg_sq[g] = q;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        // C == 512: 2 channels per thread (tid, tid+256), Cg = 16 (2 groups per 32-lane SIMD)
        uint c0 = tid;
        uint c1 = tid + 256;
        uint g0 = c0 >> 4;
        uint g1 = c1 >> 4;
        float s0 = 0.0f, q0 = 0.0f, s1 = 0.0f, q1 = 0.0f;
        for (uint p = p0; p < p1; ++p) {
            size_t base = b_off + (size_t)p * 512;
            float v0 = float(x[base + c0]);
            float v1 = float(x[base + c1]);
            s0 += v0; q0 += v0 * v0;
            s1 += v1; q1 += v1 * v1;
        }
        s0 += simd_shuffle_xor(s0, 1); s0 += simd_shuffle_xor(s0, 2);
        s0 += simd_shuffle_xor(s0, 4); s0 += simd_shuffle_xor(s0, 8);
        q0 += simd_shuffle_xor(q0, 1); q0 += simd_shuffle_xor(q0, 2);
        q0 += simd_shuffle_xor(q0, 4); q0 += simd_shuffle_xor(q0, 8);
        s1 += simd_shuffle_xor(s1, 1); s1 += simd_shuffle_xor(s1, 2);
        s1 += simd_shuffle_xor(s1, 4); s1 += simd_shuffle_xor(s1, 8);
        q1 += simd_shuffle_xor(q1, 1); q1 += simd_shuffle_xor(q1, 2);
        q1 += simd_shuffle_xor(q1, 4); q1 += simd_shuffle_xor(q1, 8);
        if ((c0 & 15) == 0) {
            tg_sum[g0] = s0; tg_sq[g0] = q0;
            tg_sum[g1] = s1; tg_sq[g1] = q1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < 32) {
        size_t out_idx = ((size_t)b * NB + blk) * 64 + tid * 2;
        partial[out_idx]     = tg_sum[tid];
        partial[out_idx + 1] = tg_sq[tid];
    }
"""

_GN32_APPLY_SRC = """
    // Coalesced NHWC GroupNorm(32) apply + optional SiLU.
    // Grid: (B * NB * 256, 1, 1), threadgroup: (256, 1, 1).
    uint tg = threadgroup_position_in_grid.x;
    uint b = tg / NB;
    uint blk = tg % NB;
    uint tid = thread_index_in_threadgroup;

    threadgroup float s_mean[32];
    threadgroup float s_istd[32];

    // Cooperative reduction of NB partial sums (tiny: <= 256 blocks * 32 groups)
    if (tid < 32) {
        float sum = 0.0f, sq = 0.0f;
        size_t base = (size_t)b * NB * 64 + tid * 2;
        for (uint k = 0; k < NB; ++k) {
            sum += partial[base + (size_t)k * 64];
            sq  += partial[base + (size_t)k * 64 + 1];
        }
        float inv_m = 1.0f / float((size_t)N * (C / 32));
        float mean = sum * inv_m;
        float var = max(sq * inv_m - mean * mean, 0.0f);
        s_mean[tid] = mean;
        s_istd[tid] = metal::precise::rsqrt(var + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint pix_per_blk = (uint(N) + uint(NB) - 1u) / uint(NB);
    uint p0 = blk * pix_per_blk;
    uint p1 = min(p0 + pix_per_blk, uint(N));
    size_t b_off = (size_t)b * N * C;

    if (C == 128) {
        uint c = tid & 127;
        uint half_idx = tid >> 7;
        uint g = c >> 2;
        float m = s_mean[g];
        float s = s_istd[g] * float(w[c]);
        float bv = float(bias[c]);
        for (uint p = p0 + half_idx; p < p1; p += 2) {
            size_t idx = b_off + (size_t)p * 128 + c;
            float v = (float(x[idx]) - m) * s + bv;
            if (DO_SILU) v = v / (1.0f + metal::exp(-v));
            y[idx] = T(v);
        }
    } else if (C == 256) {
        uint c = tid;
        uint g = c >> 3;
        float m = s_mean[g];
        float s = s_istd[g] * float(w[c]);
        float bv = float(bias[c]);
        for (uint p = p0; p < p1; ++p) {
            size_t idx = b_off + (size_t)p * 256 + c;
            float v = (float(x[idx]) - m) * s + bv;
            if (DO_SILU) v = v / (1.0f + metal::exp(-v));
            y[idx] = T(v);
        }
    } else {
        uint c0 = tid;
        uint c1 = tid + 256;
        uint g0 = c0 >> 4;
        uint g1 = c1 >> 4;
        float m0 = s_mean[g0], s0 = s_istd[g0] * float(w[c0]), b0 = float(bias[c0]);
        float m1 = s_mean[g1], s1 = s_istd[g1] * float(w[c1]), b1 = float(bias[c1]);
        for (uint p = p0; p < p1; ++p) {
            size_t base = b_off + (size_t)p * 512;
            float v0 = (float(x[base + c0]) - m0) * s0 + b0;
            float v1 = (float(x[base + c1]) - m1) * s1 + b1;
            if (DO_SILU) {
                v0 = v0 / (1.0f + metal::exp(-v0));
                v1 = v1 / (1.0f + metal::exp(-v1));
            }
            y[base + c0] = T(v0);
            y[base + c1] = T(v1);
        }
    }
"""

_GN32_REDUCE_KERNEL = None
_GN32_APPLY_KERNEL = None


def _get_gn32_kernels():
    global _GN32_REDUCE_KERNEL, _GN32_APPLY_KERNEL
    if _GN32_REDUCE_KERNEL is None and mx.metal.is_available() and mx.default_device() == mx.gpu:
        _GN32_REDUCE_KERNEL = mx.fast.metal_kernel(
            name="nhwc_gn32_reduce",
            input_names=["x"],
            output_names=["partial"],
            source=_GN32_REDUCE_SRC,
            ensure_row_contiguous=True,
        )
        _GN32_APPLY_KERNEL = mx.fast.metal_kernel(
            name="nhwc_gn32_apply",
            input_names=["x", "partial", "w", "bias"],
            output_names=["y"],
            source=_GN32_APPLY_SRC,
            ensure_row_contiguous=True,
        )
    return _GN32_REDUCE_KERNEL, _GN32_APPLY_KERNEL


def fused_nhwc_groupnorm32(
    x: mx.array,
    weight: mx.array,
    bias: mx.array,
    apply_silu: bool = True,
) -> mx.array:
    """Zero-transpose 100%-coalesced NHWC GroupNorm(32) (+ optional SiLU) for C in {128, 256, 512}."""
    B, H, W, C = x.shape
    if C not in (128, 256, 512) or not mx.metal.is_available() or mx.default_device() != mx.gpu:
        xg = x.reshape(B, H * W, 32, C // 32).swapaxes(1, 2).reshape(B * 32, H * W * (C // 32))
        yn = mx.fast.layer_norm(xg, None, None, 1e-6)
        out = yn.reshape(B, 32, H * W, C // 32).swapaxes(1, 2).reshape(B, H, W, C) * weight + bias
        return (out * mx.sigmoid(out)) if apply_silu else out

    N = H * W
    # Choose enough threadgroups to saturate 10-80 GPU cores while keeping reduction tiny (<=256)
    nb = min(256, max(16, (N + 255) // 256))
    nb = min(nb, N)
    red_k, app_k = _get_gn32_kernels()
    (partial,) = red_k(
        inputs=[x],
        template=[("N", N), ("C", C), ("NB", nb)],
        output_shapes=[(B, nb, 32, 2)],
        output_dtypes=[mx.float32],
        grid=(B * nb * 256, 1, 1),
        threadgroup=(256, 1, 1),
    )
    (y,) = app_k(
        inputs=[x, partial, weight, bias],
        template=[("T", x.dtype), ("N", N), ("C", C), ("NB", nb), ("DO_SILU", 1 if apply_silu else 0)],
        output_shapes=[x.shape],
        output_dtypes=[x.dtype],
        grid=(B * nb * 256, 1, 1),
        threadgroup=(256, 1, 1),
    )
    return y

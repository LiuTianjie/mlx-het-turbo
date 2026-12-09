"""Unit tests for v0.4.0 Apple Silicon heterogeneous SDK, adapters, ComfyUI nodes & CLI."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from PIL import Image

from mlx_het_turbo.adapters import ADAPTER_REGISTRY, FLUX1_SCHNELL_SPEC, Flux1TurboAdapter
from mlx_het_turbo.core.chip import detect_chip_profile, parse_chip_profile
from mlx_het_turbo.core.llm_prefill import HetLLMPrefillBlock, SwiGLUMLP, plan_ane_token_chunks
from mlx_het_turbo.core.lora import HetLoRAOverlay, LoRAPair
from mlx_het_turbo.core.tuner import AutoNashProfile, load_calibrated_profile, profile_cache_path, solve_nash_ratios


def test_parse_chip_profile_m1_through_m6():
    m1 = parse_chip_profile("Apple M1", "applegpu_g13g", 16 * 1024**3)
    assert (m1.generation, m1.tier, m1.has_gpu_nax, m1.has_dual_ane, m1.prefers_mil) == (1, "base", False, False, False)

    m3_max = parse_chip_profile("Apple M3 Max", "applegpu_g15s", 36 * 1024**3)
    assert (m3_max.generation, m3_max.tier, m3_max.has_gpu_nax, m3_max.has_dual_ane, m3_max.prefers_mil) == (
        3, "max", False, False, False
    )

    m4 = parse_chip_profile("Apple M4", "applegpu_g16g", 16 * 1024**3)
    assert (m4.generation, m4.tier, m4.has_gpu_nax, m4.has_dual_ane, m4.prefers_mil) == (4, "base", False, False, True)
    qkv_r, ffn_r, en512 = m4.default_ane_ratios(use_bf16=False)
    assert qkv_r > 0.75 and ffn_r > 0.80 and en512 is True

    m5 = parse_chip_profile("Apple M5", "applegpu_g17g", 16 * 1024**3)
    assert (m5.generation, m5.tier, m5.has_gpu_nax, m5.has_dual_ane, m5.prefers_mil, m5.prefer_bf16_for_nax) == (
        5, "base", True, False, True, False
    )

    m5_pro = parse_chip_profile("Apple M5 Pro", "applegpu_g17p", 24 * 1024**3)
    assert (m5_pro.generation, m5_pro.tier, m5_pro.has_gpu_nax, m5_pro.prefer_bf16_for_nax) == (5, "pro", True, True)

    m6 = parse_chip_profile("Apple M6", "applegpu_g18g", 32 * 1024**3)
    assert (m6.generation, m6.tier, m6.has_gpu_nax, m6.has_dual_ane, m6.prefers_mil, m6.prefer_bf16_for_nax) == (
        6, "base", True, True, True, True
    )
    assert "Dual-16c-ANE" in m6.label and "GPU-NAX" in m6.label

    m6_ultra = parse_chip_profile("Apple M6 Ultra", "applegpu_g18d", 256 * 1024**3)
    assert (m6_ultra.generation, m6_ultra.tier, m6_ultra.has_dual_ane) == (6, "ultra", True)


def test_solve_nash_ratios_and_profile_persistence(tmp_path: Path, monkeypatch):
    # M4-like: weak GPU (3.0 TF), strong MIL ANE (15.6 TF) -> ANE dominates (~84%)
    r_qkv_m4, r_ffn_m4 = solve_nash_ratios(gpu_tflops=3.0, ane_qkv_tflops=14.9, ane_ffn_tflops=15.6)
    assert 0.78 <= r_qkv_m4 <= 0.84
    assert 0.82 <= r_ffn_m4 <= 0.88

    # M5-like: strong GPU-NAX (11.7 TF) + strong MIL ANE (16.0 TF) -> balanced ~57-62%
    r_qkv_m5, r_ffn_m5 = solve_nash_ratios(gpu_tflops=11.7, ane_qkv_tflops=15.0, ane_ffn_tflops=16.0)
    assert 0.50 <= r_qkv_m5 <= 0.62
    assert 0.56 <= r_ffn_m5 <= 0.68

    # Cache round-trip matching live host
    host = detect_chip_profile()
    prof_path = tmp_path / "chip_profile.json"
    monkeypatch.setenv("MLX_HET_PROFILE_PATH", str(prof_path))
    assert profile_cache_path() == prof_path

    sample = AutoNashProfile(
        schema_version=1,
        device_name=host.device_name,
        architecture=host.architecture,
        generation=host.generation,
        tier=host.tier,
        memory_gb=host.memory_gb,
        ane_format="mlprogram_sram_chunked",
        gpu_bf16_tflops=10.0,
        gpu_q8_tflops=7.0,
        ane_qkv_tflops=12.0,
        ane_ffn_tflops=14.0,
        dual_ane_speedup=1.0,
        dual_ane_recommended=False,
        bf16_qkv_ane_frac=0.545,
        bf16_ffn_ane_frac=0.623,
        q8_qkv_ane_frac=0.632,
        q8_ffn_ane_frac=0.702,
        enable_512=True,
        calibrated_at=1700000000,
        calibration_s=2.5,
    )
    prof_path.write_text(json.dumps(sample.__dict__), encoding="utf-8")
    loaded = load_calibrated_profile(host)
    assert loaded is not None
    assert loaded.ratios_for(use_bf16=True) == (0.545, 0.623, True)
    assert loaded.ratios_for(use_bf16=False) == (0.632, 0.702, True)


def test_het_lora_overlay_exact_and_safetensors(tmp_path: Path):
    mx.random.seed(123)
    c_in, c_out, rank = 64, 96, 8
    x = mx.random.normal((1, 12, c_in)).astype(mx.float32)
    base = mx.random.normal((1, 12, c_out)).astype(mx.float32)
    a = mx.random.normal((rank, c_in)).astype(mx.float32) * 0.1
    b = mx.random.normal((c_out, rank)).astype(mx.float32) * 0.1
    mx.eval(x, base, a, b)

    overlay = HetLoRAOverlay()
    overlay.add_pair("layers.0.feed_forward.w2", a, b, scale=0.75)
    y_overlay = overlay.apply("layers.0.feed_forward.w2", x, base)
    y_ref = base + ((x @ a.T) @ b.T) * 0.75
    mx.eval(y_overlay, y_ref)
    max_diff = float(mx.max(mx.abs(y_overlay - y_ref)).item())
    assert max_diff < 1e-4

    # Save and reload via safetensors (lora_down / lora_up naming)
    st_path = tmp_path / "test_adapter.safetensors"
    mx.save_safetensors(
        str(st_path),
        {
            "layers.0.feed_forward.w2.lora_down.weight": a,
            "layers.0.feed_forward.w2.lora_up.weight": b,
            "layers.0.feed_forward.w2.alpha": mx.array(6.0, dtype=mx.float32),
        },
    )
    loaded = HetLoRAOverlay()
    assert loaded.load_safetensors(st_path, strength=1.0, dtype=mx.float32) == 1
    y_loaded = loaded.apply("layers.0.feed_forward.w2", x, base)
    mx.eval(y_loaded)
    assert float(mx.max(mx.abs(y_loaded - y_ref)).item()) < 1e-4


def test_het_llm_prefill_decode_bypass_and_chunk_planner():
    mlp = SwiGLUMLP(c_in=64, c_hid=128, bias=False)
    blk = HetLLMPrefillBlock(mlp=mlp, ane_pool=None, ane_shapes=(512, 1024), min_prefill_tokens=512, use_bf16_gpu=False)
    x_decode = mx.random.normal((1, 1, 64)).astype(mx.float32)
    y_ref = mlp(x_decode)
    y_blk = blk(x_decode)
    mx.eval(y_ref, y_blk)
    assert blk.last_dispatch["used_ane"] is False
    assert float(mx.max(mx.abs(y_ref - y_blk)).item()) < 1e-5

    chunks = plan_ane_token_chunks(seq_len=2048, target_ane=1536, ane_shapes=(512, 768, 1024, 1536))
    assert sum(chunks) == 1536
    chunks_dual = plan_ane_token_chunks(
        seq_len=2048, target_ane=1536, ane_shapes=(512, 768, 1024, 1536), prefer_dual=True
    )
    assert len(chunks_dual) >= 2 and sum(chunks_dual) <= 1920


def test_flux1_adapter_registered_and_spec():
    assert FLUX1_SCHNELL_SPEC.id == "flux1-schnell-turbo"
    assert ADAPTER_REGISTRY["flux1-schnell-turbo"] is Flux1TurboAdapter
    assert len(FLUX1_SCHNELL_SPEC.presets) >= 2


def test_comfyui_custom_nodes_png_decode():
    repo_root = Path(__file__).resolve().parents[1]
    integrations_dir = str(repo_root / "integrations")
    if integrations_dir not in sys.path:
        sys.path.insert(0, integrations_dir)
    import comfyui_mlx_het_turbo as comfy
    from comfyui_mlx_het_turbo.nodes import decode_png_to_comfy_image

    assert "MLXHetTurboGenerate" in comfy.NODE_CLASS_MAPPINGS
    assert "MLXHetTurboStatus" in comfy.NODE_CLASS_MAPPINGS

    buf = io.BytesIO()
    Image.new("RGBA", (32, 24), color=(128, 64, 255, 255)).save(buf, format="PNG")
    tensor = decode_png_to_comfy_image(buf.getvalue())
    arr = np.asarray(tensor)
    assert arr.shape == (1, 24, 32, 3)
    assert arr.dtype == np.float32
    assert 0.0 <= float(arr.min()) and float(arr.max()) <= 1.0


def test_cli_doctor_runs_cleanly(capsys):
    from mlx_het_turbo import __version__
    from mlx_het_turbo.cli import _run_doctor

    repo_root = Path(__file__).resolve().parents[1]
    _run_doctor(repo_root)
    out = capsys.readouterr().out
    assert f"mlx-het-turbo v{__version__}" in out
    assert "Swift Bridge" in out
    assert "Video-Policy" in out
    assert "minimax-h3-turbo" in out
    assert "flux1-schnell-turbo" in out

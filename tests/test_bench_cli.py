"""Unit tests for reproducible `mlx-het-turbo bench` CLI, VM swap probes, and NumPy PSNR/SSIM."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from mlx_het_turbo.bench_cli import (
    compute_psnr_ssim,
    compute_vm_delta,
    describe_auto_tier,
    format_benchmark_table,
    format_vm_probe_line,
    load_summary_records,
    normalize_models_arg,
    parse_presets_arg,
    parse_size_to_gb,
    parse_sizes_arg,
    parse_top_vm,
    parse_vm_stat,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

SAMPLE_VM_STAT_BEFORE = """Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                                    84200.
Pages active:                                 620000.
Pages inactive:                               510000.
Pages speculative:                             15800.
Pages throttled:                                   0.
Pages wired down:                             420000.
Pages purgeable:                                3200.
"Translation faults":                     9812345678.
Pages stored in compressor:                   180000.
Pages occupied by compressor:                  48000.
Pageins:                                   981283000.
Pageouts:                                    1345445.
Swapins:                                    34265345.
Swapouts:                                   48493014.
"""

SAMPLE_VM_STAT_AFTER = """Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                                    32100.
Pages active:                                 880000.
Pages inactive:                               520000.
Pages speculative:                             10400.
Pages throttled:                                   0.
Pages wired down:                             512000.
Pages purgeable:                                3100.
"Translation faults":                     9812999999.
Pages stored in compressor:                   180000.
Pages occupied by compressor:                  48000.
Pageins:                                   981290100.
Pageouts:                                    1345445.
Swapins:                                    34265345.
Swapouts:                                   48493014.
"""

SAMPLE_TOP_HEADER = """Processes: 564 total, 3 running, 561 sleeping, 4747 threads
Load Avg: 2.11, 2.04, 1.98
CPU usage: 12.10% user, 8.40% sys, 79.50% idle
PhysMem: 34G used (8775M wired, 1795M compressor), 2048M unused.
VM: 293T vsize, 6144M framework vsize, 34265377(0) swapins, 48493014(0) swapouts.
"""


def _cli_bin() -> str:
    cand = Path(sys.executable).resolve().parent / "mlx-het-turbo"
    return str(cand) if cand.exists() else sys.executable


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    cand = Path(sys.executable).resolve().parent / "mlx-het-turbo"
    cmd = [str(cand), *args] if cand.exists() else [sys.executable, "-m", "mlx_het_turbo.cli", *args]
    return subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=20, check=False)


def test_bench_cli_help_exposes_all_flags():
    proc = _run_cli("bench", "--help")
    assert proc.returncode == 0, proc.stderr
    for flag in (
        "--model",
        "--sizes",
        "--preset",
        "--seed",
        "--compare-stock",
        "--json-out",
        "--summary-only",
        "--json-in",
    ):
        assert flag in proc.stdout


def test_bench_cli_summary_only_formats_isolated_jsons_without_model_load():
    z_json = REPO_ROOT / "benchmarks" / "results" / "isolated_zimage_bf16.json"
    q_json = REPO_ROOT / "benchmarks" / "results" / "isolated_qwen21_bf16.json"
    assert z_json.exists() and q_json.exists()

    proc = _run_cli("bench", "--summary-only", "--json-in", str(z_json), str(q_json))
    assert proc.returncode == 0, proc.stderr
    out = proc.stdout
    assert "Reproducible Heterogeneous Apple Silicon Benchmark Suite" in out
    assert "Auto-Tier" in out
    assert "stream_text=" in out
    assert "z-image-turbo" in out
    assert "qwen-image-2.1-turbo" in out
    # Spot-check ground-truth numbers from isolated_zimage_bf16.json & isolated_qwen21_bf16.json
    for expected in ("6.21", "13.72", "12.12", "17.93", "27.23", "52.19", "13.83", "14.29", "20.89", "55.37"):
        assert expected in out
    assert "12.39 TFLOPS" in out
    assert "7.32 TFLOPS" in out
    assert "61.3 dB PSNR" in out


def test_load_summary_records_for_zimage_qwen21_and_custom_json_out(tmp_path: Path):
    z_model, z_rows, _ = load_summary_records(REPO_ROOT / "benchmarks" / "results" / "isolated_zimage_bf16.json")
    assert z_model == "z-image-turbo"
    assert len(z_rows) == 7
    row_768_fast = next(r for r in z_rows if r["size"] == "768x768" and r["preset"] == "fast")
    assert row_768_fast["steps"] == "4/4"
    assert row_768_fast["warm_total_s"] == pytest.approx(12.117)
    assert row_768_fast["steady_step_s"] == pytest.approx(2.80)
    assert row_768_fast["ssim"] == pytest.approx(0.9771)

    q_model, q_rows, _ = load_summary_records(REPO_ROOT / "benchmarks" / "results" / "isolated_qwen21_bf16.json")
    assert q_model == "qwen-image-2.1-turbo"
    assert len(q_rows) == 7
    row_512_fast = next(r for r in q_rows if r["size"] == "512x512" and r["preset"] == "fast")
    assert row_512_fast["steps"] == "4/8"
    assert row_512_fast["ssim"] == pytest.approx(0.9110)

    # Verify round-trip compatibility with `bench --json-out` schema
    custom_file = tmp_path / "custom_bench.json"
    custom_file.write_text(
        json.dumps(
            {
                "model": "z-image-turbo",
                "vm_delta": {"compressor_delta_gb": 0.0, "swapins_delta": 0, "swapouts_delta": 0},
                "results": {
                    "768_fast": {
                        "cold_total_s": 12.5,
                        "cold_text_s": 0.45,
                        "warm_total_s": 12.1,
                        "warm_dit_s": 11.35,
                        "warm_vae_s": 0.75,
                        "per_step_s": [2.80, 2.81, 2.85, 2.84],
                        "peak_memory_gb": 15.89,
                        "speedup": 3.60,
                        "psnr_db": 32.44,
                        "ssim": 0.9771,
                        "backend": "Metal BF16 + ANE (QKV+FFN, 30L)",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    c_model, c_rows, c_meta = load_summary_records(custom_file)
    assert c_model == "z-image-turbo"
    assert len(c_rows) == 1
    assert c_meta["vm_delta"]["swapouts_delta"] == 0
    table = format_benchmark_table("Custom Run", c_rows)
    assert "3.60x" in table and "32.44dB" in table


def test_pure_numpy_psnr_ssim_has_zero_torch_imports():
    src_path = REPO_ROOT / "src" / "mlx_het_turbo" / "bench_cli.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".")[0])
    assert "torch" not in imported_roots

    rng = np.random.default_rng(2026)
    base = rng.integers(16, 240, size=(64, 64, 3), dtype=np.uint8)

    # Identical arrays -> capped 99.99 dB & exact 1.0000 SSIM
    psnr_eq, ssim_eq = compute_psnr_ssim(base, base.copy())
    assert psnr_eq == 99.99
    assert ssim_eq == 1.0

    # Verify in a clean Python process that importing bench_cli + running compute_psnr_ssim never loads torch
    clean_check = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, numpy as np; "
                "from mlx_het_turbo.bench_cli import compute_psnr_ssim; "
                "a = np.zeros((16, 16, 3), dtype=np.uint8); "
                "assert compute_psnr_ssim(a, a) == (99.99, 1.0); "
                "assert 'torch' not in sys.modules"
            ),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert clean_check.returncode == 0, clean_check.stderr

    # Uniform +1 LSB shift -> MSE = 1.0 -> PSNR = 20*log10(255) = 48.13 dB, SSIM ~ 1.0
    plus_one = (base.astype(np.int16) + 1).astype(np.uint8)
    psnr_1lsb, ssim_1lsb = compute_psnr_ssim(base, plus_one)
    assert psnr_1lsb == pytest.approx(48.13, abs=0.02)
    assert ssim_1lsb >= 0.9995

    # Heavy uncorrelated image -> low PSNR and low SSIM
    noisy = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    psnr_bad, ssim_bad = compute_psnr_ssim(base, noisy)
    assert psnr_bad < 12.0
    assert ssim_bad < 0.15

    # 2D grayscale support + shape mismatch guard
    gray_psnr, gray_ssim = compute_psnr_ssim(base[..., 0], plus_one[..., 0])
    assert gray_psnr == pytest.approx(48.13, abs=0.02)
    assert gray_ssim >= 0.9995
    with pytest.raises(ValueError, match="shape mismatch"):
        compute_psnr_ssim(base, base[:32, :32])


def test_vm_stat_and_top_swap_delta_parsing():
    snap_before = parse_vm_stat(SAMPLE_VM_STAT_BEFORE, label="Before Load")
    snap_after = parse_vm_stat(SAMPLE_VM_STAT_AFTER, label="After Bench")

    assert snap_before.page_size == 16384
    assert snap_before.swapins == 34265345
    assert snap_before.swapouts == 48493014
    # 48,000 * 16384 / 1024^3 = 0.7324 GB
    assert snap_before.compressor_gb == pytest.approx(0.73, abs=0.01)

    delta_zero = compute_vm_delta(snap_before, snap_after)
    assert delta_zero.swapins_delta == 0
    assert delta_zero.swapouts_delta == 0
    assert delta_zero.compressor_delta_gb == 0.0
    assert delta_zero.zero_swap_verified is True

    formatted = format_vm_probe_line(snap_after, baseline=snap_before)
    assert "[After Bench]" in formatted
    assert "swapouts delta = 0 (ZERO-SWAP)" in formatted

    # Non-zero swapout must flip zero_swap_verified to False
    swapped_raw = SAMPLE_VM_STAT_AFTER.replace("48493014.", "48493100.")
    snap_swapped = parse_vm_stat(swapped_raw, label="After Swap")
    delta_bad = compute_vm_delta(snap_before, snap_swapped)
    assert delta_bad.swapouts_delta == 86
    assert delta_bad.zero_swap_verified is False

    # Verify macOS `top -l 1 -n 0` PhysMem & VM line parser
    assert parse_size_to_gb("34G") == pytest.approx(34.0)
    assert parse_size_to_gb("2048M") == pytest.approx(2.0)
    top_snap = parse_top_vm(SAMPLE_TOP_HEADER, label="Top Probe")
    assert top_snap.phys_used_gb == pytest.approx(34.0)
    assert top_snap.phys_unused_gb == pytest.approx(2.0)
    assert top_snap.wired_gb == pytest.approx(8775.0 / 1024.0, abs=0.02)
    assert top_snap.compressor_gb == pytest.approx(1795.0 / 1024.0, abs=0.02)
    assert top_snap.swapins == 34265377
    assert top_snap.swapouts == 48493014


def test_cli_parsers_and_auto_tier_descriptions(monkeypatch):
    assert parse_sizes_arg("512,768,1024") == [(512, 512), (768, 768), (1024, 1024)]
    assert parse_sizes_arg("768x1024,1024x768") == [(768, 1024), (1024, 768)]
    with pytest.raises(ValueError):
        parse_sizes_arg("513")

    assert parse_presets_arg("fast,exact") == ["fast", "exact"]
    assert parse_presets_arg("all") == ["fast", "balanced", "exact"]
    assert normalize_models_arg(None, summary_only=True) == ["z-image-turbo", "qwen-image-2.1-turbo"]
    assert normalize_models_arg(None, summary_only=False) == ["z-image-turbo"]
    assert normalize_models_arg("qwen21") == ["qwen-image-2.1-turbo"]

    monkeypatch.setenv("MLX_HET_BF16_DIT", "0")
    monkeypatch.setenv("MLX_HET_STREAM_TEXT", "1")
    monkeypatch.setenv("MLX_HET_ANE_WINDOW", "2")
    compact = describe_auto_tier(16.0, "zimage")
    assert "Compact Entry Tier" in compact["tier"]
    assert compact["use_bf16_dit"] is False and compact["ane_window_size"] == 2

    monkeypatch.setenv("MLX_HET_BF16_DIT", "1")
    monkeypatch.setenv("MLX_HET_STREAM_TEXT", "0")
    monkeypatch.setenv("MLX_HET_ANE_WINDOW", "32")
    ultra = describe_auto_tier(128.0, "qwen21")
    assert "Flagship Workstation Tier" in ultra["tier"]
    assert ultra["stream_text_encoder"] is False and ultra["ane_window_size"] == 32


def test_pixel_diff_proof_asset_dimensions():
    proof_png = REPO_ROOT / "docs" / "assets" / "pixel_diff_proof.png"
    assert proof_png.exists()
    with Image.open(proof_png) as img:
        assert img.size == (1600, 560)
        assert img.mode == "RGB"

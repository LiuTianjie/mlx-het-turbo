"""Unit tests for automatic local, custom, and Hugging Face Hub cache model discovery."""

from __future__ import annotations

from pathlib import Path

from mlx_het_turbo.adapters.base import resolve_model_path


def test_resolve_prefers_local_models_root(tmp_path: Path, monkeypatch) -> None:
    models_root = tmp_path / "models"
    local_dir = models_root / "z-image-turbo-mflux-q8"
    local_dir.mkdir(parents=True)

    custom_root = tmp_path / "custom"
    (custom_root / "z-image-turbo-mflux-q8" / "transformer").mkdir(parents=True)
    monkeypatch.setenv("MLX_HET_TURBO_MODELS_DIR", str(custom_root))

    resolved, source = resolve_model_path(
        "z-image-turbo-mflux-q8",
        "mflux-community/z-image-turbo-mflux-q8",
        models_root,
    )
    assert resolved == local_dir
    assert source == "local"


def test_resolve_uses_custom_models_dir_env(tmp_path: Path, monkeypatch) -> None:
    models_root = tmp_path / "models"
    models_root.mkdir()

    custom_root = tmp_path / "external_weights"
    target = custom_root / "FLUX.1-schnell-8bit"
    (target / "transformer").mkdir(parents=True)
    monkeypatch.setenv("MLX_HET_TURBO_MODELS_DIR", str(custom_root))
    monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(tmp_path / "empty_hf"))

    resolved, source = resolve_model_path(
        "flux1-schnell-mflux-q8",
        "mflux-community/FLUX.1-schnell-8bit",
        models_root,
    )
    assert resolved == target
    assert source == "custom"


def test_resolve_finds_hf_cache_via_refs_main(tmp_path: Path, monkeypatch) -> None:
    models_root = tmp_path / "models"
    models_root.mkdir()
    monkeypatch.delenv("MLX_HET_TURBO_MODELS_DIR", raising=False)

    hub = tmp_path / "hf_hub"
    repo_dir = hub / "models--mflux-community--z-image-turbo-mflux-q8"
    sha = "abcdef1234567890"
    snap = repo_dir / "snapshots" / sha
    (snap / "transformer").mkdir(parents=True)
    refs = repo_dir / "refs"
    refs.mkdir(parents=True)
    (refs / "main").write_text(f"{sha}\n", encoding="utf-8")

    monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(hub))

    resolved, source = resolve_model_path(
        "z-image-turbo-mflux-q8",
        "mflux-community/z-image-turbo-mflux-q8",
        models_root,
    )
    assert resolved == snap
    assert source == "hf_cache"


def test_resolve_ignores_empty_hf_snapshot_and_returns_missing(tmp_path: Path, monkeypatch) -> None:
    models_root = tmp_path / "models"
    models_root.mkdir()
    monkeypatch.delenv("MLX_HET_TURBO_MODELS_DIR", raising=False)

    hub = tmp_path / "hf_hub"
    empty_snap = hub / "models--OsaurusAI--Qwen-Image-2.1-Turbo-mflux-8bit" / "snapshots" / "empty000"
    empty_snap.mkdir(parents=True)
    monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(hub))

    resolved, source = resolve_model_path(
        "Qwen-Image-2.1-Turbo-mflux-8bit",
        "OsaurusAI/Qwen-Image-2.1-Turbo-mflux-8bit",
        models_root,
    )
    assert resolved is None
    assert source == "missing"

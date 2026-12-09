"""Unit tests for automatic local, custom, and Hugging Face Hub cache model discovery."""

from __future__ import annotations

import json
from pathlib import Path

from mlx_het_turbo.adapters.base import resolve_model_path


def _populate_complete_mflux_dir(root: Path) -> None:
    for comp in ("transformer", "vae", "text_encoder"):
        cdir = root / comp
        cdir.mkdir(parents=True, exist_ok=True)
        (cdir / "0.safetensors").write_bytes(b"weights")


def test_resolve_prefers_local_models_root(tmp_path: Path, monkeypatch) -> None:
    models_root = tmp_path / "models"
    local_dir = models_root / "z-image-turbo-mflux-q8"
    _populate_complete_mflux_dir(local_dir)

    custom_root = tmp_path / "custom"
    _populate_complete_mflux_dir(custom_root / "z-image-turbo-mflux-q8")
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
    _populate_complete_mflux_dir(target)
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
    _populate_complete_mflux_dir(snap)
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


def test_resolve_rejects_incomplete_hf_snapshot_with_empty_transformer(tmp_path: Path, monkeypatch) -> None:
    """Interrupted download (text_encoder done, transformer empty, vae missing) must NOT report as downloaded."""
    models_root = tmp_path / "models"
    models_root.mkdir()
    monkeypatch.delenv("MLX_HET_TURBO_MODELS_DIR", raising=False)

    hub = tmp_path / "hf_hub"
    repo_dir = hub / "models--mflux-community--z-image-turbo-mflux-q8"
    sha = "partial123456"
    snap = repo_dir / "snapshots" / sha
    (snap / "text_encoder").mkdir(parents=True)
    (snap / "text_encoder" / "0.safetensors").write_bytes(b"ok")
    (snap / "transformer").mkdir(parents=True)  # Empty directory!
    refs = repo_dir / "refs"
    refs.mkdir(parents=True)
    (refs / "main").write_text(f"{sha}\n", encoding="utf-8")
    monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(hub))

    resolved, source = resolve_model_path(
        "z-image-turbo-mflux-q8",
        "mflux-community/z-image-turbo-mflux-q8",
        models_root,
    )
    assert resolved is None
    assert source == "missing"


def test_resolve_rejects_missing_index_shard(tmp_path: Path, monkeypatch) -> None:
    models_root = tmp_path / "models"
    local_dir = models_root / "Qwen-Image-2.1-Turbo-mflux-8bit"
    _populate_complete_mflux_dir(local_dir)
    # Index declares shard 1.safetensors which is missing
    (local_dir / "transformer" / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "0.safetensors", "b": "1.safetensors"}}),
        encoding="utf-8",
    )
    monkeypatch.delenv("MLX_HET_TURBO_MODELS_DIR", raising=False)
    monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(tmp_path / "empty_hf"))

    resolved, source = resolve_model_path(
        "Qwen-Image-2.1-Turbo-mflux-8bit",
        "OsaurusAI/Qwen-Image-2.1-Turbo-mflux-8bit",
        models_root,
    )
    assert resolved is None
    assert source == "missing"

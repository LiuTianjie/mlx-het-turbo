"""Unified adapter protocol and data models for multi-model inference."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Any, Callable, Literal
from PIL import Image


def _hf_hub_cache_dir() -> Path:
    """Return the active Hugging Face Hub cache directory."""
    hub_env = os.environ.get("HUGGINGFACE_HUB_CACHE", "").strip()
    if hub_env:
        return Path(hub_env).expanduser()
    hf_home = os.environ.get("HF_HOME", "").strip()
    if hf_home:
        return Path(hf_home).expanduser() / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


import json


def _component_weights_complete(comp_dir: Path) -> bool:
    """Verify a model component directory (`transformer`, `vae`, `text_encoder`, etc.) has all weight shards."""
    if not comp_dir.is_dir():
        return False
    index_path = comp_dir / "model.safetensors.index.json"
    if index_path.is_file():
        try:
            payload = json.loads(index_path.read_text(encoding="utf-8"))
            weight_map = payload.get("weight_map")
            if isinstance(weight_map, dict) and weight_map:
                shards = {str(v).strip() for v in weight_map.values() if v}
                if not shards:
                    return False
                for shard in shards:
                    shard_path = comp_dir / shard
                    if not shard_path.is_file() or shard_path.stat().st_size <= 0:
                        return False
                return True
        except (OSError, ValueError, TypeError):
            return False
    try:
        has_weights = False
        for child in comp_dir.iterdir():
            if child.name.endswith(".incomplete"):
                return False
            if child.suffix == ".safetensors" and child.is_file():
                try:
                    if child.stat().st_size > 0:
                        has_weights = True
                except OSError:
                    continue
        return has_weights
    except OSError:
        return False


def _looks_like_model_snapshot(path: Path) -> bool:
    """Return True ONLY when `path` is a complete, loadable Hugging Face / mflux weight snapshot."""
    if not path.is_dir():
        return False
    # 1. Split Comfy/MiniMax-H3 layout (`diffusion_models` + `vae` + `text_encoders`)
    if (path / "diffusion_models").is_dir():
        return (
            _component_weights_complete(path / "diffusion_models")
            and _component_weights_complete(path / "vae")
            and _component_weights_complete(path / "text_encoders")
        )
    # 2. Standard mflux / Diffusers layout (`transformer` + `vae` + `text_encoder[_2]`)
    has_diffusers_layout = any(
        (path / d).is_dir() for d in ("transformer", "vae", "text_encoder", "text_encoder_2", "tokenizer")
    )
    if has_diffusers_layout:
        has_te = _component_weights_complete(path / "text_encoder") or _component_weights_complete(path / "text_encoder_2")
        return (
            _component_weights_complete(path / "transformer")
            and _component_weights_complete(path / "vae")
            and has_te
        )
    # 3. Single flat safetensors directory fallback
    return _component_weights_complete(path)


def resolve_model_path(
    local_dir: str,
    hf_repo: str,
    models_root: Path,
) -> tuple[Path | None, str]:
    """Locate existing complete model weights without duplicating downloads.

    Search order:
      1. `<models_root>/<local_dir>` (`"local"`)
      2. Colon-separated directories in `MLX_HET_TURBO_MODELS_DIR` (`"custom"`)
      3. Standard Hugging Face Hub cache (`~/.cache/huggingface/hub/models--<org>--<repo>/snapshots/...`, `"hf_cache"`)

    Returns `(resolved_path, source_label)` where `source_label` is one of
    `"local"`, `"custom"`, `"hf_cache"`, or `"missing"`.
    """
    local_candidate = models_root / local_dir
    if local_candidate.is_dir() and _looks_like_model_snapshot(local_candidate):
        return local_candidate, "local"

    repo_leaf = hf_repo.split("/")[-1] if hf_repo else ""
    custom_env = os.environ.get("MLX_HET_TURBO_MODELS_DIR", "").strip()
    if custom_env:
        for raw in custom_env.split(os.pathsep):
            entry = raw.strip()
            if not entry:
                continue
            base = Path(entry).expanduser()
            candidates = [base / local_dir]
            if repo_leaf and repo_leaf != local_dir:
                candidates.append(base / repo_leaf)
            if base.name in (local_dir, repo_leaf):
                candidates.append(base)
            for cand in candidates:
                if cand.is_dir() and _looks_like_model_snapshot(cand):
                    return cand, "custom"

    if hf_repo and "/" in hf_repo:
        repo_cache = _hf_hub_cache_dir() / f"models--{hf_repo.replace('/', '--')}"
        snapshots_dir = repo_cache / "snapshots"
        if snapshots_dir.is_dir():
            ref_main = repo_cache / "refs" / "main"
            if ref_main.is_file():
                try:
                    rev = ref_main.read_text(encoding="utf-8").strip()
                    if rev:
                        snap = snapshots_dir / rev
                        if _looks_like_model_snapshot(snap):
                            return snap, "hf_cache"
                except OSError:
                    pass
            try:
                snaps = sorted(
                    (p for p in snapshots_dir.iterdir() if p.is_dir()),
                    key=lambda p: p.stat().st_mtime,
                    reverse=True,
                )
                for snap in snaps:
                    if _looks_like_model_snapshot(snap):
                        return snap, "hf_cache"
            except OSError:
                pass

    return None, "missing"


def resolve_model_dir(spec: "ModelSpec", models_root: Path) -> tuple[Path | None, str]:
    """Resolve existing model weights for `spec` across local, custom, and HF Hub caches."""
    return resolve_model_path(spec.local_dir, spec.hf_repo, models_root)


@dataclass(frozen=True)
class QualityPreset:
    id: str
    label: str
    description: str
    compute_steps: tuple[int, ...]
    total_steps: int


@dataclass(frozen=True)
class VideoDurationSpec:
    id: str
    label: str
    seconds: float
    num_frames: int
    latent_t: int


@dataclass(frozen=True)
class ModelSpec:
    id: str
    name: str
    tagline: str
    hf_repo: str
    local_dir: str
    parameters: str
    default_width: int
    default_height: int
    supported_sizes: tuple[tuple[int, int], ...]
    presets: tuple[QualityPreset, ...]
    default_preset: str
    optimizations: tuple[str, ...]
    capabilities: tuple[str, ...] = ("txt2img",)
    modality: Literal["image", "video"] = "image"
    default_num_frames: int = 1
    default_fps: int = 24
    supported_durations: tuple[VideoDurationSpec, ...] = ()
    download_files: tuple[tuple[str, str, str], ...] = ()


@dataclass
class StepTelemetry:
    text_encode_s: float
    dit_s: float
    vae_s: float
    total_s: float
    peak_memory_gb: float
    computed_steps: int
    total_steps: int
    per_step_s: list[float] = field(default_factory=list)
    backend: str = "Metal GPU"
    vae_encode_s: float = 0.0
    prefix_cache_s: float = 0.0
    prefix_cache_hit: bool = False
    audio_vae_s: float = 0.0
    swapouts_delta: int = 0
    execution_policy: dict[str, Any] | None = None


@dataclass
class GenerationResult:
    image: Image.Image
    seed: int
    width: int
    height: int
    model_id: str
    preset_id: str
    prompt: str
    telemetry: StepTelemetry
    mode: str = "txt2img"
    mask_used: bool = False
    strength: float = 1.0
    rewritten_prompt: str | None = None
    auto_mask_bbox: tuple[float, float, float, float] | None = None
    media_type: Literal["image", "video"] = "image"
    video_path: Path | None = None
    num_frames: int = 1
    fps: int = 24
    duration_s: float = 0.0
    has_audio: bool = False
    audio_sample_rate: int = 0


ProgressCallback = Callable[[int, int, str], None]


class BaseImageAdapter(ABC):
    spec: ModelSpec

    @abstractmethod
    def load(self, models_root: Path, progress_cb: Callable[[str], None] | None = None) -> None:
        """Load weights into unified memory and apply hardware-level optimizations."""

    @abstractmethod
    def warmup(self) -> float:
        """Execute a prompt-independent warmup pass so the engine is immediately Ready."""

    @abstractmethod
    def generate(
        self,
        prompt: str,
        width: int,
        height: int,
        seed: int,
        preset_id: str | None = None,
        progress_cb: ProgressCallback | None = None,
    ) -> GenerationResult:
        """Generate a single image with full stage-by-stage telemetry."""

    def generate_video(
        self,
        prompt: str,
        width: int,
        height: int,
        seed: int,
        preset_id: str | None = None,
        num_frames: int | None = None,
        fps: int | None = None,
        audio_prompt: str | None = None,
        output_video_path: Path | None = None,
        progress_cb: ProgressCallback | None = None,
    ) -> GenerationResult:
        """Generate a synchronized video (and optional stereo audio) clip with stage telemetry."""
        raise NotImplementedError(f"Model `{self.spec.id}` does not support native video generation.")

    def edit(
        self,
        prompt: str,
        images: list[Image.Image],
        seed: int,
        width: int | None = None,
        height: int | None = None,
        preset_id: str | None = None,
        mask_image: Image.Image | None = None,
        auto_mask: str | None = None,
        mask_feather: int = 8,
        strength: float = 1.0,
        enhance_prompt: bool = False,
        progress_cb: ProgressCallback | None = None,
    ) -> GenerationResult:
        """Edit one or more input images with optional mask/auto-mask & strength."""
        raise NotImplementedError(f"Model `{self.spec.id}` does not support native image editing.")

    def auto_mask(
        self,
        image: Image.Image,
        query: str,
        width: int | None = None,
        height: int | None = None,
    ) -> tuple[Image.Image, tuple[float, float, float, float]]:
        """Locate an object described by `query` and return `(feathered_mask, normalized_bbox)`."""
        raise NotImplementedError(f"Model `{self.spec.id}` does not support VLM auto-mask grounding.")

    def enhance_prompt(
        self,
        prompt: str,
        images: list[Image.Image],
        mask_image: Image.Image | None = None,
    ) -> str:
        """Rewrite a terse edit instruction using the model's VLM if available."""
        raise NotImplementedError(f"Model `{self.spec.id}` does not support VLM prompt rewriting.")

    @abstractmethod
    def unload(self) -> None:
        """Release all model weights and compiled caches cleanly."""


BaseMediaAdapter = BaseImageAdapter

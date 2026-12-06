"""Unified adapter protocol and data models for multi-model inference."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable
from PIL import Image


@dataclass(frozen=True)
class QualityPreset:
    id: str
    label: str
    description: str
    compute_steps: tuple[int, ...]
    total_steps: int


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

    @abstractmethod
    def unload(self) -> None:
        """Release all model weights and compiled caches cleanly."""

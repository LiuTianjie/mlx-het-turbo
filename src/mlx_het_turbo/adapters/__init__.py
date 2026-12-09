"""Registered Apple Silicon heterogeneous media model adapters (Image + Cinema Audio-Video)."""

from mlx_het_turbo.adapters.base import (
    BaseImageAdapter,
    BaseMediaAdapter,
    GenerationResult,
    ModelSpec,
    QualityPreset,
    StepTelemetry,
    VideoDurationSpec,
)
from mlx_het_turbo.adapters.flux1_turbo import FLUX1_SCHNELL_SPEC, Flux1TurboAdapter
from mlx_het_turbo.adapters.minimax_h3_turbo import MINIMAX_H3_ADAPTER_SPEC, MiniMaxH3TurboAdapter
from mlx_het_turbo.adapters.qwen21_turbo import QWEN21_SPEC, QwenImage21TurboAdapter
from mlx_het_turbo.adapters.zimage_turbo import ZIMAGE_SPEC, ZImageTurboAdapter

ADAPTER_REGISTRY: dict[str, type[BaseMediaAdapter]] = {
    QWEN21_SPEC.id: QwenImage21TurboAdapter,
    MINIMAX_H3_ADAPTER_SPEC.id: MiniMaxH3TurboAdapter,
    ZIMAGE_SPEC.id: ZImageTurboAdapter,
    FLUX1_SCHNELL_SPEC.id: Flux1TurboAdapter,
}

MODEL_SPECS: list[ModelSpec] = [
    QWEN21_SPEC,
    MINIMAX_H3_ADAPTER_SPEC,
    ZIMAGE_SPEC,
    FLUX1_SCHNELL_SPEC,
]

__all__ = [
    "ADAPTER_REGISTRY",
    "MODEL_SPECS",
    "BaseImageAdapter",
    "BaseMediaAdapter",
    "Flux1TurboAdapter",
    "FLUX1_SCHNELL_SPEC",
    "GenerationResult",
    "MINIMAX_H3_ADAPTER_SPEC",
    "MiniMaxH3TurboAdapter",
    "ModelSpec",
    "QualityPreset",
    "StepTelemetry",
    "VideoDurationSpec",
    "QwenImage21TurboAdapter",
    "ZImageTurboAdapter",
]

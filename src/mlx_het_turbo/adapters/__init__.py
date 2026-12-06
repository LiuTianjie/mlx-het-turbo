"""Registered image model adapters."""

from mlx_het_turbo.adapters.base import BaseImageAdapter, GenerationResult, ModelSpec, QualityPreset, StepTelemetry
from mlx_het_turbo.adapters.qwen21_turbo import QWEN21_SPEC, QwenImage21TurboAdapter
from mlx_het_turbo.adapters.zimage_turbo import ZIMAGE_SPEC, ZImageTurboAdapter

ADAPTER_REGISTRY: dict[str, type[BaseImageAdapter]] = {
    QWEN21_SPEC.id: QwenImage21TurboAdapter,
    ZIMAGE_SPEC.id: ZImageTurboAdapter,
}

MODEL_SPECS: list[ModelSpec] = [QWEN21_SPEC, ZIMAGE_SPEC]

__all__ = [
    "ADAPTER_REGISTRY",
    "MODEL_SPECS",
    "BaseImageAdapter",
    "GenerationResult",
    "ModelSpec",
    "QualityPreset",
    "StepTelemetry",
    "QwenImage21TurboAdapter",
    "ZImageTurboAdapter",
]

"""Public Apple Silicon heterogeneous AI runtime SDK (`mlx_het_turbo.core`).

Provides chip-generation detection (M1–M6+ including M5 GPU NAX & M6 Dual 16-Core ANE),
on-device 5-second Auto-Nash calibration, reusable zero-copy IOSurface/DLPack ANE pools,
zero-recompile heterogeneous LoRA overlays, and heterogeneous LLM long-context prefill.
"""

from mlx_het_turbo.core.chip import ChipProfile, detect_chip_profile, parse_chip_profile
from mlx_het_turbo.core.llm_prefill import (
    HetLLMPrefillBlock,
    LLMPrefillBenchmarkResult,
    benchmark_het_llm_prefill,
)
from mlx_het_turbo.core.lora import HetLoRAOverlay, LoRAPair
from mlx_het_turbo.core.runtime import HetANEPool
from mlx_het_turbo.core.tuner import (
    AutoNashProfile,
    calibrate_host_silicon,
    load_calibrated_profile,
    profile_cache_path,
    solve_nash_ratios,
)

__all__ = [
    "AutoNashProfile",
    "ChipProfile",
    "HetANEPool",
    "HetLLMPrefillBlock",
    "HetLoRAOverlay",
    "LLMPrefillBenchmarkResult",
    "LoRAPair",
    "benchmark_het_llm_prefill",
    "calibrate_host_silicon",
    "detect_chip_profile",
    "load_calibrated_profile",
    "parse_chip_profile",
    "profile_cache_path",
    "solve_nash_ratios",
]

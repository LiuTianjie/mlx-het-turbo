"""Apple Silicon microarchitecture detection across M1–M6+ (Base / Pro / Max / Ultra).

Captures key generational transitions:
- M1–M3 (`applegpu_g13..g15`): 16-core FP16 ANE (16–18 TOPS) + SIMD GPU -> SRAM-chunked NNv7 optimal.
- M4 (`applegpu_g16`): 16-core native INT8 ANE (38 TOPS, 15.8 TF) -> CoreML 9 MIL optimal; ANE dominates Base tier.
- M5 (`applegpu_g17`): Per-core GPU Neural Accelerators (NAX, 4x+ GPU AI compute) + 16-core ANE ->
  Dense FP16/BF16 hits NAX; Nash balance shifts toward GPU-NAX (50/50 Base, 80/20 Max).
- M6 (`applegpu_g18`): 2nm N2, 12c+ GPU with upgraded NAX + Dual 16-Core ANE clusters ->
  dual-stream concurrent ANE submission unlocks both 16-core ANE clusters simultaneously.
"""

from __future__ import annotations

import platform
import re
from dataclasses import dataclass

import mlx.core as mx


@dataclass(frozen=True)
class ChipProfile:
    device_name: str
    architecture: str
    gpu_family_num: int  # 13=M1, 14=M2, 15=M3, 16=M4, 17=M5, 18=M6
    generation: int  # 1..6+ (0 if unknown)
    tier: str  # base | pro | max | ultra
    memory_gb: float
    recommended_working_set_gb: float
    has_gpu_nax: bool  # M5+ per-core GPU Neural Accelerators (Metal 4 Tensor Ops)
    has_dual_ane: bool  # M6+ Dual 16-Core ANE clusters
    prefers_mil: bool  # M4+ native INT8 ANE benefits 2x from CoreML 9 MIL MLProgram
    prefer_bf16_for_nax: bool  # M5+ Dense FP16/BF16 hits GPU NAX 4x faster than Q8

    @property
    def ane_cores(self) -> int:
        if self.generation >= 6 and self.tier == "ultra":
            return 64
        if self.has_dual_ane:
            return 32
        return 16

    @property
    def label(self) -> str:
        gen_str = f"M{self.generation}" if self.generation > 0 else "Apple Silicon"
        tier_str = "" if self.tier == "base" else f" {self.tier.title()}"
        extras: list[str] = []
        if self.has_gpu_nax:
            extras.append("GPU-NAX")
        if self.has_dual_ane:
            extras.append("Dual-16c-ANE")
        else:
            extras.append("16c-ANE")
        return f"{gen_str}{tier_str} ({self.architecture}, {self.memory_gb:.0f} GB, {' + '.join(extras)})"

    def default_video_ane_ratios(self, use_bf16: bool = True) -> tuple[float, float]:
        """Return `(qkv_ane_frac, ffn_ane_frac)` for channel-sharded Video DiTs across M1–M6+ Ultra.

        Unlike image DiTs (which overlap ANE FFN behind Query-Split SDPA), large-sequence video DiTs
        run symmetric channel-sharded QKV and SwiGLU/GELU FFN in parallel with GPU, so the optimal
        Nash split directly tracks `ANE_eff / (GPU_eff + ANE_eff)` without Query-Split inflation.
        """
        g = self.gpu_family_num
        t = self.tier

        # M6+ (applegpu_g18+): Upgraded GPU-NAX + native Dual 16-Core ANE (64c on Ultra)
        if g >= 18:
            if t == "ultra":
                return (0.18, 0.22)
            if t == "max":
                return (0.26 if use_bf16 else 0.32, 0.30 if use_bf16 else 0.36)
            if t == "pro":
                return (0.38 if use_bf16 else 0.46, 0.44 if use_bf16 else 0.50)
            return (0.50 if use_bf16 else 0.60, 0.56 if use_bf16 else 0.66)

        # M5 (applegpu_g17): Per-core Metal 4 GPU-NAX (4x+ AI matmul) + 16c MIL ANE (32c on M5 Ultra)
        if g == 17:
            if t == "ultra":
                return (0.14, 0.18)
            if t == "max":
                return (0.18 if use_bf16 else 0.24, 0.22 if use_bf16 else 0.28)
            if t == "pro":
                return (0.32 if use_bf16 else 0.42, 0.38 if use_bf16 else 0.48)
            return (0.50 if use_bf16 else 0.62, 0.56 if use_bf16 else 0.68)

        # M4 (applegpu_g16): 38-TOPS INT8 MIL ANE (32c on M4 Ultra) vs SIMD GPU
        if g == 16:
            if t == "ultra":
                return (0.36, 0.42)
            if t == "max":
                return (0.46 if use_bf16 else 0.52, 0.52 if use_bf16 else 0.58)
            if t == "pro":
                return (0.58 if use_bf16 else 0.64, 0.64 if use_bf16 else 0.70)
            return (0.76, 0.82)

        # M1–M3 (applegpu_g13..g15): 16-18 TOPS FP16 NNv7 ANE (32c on Ultra) vs SIMD GPU
        if t == "ultra":
            return (0.30, 0.36)
        if t == "max":
            return (0.42 if use_bf16 else 0.36, 0.46 if use_bf16 else 0.44)
        if t == "pro":
            return (0.48 if use_bf16 else 0.54, 0.54 if use_bf16 else 0.60)
        return (0.62, 0.68)

    def default_ane_ratios(self, use_bf16: bool = True, is_v3: bool = True) -> tuple[float, float, bool]:
        """Return `(qkv_ane_frac, ffn_ane_frac, enable_512)` calibrated to chip generation & tier."""
        if not is_v3:
            return (0.375, 0.30, False)

        g = self.gpu_family_num
        t = self.tier

        # M6+ (applegpu_g18+): Upgraded GPU NAX + Dual 16-Core ANE (~2x ANE clusters)
        if g >= 18:
            if t == "ultra":
                return (0.22, 0.26, False)
            if t == "max":
                return (0.30 if use_bf16 else 0.38, 0.34 if use_bf16 else 0.42, True)
            if t == "pro":
                return (0.42 if use_bf16 else 0.50, 0.46 if use_bf16 else 0.54, True)
            return (0.56 if use_bf16 else 0.66, 0.62 if use_bf16 else 0.72, True)

        # M5 (applegpu_g17): Per-core GPU NAX (11.9 TF BF16 / 7.1 TF Q8 on 8c Air) + 16c MIL ANE (16.5 TF)
        if g == 17:
            if t == "ultra":
                return (0.14, 0.18, False)
            if t == "max":
                return (0.20 if use_bf16 else 0.28, 0.24 if use_bf16 else 0.34, False)
            if t == "pro":
                return (0.36 if use_bf16 else 0.46, 0.40 if use_bf16 else 0.52, True)
            return (0.56 if use_bf16 else 0.68, 0.62 if use_bf16 else 0.73, True)

        # M4 (applegpu_g16): 38-TOPS native INT8 ANE (15.8 TF MIL) vs SIMD GPU
        if g == 16:
            if t == "ultra":
                return (0.40, 0.44, False)
            if t == "max":
                return (0.50 if use_bf16 else 0.58, 0.54 if use_bf16 else 0.62, True)
            if t == "pro":
                return (0.62 if use_bf16 else 0.68, 0.65 if use_bf16 else 0.72, True)
            return (0.81, 0.88, True)

        # M1–M3 (applegpu_g13..g15): 16–18 TOPS FP16 ANE (~8.9 TF SRAM-NNv7) vs SIMD GPU
        if t == "ultra":
            return (0.34, 0.38, False)
        if t == "max":
            return (0.42 if use_bf16 else 0.52, 0.50 if use_bf16 else 0.58, True)
        if t == "pro":
            return (0.52 if use_bf16 else 0.58, 0.56 if use_bf16 else 0.62, True)
        return (0.68, 0.72, True)


def parse_chip_profile(
    device_name: str,
    architecture: str,
    memory_bytes: int,
    working_set_bytes: int = 0,
) -> ChipProfile:
    """Pure parser (unit-testable across all M1–M6+ synthetic chip descriptors)."""
    arch_l = architecture.lower()
    name_l = device_name.lower()

    m_g = re.search(r"_g(\d+)", arch_l)
    gpu_num = int(m_g.group(1)) if m_g else 0

    m_gen = re.search(r"\bm(\d+)\b", name_l)
    if m_gen:
        gen = int(m_gen.group(1))
        if gpu_num == 0 and 1 <= gen <= 9:
            gpu_num = 12 + gen
    elif gpu_num >= 13:
        gen = gpu_num - 12
    else:
        gen = 0

    if "ultra" in name_l or arch_l.endswith("d"):
        tier = "ultra"
    elif "max" in name_l or arch_l.endswith("s"):
        tier = "max"
    elif "pro" in name_l or arch_l.endswith("p"):
        tier = "pro"
    else:
        tier = "base"

    mem_gb = round(float(memory_bytes) / (1024**3), 1) if memory_bytes > 0 else 0.0
    ws_gb = round(float(working_set_bytes) / (1024**3), 1) if working_set_bytes > 0 else 0.0
    has_nax = gpu_num >= 17 or gen >= 5
    has_dual_ane = gpu_num >= 18 or gen >= 6 or tier == "ultra"
    prefers_mil = gpu_num >= 16 or gen >= 4

    return ChipProfile(
        device_name=device_name or platform.processor() or "Apple Silicon",
        architecture=architecture or platform.machine(),
        gpu_family_num=gpu_num,
        generation=gen,
        tier=tier,
        memory_gb=mem_gb,
        recommended_working_set_gb=ws_gb,
        has_gpu_nax=has_nax,
        has_dual_ane=has_dual_ane,
        prefers_mil=prefers_mil,
        prefer_bf16_for_nax=has_nax and mem_gb >= 23.0,
    )


def detect_chip_profile() -> ChipProfile:
    """Inspect the live host Apple Silicon chip via MLX Metal device info."""
    info = mx.device_info()
    return parse_chip_profile(
        device_name=str(info.get("device_name", "")),
        architecture=str(info.get("architecture", "")),
        memory_bytes=int(info.get("memory_size", 0)),
        working_set_bytes=int(info.get("max_recommended_working_set_size", 0)),
    )

"""Heterogeneous Zero-Recompile Residual LoRA Overlay (`HetLoRAOverlay`).

In GPU + ANE co-execution, base projection weights (`W_base`) live frozen inside `.mlmodelc`
on ANE while low-rank LoRA adapters (`A: [r, C_in]`, `B: [C_out, r]`, `r << C_in`) execute
as tiny `< 0.1 ms` residuals on Metal GPU:
    y = y_base_gpu_plus_ane + scale * ((x @ A.T) @ B.T)

This enables instant LoRA hot-swapping, multi-LoRA stacking, and dynamic scale sliders with
ZERO CoreML `.mlmodelc` re-export or re-compilation!
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx


@dataclass(frozen=True)
class LoRAPair:
    lora_a: mx.array  # shape [rank, in_dim]
    lora_b: mx.array  # shape [out_dim, rank]
    scale: float  # effective multiplier (alpha / rank * user_strength)


class HetLoRAOverlay:
    """Stores keyed low-rank residual adapters applied purely on Metal GPU after GPU+ANE merge."""

    def __init__(self) -> None:
        self._adapters: dict[str, list[LoRAPair]] = {}

    @property
    def active(self) -> bool:
        return bool(self._adapters)

    @property
    def num_targets(self) -> int:
        return len(self._adapters)

    def clear(self) -> None:
        self._adapters.clear()

    def add_pair(self, target_key: str, lora_a: mx.array, lora_b: mx.array, scale: float = 1.0) -> None:
        if abs(scale) < 1e-9:
            return
        self._adapters.setdefault(target_key, []).append(
            LoRAPair(lora_a=lora_a, lora_b=lora_b, scale=float(scale))
        )

    def load_safetensors(
        self,
        path: Path | str,
        strength: float = 1.0,
        dtype: mx.Dtype = mx.bfloat16,
    ) -> int:
        """Load standard Diffusers / Kohya / mflux LoRA `.safetensors` pairs (`lora_A/lora_B` or `lora_down/lora_up`)."""
        weights = mx.load(str(path))
        grouped: dict[str, dict[str, mx.array]] = {}
        for k, v in weights.items():
            for suffix, slot in (
                (".lora_A.weight", "a"),
                (".lora_B.weight", "b"),
                (".lora_down.weight", "a"),
                (".lora_up.weight", "b"),
                (".alpha", "alpha"),
            ):
                if k.endswith(suffix):
                    base_key = k[: -len(suffix)]
                    grouped.setdefault(base_key, {})[slot] = v
                    break

        loaded = 0
        for base_key, entry in grouped.items():
            if "a" not in entry or "b" not in entry:
                continue
            a = entry["a"].astype(dtype)
            b = entry["b"].astype(dtype)
            rank = int(a.shape[0])
            alpha = float(entry["alpha"].item()) if "alpha" in entry else float(rank)
            eff_scale = (alpha / max(1, rank)) * float(strength)
            mx.eval(a, b)
            self.add_pair(base_key, a, b, scale=eff_scale)
            loaded += 1
        return loaded

    def residual(self, target_key: str, x: mx.array) -> mx.array | None:
        """Compute low-rank residual for `target_key` (`None` if no LoRA attached)."""
        pairs = self._adapters.get(target_key)
        if not pairs:
            return None
        acc: mx.array | None = None
        for p in pairs:
            a = p.lora_a if p.lora_a.dtype == x.dtype else p.lora_a.astype(x.dtype)
            b = p.lora_b if p.lora_b.dtype == x.dtype else p.lora_b.astype(x.dtype)
            delta = ((x @ a.T) @ b.T) * p.scale
            acc = delta if acc is None else (acc + delta)
        return acc

    def apply(self, target_key: str, x: mx.array, base_out: mx.array) -> mx.array:
        """Add low-rank LoRA residual to `base_out` (zero overhead when no adapter targets `target_key`)."""
        delta = self.residual(target_key, x)
        return base_out if delta is None else (base_out + delta)

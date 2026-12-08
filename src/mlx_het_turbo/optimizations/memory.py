"""Unified memory governance and weight precision helpers for Apple Silicon."""

from __future__ import annotations

import gc
import mlx.core as mx
from mlx import nn


def recommended_cache_limit_mb(ane_active: bool = False) -> int:
    """Choose a Metal buffer-pool cache cap large enough to hold both DiT and NHWC VAE
    working buffers (preventing ~1.9s macOS IOMMU/newBuffer thrashing on 768/1024px)
    while staying safely below the unified memory swap ceiling."""
    mem_gb = float(mx.device_info().get("memory_size", 0)) / (1024**3)
    if mem_gb <= 0:
        return 2560
    if mem_gb >= 60.0:
        return 10240
    if mem_gb >= 32.0:
        return 2560 if ane_active else 3328
    if mem_gb >= 23.0:
        return 2048 if ane_active else 2816
    return 1024


def should_use_low_ram_text_encoder() -> bool:
    """Auto-enable 4-bit (group_size=32) text encoder compression only on <=24 GB Macs."""
    mem_gb = float(mx.device_info().get("memory_size", 0)) / (1024**3)
    return 0 < mem_gb <= 25.0


def recommended_wired_limit_mb(ane_active: bool = False) -> int:
    """Return a conservative Metal wired-memory limit preventing XNU page eviction of resident DiT weights.

    Leaves safe headroom for `aned` wired IOSurface/MLModel pages and macOS system services.
    """
    info = mx.device_info()
    rec_bytes = int(info.get("max_recommended_working_set_size", 0))
    mem_gb = float(info.get("memory_size", 0)) / (1024**3)
    if rec_bytes <= 0 or mem_gb <= 0:
        return 0
    if mem_gb >= 60.0:
        frac = 0.85
    elif mem_gb >= 32.0:
        frac = 0.78 if ane_active else 0.85
    elif mem_gb >= 23.0:
        frac = 0.72 if ane_active else 0.80
    else:
        # On 16 GB Macs, wire only the resident Q8 DiT working set (~5.2 GB) so ANE + OS + 1024px VAE stay swap-free
        frac = 0.45 if ane_active else 0.60
    return int((rec_bytes * frac) // (1024 * 1024))


def configure_metal_memory(cache_limit_mb: int | None = None, ane_active: bool = False) -> int:
    """Cap MLX Metal buffer pool cache & wired working set adaptively for the host unified memory size."""
    limit_mb = cache_limit_mb if cache_limit_mb is not None else recommended_cache_limit_mb(ane_active=ane_active)
    mx.set_cache_limit(limit_mb * 1024 * 1024)
    if hasattr(mx, "set_wired_limit"):
        wired_mb = 0 if limit_mb == 0 else recommended_wired_limit_mb(ane_active=ane_active)
        try:
            mx.set_wired_limit(wired_mb * 1024 * 1024)
        except Exception:
            pass
    return limit_mb


def release_memory() -> None:
    """Synchronize, collect Python references, and clear Metal allocator cache."""
    gc.collect()
    mx.clear_cache()


def requantize_module_linear_layers(module: nn.Module, target_bits: int = 4, group_size: int = 32) -> int:
    """Re-quantize 8-bit/16-bit linear layers inside a submodule (e.g. text encoder) to target_bits.

    Compressing a resident Qwen3-VL text encoder from 8-bit (~8.8 GB) to 4-bit (~4.5 GB)
    frees >4 GB of unified memory with negligible impact on prompt conditioning quality.
    """
    converted = 0

    def _visit(parent: nn.Module) -> None:
        nonlocal converted
        for _key, child in list(parent.children().items()):
            if isinstance(child, list):
                for item in child:
                    if isinstance(item, nn.QuantizedLinear) and item.bits != target_bits:
                        _requantize_in_place(item, target_bits, group_size)
                        converted += 1
                    elif isinstance(item, nn.Module):
                        _visit(item)
            elif isinstance(child, nn.QuantizedLinear) and child.bits != target_bits:
                _requantize_in_place(child, target_bits, group_size)
                converted += 1
            elif isinstance(child, nn.Module):
                _visit(child)

    _visit(module)
    mx.clear_cache()
    return converted


def _requantize_in_place(layer: nn.QuantizedLinear, target_bits: int, group_size: int) -> None:
    w = mx.dequantize(
        layer.weight,
        layer.scales,
        layer.biases,
        group_size=layer.group_size,
        bits=layer.bits,
    ).astype(mx.float16)
    wq, scales, biases = mx.quantize(w, group_size=group_size, bits=target_bits)
    layer.weight = wq
    layer.scales = scales
    layer.biases = biases
    layer.group_size = group_size
    layer.bits = target_bits
    mx.eval(wq, scales, biases)

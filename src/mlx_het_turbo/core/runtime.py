"""Reusable zero-copy IOSurface + DLPack ANE pool wrapper (`HetANEPool`).

Supports both standard single-stream ring-prefetched execution (M1–M5) and
dual-slot concurrent execution for M6 Dual 16-Core Neural Engine clusters.
"""

from __future__ import annotations

import ctypes
from pathlib import Path

import mlx.core as mx
import numpy as np

from mlx_het_turbo.optimizations.qwen21_ane_ffn import (
    _IOSURFACE_KEEPALIVE,
    ensure_ane_bridge,
    release_iosurface_pool,
    wait_iosurface_mx,
)


class HetANEPool:
    """Context-managed wrapper around native Swift `ANEFFNPool` with zero-copy DLPack import."""

    def __init__(
        self,
        num_layers: int,
        c_in: int,
        c_out: int,
        window_size: int,
    ) -> None:
        self.num_layers = num_layers
        self.c_in = c_in
        self.c_out = c_out
        self.window_size = max(1, min(window_size, num_layers))
        self._lib = ensure_ane_bridge()
        self._handle = self._lib.ane_pool_create(num_layers, c_in, c_out, self.window_size)
        if not self._handle:
            raise RuntimeError("Failed to create native ANE pool")
        self._has_dual_slot = hasattr(self._lib, "ane_pool_submit_iosurface_slot")
        self._scratch_out_buf: np.ndarray | None = None

    def get_scratch_out_buf(self, n_tiles: int, tile_size: int) -> np.ndarray:
        """Return a persistent zero-page-fault FP16 scratch buffer `(n_tiles, c_out, tile_size)`."""
        shape = (int(n_tiles), self.c_out, int(tile_size))
        if self._scratch_out_buf is None or self._scratch_out_buf.shape != shape:
            self._scratch_out_buf = np.empty(shape, dtype=np.float16)
        return self._scratch_out_buf

    @property
    def supports_dual_stream(self) -> bool:
        return self._has_dual_slot

    def register_layer(self, layer_idx: int, mlmodelc_path: Path) -> None:
        rc = self._lib.ane_pool_load_layer(self._handle, layer_idx, str(mlmodelc_path).encode("utf-8"))
        if rc != 0:
            raise RuntimeError(f"Failed to register ANE layer {layer_idx} from {mlmodelc_path} (rc={rc})")

    def submit(
        self,
        layer_idx: int,
        x_fp16_cs: mx.array | np.ndarray,
        slide_after: bool = True,
        slot_idx: int = 0,
    ) -> None:
        """Submit `[C_in, S]` contiguous FP16 array to ANE via zero-copy IOSurface backing."""
        s_ane = int(x_fp16_cs.shape[1])
        x_np = x_fp16_cs if isinstance(x_fp16_cs, np.ndarray) else np.array(x_fp16_cs, copy=False)
        if not x_np.flags.c_contiguous:
            x_np = np.ascontiguousarray(x_np)
        if slot_idx != 0 and self._has_dual_slot:
            rc = self._lib.ane_pool_submit_iosurface_slot(
                self._handle, slot_idx, layer_idx, x_np.ctypes.data, s_ane, 1 if slide_after else 0
            )
        elif hasattr(self._lib, "ane_pool_submit_iosurface_ex"):
            rc = self._lib.ane_pool_submit_iosurface_ex(
                self._handle, layer_idx, x_np.ctypes.data, s_ane, 1 if slide_after else 0
            )
        else:
            rc = self._lib.ane_pool_submit_iosurface(self._handle, layer_idx, x_np.ctypes.data, s_ane)
        if rc != 0:
            raise RuntimeError(f"ANE submit failed on layer={layer_idx}, s_ane={s_ane}, slot={slot_idx} (rc={rc})")

    def wait_numpy(self, s_ane: int, slot_idx: int = 0) -> np.ndarray:
        """Wait for in-flight ANE prediction and return zero-copy FP16 NumPy view `[C_out, S]` without touching MLX stream."""
        row_elems = ctypes.c_int32(0)
        if slot_idx != 0 and self._has_dual_slot:
            ptr = self._lib.ane_pool_wait_iosurface_slot(self._handle, slot_idx, ctypes.byref(row_elems))
        else:
            ptr = self._lib.ane_pool_wait_iosurface(self._handle, ctypes.byref(row_elems))
        if not ptr:
            raise RuntimeError(f"ANE wait failed on slot={slot_idx}")
        stride = int(row_elems.value)
        raw_u16 = (ctypes.c_uint16 * (self.c_out * stride)).from_address(ptr)
        view = np.ctypeslib.as_array(raw_u16).view(np.float16).reshape((self.c_out, stride))
        return view if stride == s_ane else view[:, :s_ane]

    def wait(self, s_ane: int, zero_copy: bool = True, slot_idx: int = 0) -> mx.array:
        """Wait for in-flight ANE prediction and import `[C_out, S]` FP16 directly via DLPack."""
        if slot_idx != 0 and self._has_dual_slot:
            row_elems = ctypes.c_int32(0)
            ptr = self._lib.ane_pool_wait_iosurface_slot(self._handle, slot_idx, ctypes.byref(row_elems))
            if not ptr:
                raise RuntimeError(f"ANE wait failed on slot={slot_idx}")
            stride = int(row_elems.value)
            raw_u16 = (ctypes.c_uint16 * (self.c_out * stride)).from_address(ptr)
            view = np.ctypeslib.as_array(raw_u16).view(np.float16).reshape((self.c_out, stride))
            if zero_copy and stride == s_ane and hasattr(mx, "from_dlpack"):
                arr = mx.from_dlpack(view)
                _IOSURFACE_KEEPALIVE.setdefault(self._handle, []).append(view)
                return arr
            return mx.array(view if stride == s_ane else np.ascontiguousarray(view[:, :s_ane]))
        return wait_iosurface_mx(self._lib, self._handle, self.c_out, s_ane, zero_copy=zero_copy)

    def release(self) -> None:
        if self._handle:
            release_iosurface_pool(self._lib, self._handle)

    def close(self) -> None:
        self._scratch_out_buf = None
        if self._handle:
            _IOSURFACE_KEEPALIVE.pop(self._handle, None)
            self._lib.ane_pool_destroy(self._handle)
            self._handle = 0

    def __enter__(self) -> "HetANEPool":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

"""Opt-in per-layer GPU/ANE phase timeline for the heterogeneous DiT loops.

Enabled with `MLX_HET_TIMELINE=1` (concurrent, production schedule) or `MLX_HET_TIMELINE=solo`
(GPU half is fully evaluated before the ANE half is submitted, so each side's standalone time is
visible). Records host wall-clock marks only; adds ~1 µs per mark when enabled, nothing when off.
"""

from __future__ import annotations

import os
import time
from typing import Any

_MODE = os.environ.get("MLX_HET_TIMELINE", "").strip().lower()
ENABLED = _MODE in ("1", "true", "on", "solo")
SOLO = _MODE == "solo"

_steps: list[list[dict[str, float]]] = []
_cur: list[dict[str, float]] | None = None


def begin_step() -> None:
    global _cur
    if ENABLED:
        _cur = []
        _steps.append(_cur)


def new_layer() -> dict[str, float] | None:
    if not ENABLED or _cur is None:
        return None
    rec: dict[str, float] = {}
    _cur.append(rec)
    return rec


def mark(rec: dict[str, float] | None, name: str) -> None:
    if rec is not None:
        rec[name] = time.perf_counter()


def drain() -> list[list[dict[str, float]]]:
    global _cur
    out = list(_steps)
    _steps.clear()
    _cur = None
    return out


def summarize(steps: list[list[dict[str, float]]]) -> dict[str, Any]:
    """Per-step totals (ms) of each phase, averaged over steps after the first."""
    keys = (
        "qkv", "qkv_gpu_solo", "qkv_submit", "qkv_ane", "qkv_gpu_tail", "mid",
        "ffn", "ffn_gpu_solo", "ffn_submit", "ffn_ane", "ffn_gpu_tail", "post", "layer",
    )
    per_step = []
    for layers in steps:
        tot = dict.fromkeys(keys, 0.0)
        for r in layers:
            if "t0" not in r or "post" not in r:
                continue
            if "qkv_g" in r:
                tot["qkv_gpu_solo"] += r["qkv_g"] - r["t0"]
                tot["ffn_gpu_solo"] += r["ffn_g"] - r["mid"]
            tot["qkv_submit"] += r["qkv_sub"] - r.get("qkv_g", r["t0"])
            tot["ffn_submit"] += r["ffn_sub"] - r.get("ffn_g", r["mid"])
            tot["qkv_ane"] += r["qkv_ane"] - r["qkv_sub"]
            tot["qkv_gpu_tail"] += r["qkv_gpu"] - r["qkv_ane"]
            tot["qkv"] += r["qkv_gpu"] - r["t0"]
            tot["mid"] += r["mid"] - r["qkv_gpu"]
            tot["ffn_ane"] += r["ffn_ane"] - r["ffn_sub"]
            tot["ffn_gpu_tail"] += r["ffn_gpu"] - r["ffn_ane"]
            tot["ffn"] += r["ffn_gpu"] - r["mid"]
            tot["post"] += r["post"] - r["ffn_gpu"]
            tot["layer"] += r["post"] - r["t0"]
        per_step.append({k: round(v * 1e3, 1) for k, v in tot.items()} | {"n_layers": len(layers)})
    steady = per_step[1:] or per_step
    avg = {k: round(sum(s[k] for s in steady) / len(steady), 1) for k in keys} if steady else {}
    return {"mode": "solo" if SOLO else "concurrent", "per_step_ms": per_step, "steady_avg_ms": avg}

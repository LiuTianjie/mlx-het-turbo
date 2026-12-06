"""Sigma-space TaylorSeer velocity trajectory extrapolator for Flow-Matching DiTs."""

from __future__ import annotations

import mlx.core as mx


class SigmaTaylorSeer:
    """First-order sigma-space Taylor extrapolation across skipped denoising steps.

    Unlike naive step-reuse caches (which copy the previous velocity verbatim and degrade
    few-step Turbo schedules), SigmaTaylorSeer fits the local velocity derivative dv/dsigma
    between evaluated anchor nodes and extrapolates analytically in <1 ms:

        v(sigma_k) ~= v_1 + ((v_1 - v_0) / (sigma_1 - sigma_0)) * (sigma_k - sigma_1)

    Dense high-noise regions (small delta-sigma) are extrapolated while high-curvature
    detail-forming steps at the tail of the schedule remain fully computed.
    """

    def __init__(self, compute_steps: set[int]) -> None:
        self.compute_steps = frozenset(compute_steps)
        self._history: list[tuple[float, mx.array]] = []

    def should_compute(self, step_idx: int) -> bool:
        return step_idx in self.compute_steps or len(self._history) == 0

    def record(self, sigma: float, velocity: mx.array) -> None:
        self._history.append((float(sigma), velocity))

    def predict(self, sigma: float) -> mx.array:
        if len(self._history) >= 2:
            s1, v1 = self._history[-1]
            s0, v0 = self._history[-2]
            ds = s1 - s0
            if abs(ds) > 1e-6:
                return v1 + ((v1 - v0) / ds) * (float(sigma) - s1)
        return self._history[-1][1]

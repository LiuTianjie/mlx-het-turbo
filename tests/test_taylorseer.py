"""Unit tests for sigma-space TaylorSeer trajectory extrapolation."""

import mlx.core as mx
import numpy as np

from mlx_het_turbo.optimizations.taylorseer import SigmaTaylorSeer


def test_linear_velocity_trajectory_is_exact():
    """For a linear velocity field v(sigma) = a * sigma + b, first-order TaylorSeer is exact."""
    sigmas = [1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568]
    a = mx.array([2.5, -1.25, 0.75, 4.0], dtype=mx.float32)
    b = mx.array([-0.5, 3.0, 1.0, -2.0], dtype=mx.float32)

    seer = SigmaTaylorSeer(compute_steps={0, 2, 5, 6, 7})
    for idx, s in enumerate(sigmas):
        true_v = a * s + b
        if seer.should_compute(idx):
            seer.record(s, true_v)
            pred_v = true_v
        else:
            pred_v = seer.predict(s)
        mx.eval(pred_v, true_v)
        if idx >= 2:
            # Once 2 anchors are recorded, linear trajectory extrapolation must be exact
            np.testing.assert_allclose(np.asarray(pred_v), np.asarray(true_v), atol=1e-5)


def test_step_zero_always_computed():
    seer = SigmaTaylorSeer(compute_steps={3, 6, 7})
    assert seer.should_compute(0) is True
    seer.record(1.0, mx.ones((4,), dtype=mx.float32))
    assert seer.should_compute(1) is False
    # With a single anchor, predict falls back to the anchor value
    pred = seer.predict(0.95)
    mx.eval(pred)
    np.testing.assert_allclose(np.asarray(pred), np.ones((4,), dtype=np.float32))

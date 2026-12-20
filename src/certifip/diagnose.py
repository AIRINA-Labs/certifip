"""diagnose.py — convergence diagnostics for fixed-point iterations.

Light-weight tools to turn a residual trajectory into a human-interpretable
read: empirical contraction factor, stopping-rule tests, and a Richardson-style
extrapolation of the limit.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class ContractionEstimate:
    """Empirical contraction factor estimated from a residual trajectory."""

    factor: float
    window: int
    n_samples: int


def contraction_estimate(
    residuals: NDArray[np.float64],
    *,
    window: int = 10,
) -> ContractionEstimate:
    """Geometric-mean of ratios `res[k+1]/res[k]` over the last `window` entries.

    When the residual trajectory is monotone and bounded below, this is the
    empirical Lipschitz constant of `T` restricted to the iteration trajectory.
    """
    if len(residuals) < 2:
        return ContractionEstimate(factor=float("nan"), window=window, n_samples=len(residuals))
    arr = np.asarray(residuals, dtype=np.float64)
    tail = arr[-min(window + 1, len(arr)) :]
    ratios = tail[1:] / np.where(tail[:-1] > 0, tail[:-1], 1e-30)
    ratios = ratios[np.isfinite(ratios) & (ratios > 0)]
    if ratios.size == 0:
        return ContractionEstimate(factor=float("nan"), window=window, n_samples=len(arr))
    return ContractionEstimate(
        factor=float(np.exp(np.mean(np.log(ratios)))),
        window=window,
        n_samples=len(arr),
    )


def residual_log(residuals: NDArray[np.float64]) -> dict[str, float | int]:
    """Summary statistics for a residual trajectory, meant for logging."""
    arr = np.asarray(residuals, dtype=np.float64)
    if arr.size == 0:
        return {"n_iter": 0, "first": float("nan"), "final": float("nan")}
    return {
        "n_iter": int(arr.size),
        "first": float(arr[0]),
        "final": float(arr[-1]),
        "min": float(arr.min()),
        "contraction_factor": contraction_estimate(arr).factor,
    }

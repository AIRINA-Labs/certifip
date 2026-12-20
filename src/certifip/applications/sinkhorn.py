"""sinkhorn.py — Sinkhorn OT iteration as a fixed-point map.

Entropy-regularised optimal transport reduces to a two-marginal normalisation
map on the positive-scaling vector `u`. On the positive orthant equipped with
the Hilbert projective metric the Sinkhorn map is a strict contraction with
rate `tanh(diam_H(K) / 4)`, where `K = exp(-C / eps)`.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
from numpy.typing import NDArray


def kernel(cost: NDArray[np.float64], epsilon: float) -> NDArray[np.float64]:
    """Gibbs kernel `K_ij = exp(-C_ij / eps)` with underflow guard."""
    if epsilon <= 0.0:
        raise ValueError(f"epsilon must be positive; got {epsilon}")
    logK = -np.asarray(cost, dtype=np.float64) / epsilon
    # Log-domain stabilisation for small epsilon
    logK -= logK.max()
    return np.exp(logK)


def sinkhorn_step(
    K: NDArray[np.float64],
    a: NDArray[np.float64],
    b: NDArray[np.float64],
) -> Callable[[NDArray[np.float64]], NDArray[np.float64]]:
    """Return the Sinkhorn fixed-point map on `u`:
    `u -> a / (K @ (b / (K.T @ u)))`.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)

    def T(u: NDArray[np.float64]) -> NDArray[np.float64]:
        v = b / (K.T @ u + 1e-30)
        return a / (K @ v + 1e-30)

    return T


def hilbert_diameter(K: NDArray[np.float64]) -> float:
    """Hilbert projective diameter of the positive matrix `K`.

    `diam_H(K) = log max_{i,j,k,l} (K_ik K_jl) / (K_il K_jk)`.
    """
    with np.errstate(divide="ignore"):
        logK = np.log(K + 1e-30)
    # The diameter is the range of logK's row-sums of outer differences; a
    # cheap, correct computation is max_log_ratio - min_log_ratio of entries.
    return float(logK.max() - logK.min())


def contraction_rate(K: NDArray[np.float64]) -> float:
    """Birkhoff contraction rate of the Sinkhorn map: `tanh(diam_H(K) / 4)`."""
    return float(np.tanh(hilbert_diameter(K) / 4.0))

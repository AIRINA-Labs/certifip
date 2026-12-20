"""pnp.py — Plug-and-Play ADMM with averaged denoiser.

Standard PnP-ADMM for the reconstruction problem `min 0.5 ||A x - y||^2 + g(x)`
with `prox_g` replaced by a learned averaged denoiser `D`. When `D` is actually
averaged (`||D(x) - D(y)|| <= alpha ||x - y||` with `alpha in (0, 1]`) the ADMM
map on `(x, u)` is nonexpansive and the outer iteration converges.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class PnPConfig:
    rho: float = 1.0
    max_iter: int = 200
    tol: float = 1e-6


def soft_threshold(x: NDArray[np.float64], lam: float) -> NDArray[np.float64]:
    """Soft-thresholding = proximal map of `lam ||.||_1`.

    Firmly nonexpansive, hence (1/2)-averaged: a canonical averaged denoiser
    stand-in for tests and small-scale demos.
    """
    return np.sign(x) * np.maximum(np.abs(x) - lam, 0.0)


def pnp_admm(
    A: NDArray[np.float64],
    y: NDArray[np.float64],
    denoiser: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    *,
    cfg: PnPConfig | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """One-shot PnP-ADMM run. Returns `(x, residuals)`.

    The x-update solves the normal equation
        `(A^T A + rho I) x = A^T y + rho (z - u)`
    with a precomputed Cholesky factor.
    """
    cfg = cfg if cfg is not None else PnPConfig()
    A = np.asarray(A, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = A.shape[1]

    AtA = A.T @ A
    Aty = A.T @ y
    L = np.linalg.cholesky(AtA + cfg.rho * np.eye(n))

    x = np.zeros(n)
    z = np.zeros(n)
    u = np.zeros(n)
    res: list[float] = []

    for _ in range(cfg.max_iter):
        rhs = Aty + cfg.rho * (z - u)
        x_new = np.linalg.solve(L.T, np.linalg.solve(L, rhs))
        z_new = denoiser(x_new + u)
        u_new = u + x_new - z_new
        r = float(np.linalg.norm(x_new - z_new) + np.linalg.norm(z_new - z))
        res.append(r)
        x, z, u = x_new, z_new, u_new
        if r < cfg.tol:
            break

    return x, np.asarray(res)

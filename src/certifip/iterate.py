"""iterate.py — fixed-point iteration schemes.

Each scheme returns `(IterationResult)` carrying the iterate trajectory, residual
trajectory, and a converged flag. Operators are callables `T: ndarray -> ndarray`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from numpy.typing import NDArray

Operator = Callable[[NDArray[np.float64]], NDArray[np.float64]]


@dataclass(frozen=True)
class IterationResult:
    """Outcome of a fixed-point iteration run."""

    x: NDArray[np.float64]
    residuals: NDArray[np.float64]
    converged: bool
    n_iter: int
    extra: dict[str, float | int] = field(default_factory=dict)


def picard(
    T: Operator,
    x0: NDArray[np.float64],
    *,
    max_iter: int = 1000,
    tol: float = 1e-8,
) -> IterationResult:
    """Plain Picard iteration `x_{k+1} = T(x_k)`.

    Correct choice when `T` is a strict contraction (Banach's theorem).
    """
    x = np.asarray(x0, dtype=np.float64).copy()
    res: list[float] = []
    converged = False
    for k in range(max_iter):
        y = T(x)
        r = float(np.linalg.norm(y - x))
        res.append(r)
        x = y
        if r < tol:
            converged = True
            return IterationResult(x=x, residuals=np.asarray(res), converged=True, n_iter=k + 1)
    return IterationResult(
        x=x, residuals=np.asarray(res), converged=converged, n_iter=max_iter
    )


def krasnoselskii_mann(
    T: Operator,
    x0: NDArray[np.float64],
    *,
    alpha: float = 0.5,
    max_iter: int = 2000,
    tol: float = 1e-8,
) -> IterationResult:
    """Krasnoselskii-Mann: `x_{k+1} = (1-alpha) x_k + alpha T(x_k)`.

    Weakly convergent in Hilbert space when `T` is nonexpansive and `alpha in (0,1)`.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must lie in (0, 1); got {alpha}")
    x = np.asarray(x0, dtype=np.float64).copy()
    res: list[float] = []
    converged = False
    for k in range(max_iter):
        y = (1.0 - alpha) * x + alpha * T(x)
        r = float(np.linalg.norm(y - x))
        res.append(r)
        x = y
        if r < tol:
            converged = True
            return IterationResult(x=x, residuals=np.asarray(res), converged=True, n_iter=k + 1)
    return IterationResult(
        x=x, residuals=np.asarray(res), converged=converged, n_iter=max_iter
    )


def halpern(
    T: Operator,
    x0: NDArray[np.float64],
    anchor: NDArray[np.float64],
    *,
    max_iter: int = 2000,
    tol: float = 1e-8,
) -> IterationResult:
    """Halpern iteration: `x_{k+1} = beta_k * anchor + (1 - beta_k) T(x_k)`,
    with `beta_k = 1/(k+2)`.

    Strongly convergent for nonexpansive `T` on a Hilbert space to the point of
    `Fix(T)` closest to `anchor`.
    """
    x = np.asarray(x0, dtype=np.float64).copy()
    a = np.asarray(anchor, dtype=np.float64)
    res: list[float] = []
    converged = False
    for k in range(max_iter):
        beta = 1.0 / (k + 2.0)
        y = beta * a + (1.0 - beta) * T(x)
        r = float(np.linalg.norm(y - x))
        res.append(r)
        x = y
        if r < tol:
            converged = True
            return IterationResult(x=x, residuals=np.asarray(res), converged=True, n_iter=k + 1)
    return IterationResult(
        x=x, residuals=np.asarray(res), converged=converged, n_iter=max_iter
    )


def anderson_safeguarded(
    T: Operator,
    x0: NDArray[np.float64],
    *,
    m: int = 5,
    eta: float = 1.0,
    safeguard_ratio: float = 0.99,
    max_iter: int = 500,
    tol: float = 1e-8,
) -> IterationResult:
    """Type-II Anderson acceleration with Picard safeguard.

    On each step, propose an Anderson update; if its residual exceeds
    `safeguard_ratio` times the Picard residual, fall back to the Picard step.
    `extra["safeguards"]` counts the triggers.
    """
    x = np.asarray(x0, dtype=np.float64).copy()
    gx = T(x)
    F: list[NDArray[np.float64]] = [gx - x]
    G: list[NDArray[np.float64]] = [gx.copy()]
    residuals: list[float] = [float(np.linalg.norm(F[-1]))]
    sg = 0

    for k in range(1, max_iter):
        picard_x = G[-1]
        picard_res = float(np.linalg.norm(T(picard_x) - picard_x))

        if len(F) < 2:
            x_new = G[-1]
            gx_new = T(x_new)
            G.append(gx_new)
            F.append(gx_new - x_new)
            residuals.append(float(np.linalg.norm(F[-1])))
            x = x_new
            if residuals[-1] < tol:
                return IterationResult(
                    x=x,
                    residuals=np.asarray(residuals),
                    converged=True,
                    n_iter=k + 1,
                    extra={"safeguards": sg, "m": m},
                )
            continue

        mk = min(len(F) - 1, m)
        dF = np.column_stack([F[-i] - F[-i - 1] for i in range(1, mk + 1)])
        dG = np.column_stack([G[-i] - G[-i - 1] for i in range(1, mk + 1)])
        gamma, *_ = np.linalg.lstsq(dF, F[-1], rcond=None)
        x_cand = G[-1] - dG @ gamma
        x_cand = (1.0 - eta) * x + eta * x_cand
        gx_cand = T(x_cand)
        anderson_res = float(np.linalg.norm(gx_cand - x_cand))

        if anderson_res > safeguard_ratio * picard_res:
            x_new = picard_x
            gx_new = T(x_new)
            sg += 1
        else:
            x_new = x_cand
            gx_new = gx_cand

        G.append(gx_new)
        F.append(gx_new - x_new)
        residuals.append(float(np.linalg.norm(F[-1])))
        x = x_new
        if residuals[-1] < tol:
            return IterationResult(
                x=x,
                residuals=np.asarray(residuals),
                converged=True,
                n_iter=k + 1,
                extra={"safeguards": sg, "m": m},
            )

    return IterationResult(
        x=x,
        residuals=np.asarray(residuals),
        converged=residuals[-1] < tol,
        n_iter=max_iter,
        extra={"safeguards": sg, "m": m},
    )

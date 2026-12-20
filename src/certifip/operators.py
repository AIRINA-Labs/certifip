"""operators.py — deterministic test operators.

Factories for affine operators with controlled spectral properties, used across
the examples, tests, and benchmarks. All factories accept a seed so the
constructions are reproducible.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
from numpy.typing import NDArray

Operator = Callable[[NDArray[np.float64]], NDArray[np.float64]]


def affine_contraction(
    dim: int = 50,
    *,
    lipschitz: float = 0.7,
    seed: int = 0,
) -> tuple[Operator, NDArray[np.float64], NDArray[np.float64]]:
    """Affine operator `x -> A x + b` with `||A||_op = lipschitz`.

    Returns `(T, A, b)`. Singular values interpolate from `lipschitz` down to
    `lipschitz * 0.3`, so the operator is strictly contractive when
    `lipschitz < 1`.
    """
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((dim, dim))
    U, _, Vt = np.linalg.svd(A, full_matrices=False)
    s = np.linspace(lipschitz, lipschitz * 0.3, dim)
    A_rescaled = (U * s) @ Vt
    b = rng.standard_normal(dim)

    def T(x: NDArray[np.float64]) -> NDArray[np.float64]:
        return A_rescaled @ x + b

    return T, A_rescaled, b


def random_nonexpansive(
    dim: int = 50,
    *,
    alpha: float = 0.5,
    seed: int = 1,
) -> tuple[Operator, NDArray[np.float64]]:
    """Averaged nonexpansive `T = (1-alpha) I + alpha Q` for random orthogonal `Q`.

    `||T||_op <= 1`; `T` has fixed points in general (eigenspace of `Q` at 1).
    """
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((dim, dim))
    Q, _ = np.linalg.qr(A)

    def T(x: NDArray[np.float64]) -> NDArray[np.float64]:
        return (1 - alpha) * x + alpha * (Q @ x)

    return T, Q

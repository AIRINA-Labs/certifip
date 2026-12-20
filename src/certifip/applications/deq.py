"""deq.py — Deep Equilibrium Model adapters.

A DEQ layer is defined by a parametric operator `T_theta(z, x)` and the implicit
output `z* = T_theta(z*, x)`. certifip treats `T_theta(., x)` as a fixed-point
map in `z` and runs the `iterate.*` schemes against it. This submodule gives a
numpy-only reference implementation and a PyTorch adapter stub.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
from numpy.typing import NDArray


def fix_input(
    T: Callable[[NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]],
    x: NDArray[np.float64],
) -> Callable[[NDArray[np.float64]], NDArray[np.float64]]:
    """Curry an input vector `x` into a two-argument DEQ operator so it becomes
    a one-argument fixed-point map suitable for `iterate.*`.
    """
    x = np.asarray(x, dtype=np.float64)

    def T_fixed(z: NDArray[np.float64]) -> NDArray[np.float64]:
        return T(z, x)

    return T_fixed


def contractive_linear_deq(
    d_z: int = 64,
    d_x: int = 16,
    *,
    lipschitz: float = 0.9,
    seed: int = 0,
) -> Callable[[NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]]:
    """Reference DEQ operator `T(z, x) = tanh(W_z z + W_x x)`.

    `W_z` is rescaled so that the operator's Lipschitz constant in `z` is at
    most `lipschitz` (via `||W_z|| <= lipschitz`, since `tanh` is 1-Lipschitz).
    Used in tests and examples; not a trained layer.
    """
    rng = np.random.default_rng(seed)
    W_z = rng.standard_normal((d_z, d_z))
    U, _, Vt = np.linalg.svd(W_z, full_matrices=False)
    s = np.linspace(lipschitz, lipschitz * 0.5, d_z)
    W_z = (U * s) @ Vt
    W_x = rng.standard_normal((d_z, d_x)) * 0.1

    def T(z: NDArray[np.float64], x: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.tanh(W_z @ z + W_x @ x)

    return T

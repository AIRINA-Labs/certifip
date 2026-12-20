"""Entropy-regularised OT between two random 1D distributions.

Builds the cost matrix, certifies the Hilbert contraction rate of the Sinkhorn
map, iterates it with plain Picard, and prints the converged marginals.

Run:
    python examples/applications/sinkhorn/sinkhorn_demo.py
"""
from __future__ import annotations

import numpy as np

from certifip.applications import sinkhorn
from certifip.iterate import picard

rng = np.random.default_rng(0)
n, m = 50, 60
x = np.linspace(0, 1, n)
y = np.linspace(0, 1, m)
C = (x[:, None] - y[None, :]) ** 2

a = rng.dirichlet(np.ones(n))
b = rng.dirichlet(np.ones(m))

for eps in (1.0, 0.1, 0.01):
    K = sinkhorn.kernel(C, epsilon=eps)
    rate = sinkhorn.contraction_rate(K)
    T = sinkhorn.sinkhorn_step(K, a, b)
    res = picard(T, np.ones(n), max_iter=2000, tol=1e-10)
    print(
        f"epsilon = {eps:5.2f}  "
        f"Hilbert diam = {sinkhorn.hilbert_diameter(K):7.3f}  "
        f"contraction rate = {rate:.4f}  "
        f"converged in {res.n_iter} iters  "
        f"final residual = {res.residuals[-1]:.2e}"
    )

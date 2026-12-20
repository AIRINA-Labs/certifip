"""Plug-and-Play ADMM on a small compressed-sensing recovery.

Uses soft-thresholding as a stand-in averaged denoiser; a real PnP workflow
would plug in a learned averaged denoiser (e.g. an averaged DRUNet).

Run:
    python examples/applications/pnp_admm/pnp_demo.py
"""
from __future__ import annotations

import numpy as np

from certifip.applications.pnp import PnPConfig, pnp_admm, soft_threshold

rng = np.random.default_rng(0)
n, p = 80, 120
A = rng.standard_normal((n, p)) / np.sqrt(n)

x_true = np.zeros(p)
support = rng.choice(p, size=8, replace=False)
x_true[support] = rng.standard_normal(8)

y = A @ x_true + 0.005 * rng.standard_normal(n)

x_hat, residuals = pnp_admm(
    A, y, denoiser=lambda z: soft_threshold(z, lam=0.03),
    cfg=PnPConfig(rho=1.0, max_iter=300, tol=1e-7),
)

mse = float(np.mean((x_hat - x_true) ** 2))
print(f"PnP-ADMM: {len(residuals)} iters, final residual = {residuals[-1]:.3e}, MSE = {mse:.3e}")

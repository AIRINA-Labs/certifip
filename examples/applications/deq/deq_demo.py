"""Minimal DEQ forward pass: certify the Lipschitz regime, iterate, report.

Run:
    python examples/applications/deq/deq_demo.py
"""
from __future__ import annotations

import numpy as np

from certifip.applications import deq
from certifip.certify import certify_lipschitz
from certifip.iterate import anderson_safeguarded, picard

rng = np.random.default_rng(0)

T_two_arg = deq.contractive_linear_deq(d_z=64, d_x=16, lipschitz=0.9, seed=0)
x = 0.1 * rng.standard_normal(16)
T = deq.fix_input(T_two_arg, x)

cert = certify_lipschitz(T, dim=64, n_pairs=1500, rng=rng)
print(f"Lipschitz estimate: {cert.estimate:.4f}  "
      f"upper CI (95%): {cert.upper_ci:.4f}  "
      f"regime: {cert.regime.value}")

z0 = np.zeros(64)
res_pic = picard(T, z0, max_iter=500, tol=1e-8)
res_and = anderson_safeguarded(T, z0, m=5, max_iter=500, tol=1e-8)

print(f"Picard converged in {res_pic.n_iter} iters, final residual {res_pic.residuals[-1]:.2e}")
print(f"Anderson converged in {res_and.n_iter} iters, final residual {res_and.residuals[-1]:.2e} "
      f"(safeguards used: {res_and.extra['safeguards']})")

"""Certify Lipschitz regime for a few known operators.

Sanity-check that `certifip.certify.certify_lipschitz` returns the expected
verdict on operators we construct with known spectral norm.
"""
from __future__ import annotations

import numpy as np

from certifip.certify import certify_lipschitz
from certifip.operators import affine_contraction, random_nonexpansive

rng = np.random.default_rng(0)

cases = {
    "strict contraction L=0.5": affine_contraction(dim=50, lipschitz=0.5, seed=0)[0],
    "strict contraction L=0.9": affine_contraction(dim=50, lipschitz=0.9, seed=1)[0],
    "averaged nonexpansive":    random_nonexpansive(dim=50, alpha=0.5, seed=2)[0],
    "blow-up (2 x)":            lambda x: 2.0 * x,
}

for name, T in cases.items():
    cert = certify_lipschitz(T, dim=50, n_pairs=1500, rng=rng)
    print(f"{name:35s} -> estimate={cert.estimate:.3f}  "
          f"upper_ci={cert.upper_ci:.3f}  regime={cert.regime.value}")

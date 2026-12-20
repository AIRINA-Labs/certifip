"""Head-to-head on a nonexpansive operator: Picard vs KM vs Halpern vs Anderson.

Reproduces the comparison in Figure 1(b) of the paper, in tabular form.
"""
from __future__ import annotations

import numpy as np

from certifip.iterate import (
    anderson_safeguarded,
    halpern,
    krasnoselskii_mann,
    picard,
)
from certifip.operators import random_nonexpansive

rng = np.random.default_rng(0)
T, Q = random_nonexpansive(dim=100, alpha=0.5, seed=0)
x0 = rng.standard_normal(100)

print(f"{'scheme':<30} {'n_iter':>8} {'final_res':>14}")
for name, result in {
    "Picard":           picard(T, x0, max_iter=2000, tol=1e-6),
    "KM alpha=0.5":     krasnoselskii_mann(T, x0, alpha=0.5, max_iter=5000, tol=1e-6),
    "Halpern":          halpern(T, x0, anchor=np.zeros(100), max_iter=5000, tol=1e-6),
    "Anderson(m=5)+sg": anderson_safeguarded(T, x0, m=5, max_iter=2000, tol=1e-6),
}.items():
    print(f"{name:<30} {result.n_iter:>8d} {result.residuals[-1]:>14.3e}")

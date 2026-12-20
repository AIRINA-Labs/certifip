"""Convergence-rate sweep across iteration schemes on a family of operators.

Runs Picard, KM, Halpern, and Anderson-safeguarded on affine contractions of
varying Lipschitz constant and on averaged-nonexpansive operators. Dumps a
JSON table of (scheme, L, n_iter, final_residual) tuples for cross-plot.

Run:
    python benchmarks/convergence_sweep.py --out data/convergence_sweep.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from certifip.iterate import (
    anderson_safeguarded,
    halpern,
    krasnoselskii_mann,
    picard,
)
from certifip.operators import affine_contraction, random_nonexpansive


def sweep_contractions(dim: int = 50, Ls=(0.3, 0.5, 0.7, 0.9, 0.95)) -> list[dict]:
    rows: list[dict] = []
    for L in Ls:
        T, _, _ = affine_contraction(dim=dim, lipschitz=L, seed=int(L * 1000))
        x0 = np.zeros(dim)
        for name, result in {
            "picard":   picard(T, x0, max_iter=1000, tol=1e-9),
            "anderson": anderson_safeguarded(T, x0, m=5, max_iter=1000, tol=1e-9),
        }.items():
            rows.append(
                {
                    "regime": "strict_contraction",
                    "scheme": name,
                    "L": L,
                    "dim": dim,
                    "n_iter": result.n_iter,
                    "final_residual": float(result.residuals[-1]),
                    "converged": result.converged,
                }
            )
    return rows


def sweep_nonexpansive(dim: int = 50, seeds=(0, 1, 2)) -> list[dict]:
    rows: list[dict] = []
    for seed in seeds:
        T, _ = random_nonexpansive(dim=dim, alpha=0.5, seed=seed)
        rng = np.random.default_rng(seed + 100)
        x0 = rng.standard_normal(dim)
        anchor = np.zeros(dim)
        for name, result in {
            "km_alpha_0.5": krasnoselskii_mann(T, x0, alpha=0.5, max_iter=3000, tol=1e-6),
            "halpern":      halpern(T, x0, anchor=anchor, max_iter=3000, tol=1e-6),
            "picard":       picard(T, x0, max_iter=3000, tol=1e-6),
        }.items():
            rows.append(
                {
                    "regime": "nonexpansive",
                    "scheme": name,
                    "seed": seed,
                    "dim": dim,
                    "n_iter": result.n_iter,
                    "final_residual": float(result.residuals[-1]),
                    "converged": result.converged,
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="data/convergence_sweep.json")
    args = parser.parse_args()

    rows = sweep_contractions() + sweep_nonexpansive()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2))
    print(f"Wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()

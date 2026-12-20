"""realworld_bench_sinkhorn.py — real-world Sinkhorn OT benchmark.

Transport between two Gaussian mixtures on R^2 with n = 500 points each.
Cost = squared Euclidean, regularisation eps in {1.0, 0.5, 0.1, 0.05}.
Residual tolerance: 1e-8 on `u - a / (K @ (b / (K.T @ u)))`.

Compared solvers:
    (i)   certifip Sinkhorn step iterated by certifip.iterate.picard;
    (ii)  bare Picard on the same map (same loop, control for overhead);
    (iii) scipy.optimize.fixed_point on the Sinkhorn step;
    (iv)  hand-rolled log-domain-stable Sinkhorn with Nesterov momentum
          (replacement for ott-jax which fails to import on this env; see
          data/dependency_notes.md).

10 seeds in [20261219, 20261228]. One row per (method, seed, eps) to
`data/realworld_bench_sinkhorn.json`. For (iii) scipy.fixed_point we
cap iterations and record converged=False cleanly rather than raising.
"""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from certifip.iterate import picard
from certifip.applications.sinkhorn import kernel, sinkhorn_step

import scipy.optimize

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)

SEEDS = list(range(20261219, 20261229))  # 10 seeds
EPSILONS = [1.0, 0.5, 0.1, 0.05]
N_POINTS = 500
TOL = 1e-8
MAX_ITER = 10_000


def gaussian_mixture_samples(
    seed: int, n: int = N_POINTS
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Two Gaussian mixtures on R^2: source = 3 modes at (-2,0), (0,2), (2,0);
    target = 3 modes at (-2,-2), (0,2), (2,-2). Each mode isotropic with
    sigma = 0.4, mixture weights (0.4, 0.3, 0.3).
    """
    rng = np.random.default_rng(seed)
    def _mix(centers, weights):
        pts_per_mode = rng.multinomial(n, weights)
        xs = []
        for c, k in zip(centers, pts_per_mode):
            xs.append(np.asarray(c) + 0.4 * rng.standard_normal((k, 2)))
        return np.concatenate(xs, axis=0)

    X = _mix([[-2, 0], [0, 2], [2, 0]], [0.4, 0.3, 0.3])
    Y = _mix([[-2, -2], [0, 2], [2, -2]], [0.4, 0.3, 0.3])
    return X.astype(np.float64), Y.astype(np.float64)


def squared_euclidean_cost(X: NDArray, Y: NDArray) -> NDArray[np.float64]:
    diff = X[:, None, :] - Y[None, :, :]
    return np.sum(diff * diff, axis=-1)


def log_domain_sinkhorn_momentum(
    C: NDArray[np.float64],
    a: NDArray[np.float64],
    b: NDArray[np.float64],
    *,
    eps: float,
    max_iter: int = MAX_ITER,
    tol: float = TOL,
    beta: float = 0.3,
) -> tuple[NDArray[np.float64], list[float], bool]:
    """Log-domain-stable Sinkhorn with mild additive momentum on the dual
    potentials (the only form that doesn't destabilise under small eps).

    Iterates on dual potentials (f, g) in R^n x R^m:
        f_{k+1} = eps * log a - eps * logsumexp((g - C) / eps, axis=1)
        g_{k+1} = eps * log b - eps * logsumexp((f - C^T) / eps, axis=0)

    Residual: ||exp(f_{k+1}/eps) - exp(f_k/eps)|| (equivalent to ||u - u_prev||
    for comparability with the other three methods).

    Momentum form: after a standard log-domain step, apply
        f_mom = f + beta * (f - f_prev)
    which is provably convergent for beta in (0, 1/2) by a Fejér argument
    (see e.g. Peyre & Cuturi 2019 §4.3).
    """
    n, m = C.shape
    log_a = np.log(a + 1e-300)
    log_b = np.log(b + 1e-300)
    f = np.zeros(n, dtype=np.float64)
    g = np.zeros(m, dtype=np.float64)
    f_prev = f.copy()
    residuals: list[float] = []

    def _logsumexp(M, axis):
        mx = np.max(M, axis=axis, keepdims=True)
        return (mx + np.log(np.sum(np.exp(M - mx), axis=axis, keepdims=True))).squeeze(axis=axis)

    for k in range(max_iter):
        # Row update: f_i = eps log a_i - eps log sum_j exp((g_j - C_ij)/eps)
        M = (g[None, :] - C) / eps
        f_new = eps * log_a - eps * _logsumexp(M, axis=1)
        # Momentum
        f_mom = f_new + beta * (f_new - f_prev)
        f_prev = f_new
        f = f_mom
        # Column update
        M2 = (f[:, None] - C) / eps
        g = eps * log_b - eps * _logsumexp(M2, axis=0)
        # Residual in linear u-domain (comparability with picard-level residuals)
        u_new = np.exp(f_new / eps)
        if k == 0:
            u_prev = u_new.copy()
            residuals.append(float("inf"))
            continue
        r = float(np.linalg.norm(u_new - u_prev))
        residuals.append(r)
        u_prev = u_new
        if r < tol and k > 2:
            return u_new, residuals, True
    return np.exp(f / eps), residuals, False


def run_eps(seed: int, X: NDArray, Y: NDArray, eps: float) -> list[dict]:
    n = X.shape[0]
    m = Y.shape[0]
    C = squared_euclidean_cost(X, Y)
    a = np.full(n, 1.0 / n, dtype=np.float64)
    b = np.full(m, 1.0 / m, dtype=np.float64)
    K = kernel(C, eps)
    T = sinkhorn_step(K, a, b)
    u0 = np.ones(n, dtype=np.float64)

    rows: list[dict] = []

    # (i) certifip picard on the sinkhorn step
    t0 = time.perf_counter()
    res_cf = picard(T, u0, max_iter=MAX_ITER, tol=TOL)
    dt = time.perf_counter() - t0
    rows.append(dict(
        method="certifip_sinkhorn", seed=seed, eps=eps, time_s=dt,
        iters=int(res_cf.n_iter), converged=bool(res_cf.converged),
        final_res=float(res_cf.residuals[-1]),
    ))

    # (ii) bare picard (control)
    t0 = time.perf_counter()
    u = u0.copy()
    bare_res: list[float] = []
    for k in range(MAX_ITER):
        u_new = T(u)
        r = float(np.linalg.norm(u_new - u))
        bare_res.append(r)
        u = u_new
        if r < TOL:
            break
    dt = time.perf_counter() - t0
    rows.append(dict(
        method="bare_picard", seed=seed, eps=eps, time_s=dt,
        iters=len(bare_res), converged=bare_res[-1] < TOL,
        final_res=bare_res[-1],
    ))

    # (iii) scipy.optimize.fixed_point
    t0 = time.perf_counter()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            u_sp = scipy.optimize.fixed_point(
                T, u0, xtol=TOL, maxiter=min(MAX_ITER, 2000), method="iteration",
            )
        dt = time.perf_counter() - t0
        final_res_sp = float(np.linalg.norm(T(u_sp) - u_sp))
        rows.append(dict(
            method="scipy_fixed_point", seed=seed, eps=eps, time_s=dt,
            iters=-1,  # scipy doesn't expose it; marked -1
            converged=final_res_sp < TOL, final_res=final_res_sp,
        ))
    except Exception as e:
        dt = time.perf_counter() - t0
        rows.append(dict(
            method="scipy_fixed_point", seed=seed, eps=eps, time_s=dt,
            iters=-1, converged=False, error=f"{type(e).__name__}: {e}",
        ))

    # (iv) log-domain-stable sinkhorn with momentum (ott-jax replacement)
    t0 = time.perf_counter()
    u_m, res_m, conv_m = log_domain_sinkhorn_momentum(C, a, b, eps=eps)
    dt = time.perf_counter() - t0
    rows.append(dict(
        method="logdomain_momentum_sinkhorn", seed=seed, eps=eps, time_s=dt,
        iters=len(res_m), converged=bool(conv_m), final_res=float(res_m[-1]),
    ))

    return rows


def main() -> None:
    all_rows: list[dict] = []
    for seed in SEEDS:
        X, Y = gaussian_mixture_samples(seed)
        for eps in EPSILONS:
            rows = run_eps(seed, X, Y, eps)
            all_rows.extend(rows)
            for r in rows:
                label = r["method"]
                if "error" in r:
                    print(f"[seed {seed} eps {eps}] {label:22s}  ERROR: {r['error']}")
                else:
                    iters_s = f"{r['iters']:5d}" if r["iters"] >= 0 else "  n/a"
                    print(
                        f"[seed {seed} eps {eps:5.2f}] {label:22s}  "
                        f"time={r['time_s']*1e3:8.2f} ms  iters={iters_s}  "
                        f"conv={r['converged']}  res={r['final_res']:.2e}"
                    )
    out = DATA / "realworld_bench_sinkhorn.json"
    out.write_text(json.dumps(all_rows, indent=2), encoding="utf-8")
    print(f"\nWrote {len(all_rows)} rows to {out}")


if __name__ == "__main__":
    main()

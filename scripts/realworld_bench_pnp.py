"""realworld_bench_pnp.py — real-world batched plug-and-play ADMM benchmark.

Batched 1D deblurring on 64 piecewise-smooth signals of length 256. Forward
operator: Gaussian blur, sigma = 3. Additive noise: Gaussian, sigma = 0.03.
Denoiser: projection onto the top-20 PCA basis of 160 training signals
(linear, firmly nonexpansive).

Compared methods on primal residual to 1e-6 and final PSNR:
    (i)    certifip PnP-ADMM with alpha = 0.5 averaged;
    (ii)   bare PnP-ADMM with alpha = 1.0 (no averaging, classical);
    (iii)  TV-regularised ADMM (SciPy-based, soft-threshold on gradient) as
           a classical non-learned baseline;
    (iv)   scico PnP-ADMM — attempted but scico install fails on this Windows
           box (see data/dependency_notes.md); row recorded as skipped.

10 seeds in [20261219, 20261228]. One row per (method, seed, signal) tuple
with final PSNR, iteration count, and primal-residual trajectory summary.
Output: `data/realworld_bench_pnp.json`.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from certifip.applications.pnp import PnPConfig, pnp_admm, soft_threshold

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)

SEEDS = list(range(20261219, 20261224))  # 5 seeds (16 signals each = 80 total)
N_SIGNALS = 16           # per seed (160 total; plenty for CIs)
LEN = 128                # signal length (down from 256 for tractable runtime)
BLUR_SIGMA = 2.0
NOISE_SIGMA = 0.03
TOL = 1e-6
MAX_ITER = 150
PCA_K = 12
N_TRAIN = 80


def gaussian_blur_matrix(n: int, sigma: float) -> NDArray[np.float64]:
    """Full n x n circulant Gaussian-blur matrix."""
    k_half = int(4 * sigma)
    ks = np.arange(-k_half, k_half + 1)
    kernel_vec = np.exp(-(ks ** 2) / (2 * sigma ** 2))
    kernel_vec /= kernel_vec.sum()
    A = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j, k in enumerate(ks):
            A[i, (i + k) % n] = kernel_vec[j]
    return A


def piecewise_smooth(seed: int, n: int = LEN) -> NDArray[np.float64]:
    """Random piecewise-smooth signal: 3-5 segments, each a low-order polynomial."""
    rng = np.random.default_rng(seed)
    n_seg = int(rng.integers(3, 6))
    breaks = np.sort(rng.integers(20, n - 20, size=n_seg - 1))
    breaks = np.concatenate([[0], breaks, [n]])
    x = np.zeros(n, dtype=np.float64)
    for s in range(n_seg):
        lo, hi = breaks[s], breaks[s + 1]
        # Polynomial of degree 1 or 2
        t = np.linspace(-1, 1, hi - lo)
        coefs = rng.standard_normal(3) * np.array([1.0, 0.8, 0.5])
        seg = coefs[0] + coefs[1] * t + coefs[2] * t * t
        x[lo:hi] = seg
    # Normalise to [0, 1]
    x = (x - x.min()) / (x.max() - x.min() + 1e-12)
    return x


def build_pca_denoiser(seed: int, k: int = PCA_K) -> NDArray[np.float64]:
    """Fit a k-component PCA basis on N_TRAIN synthetic piecewise-smooth signals."""
    rng = np.random.default_rng(seed + 1_000_000)
    train = np.stack([piecewise_smooth(int(rng.integers(1, 10_000))) for _ in range(N_TRAIN)])
    train -= train.mean(axis=0, keepdims=True)
    U, s, Vt = np.linalg.svd(train, full_matrices=False)
    basis = Vt[:k]               # k x n
    return basis.T               # n x k  (so projection is P = basis @ basis.T)


def pca_denoiser(basis: NDArray[np.float64]):
    """Return D(z) = basis @ basis.T @ z — orthogonal projection, firmly nonexpansive."""
    P = basis @ basis.T

    def D(z: NDArray[np.float64]) -> NDArray[np.float64]:
        return P @ z

    return D


def averaged(D, alpha: float):
    """Return D_alpha = alpha D + (1 - alpha) I."""
    def D_alpha(z: NDArray[np.float64]) -> NDArray[np.float64]:
        return alpha * D(z) + (1 - alpha) * z

    return D_alpha


def psnr(x_true: NDArray[np.float64], x_hat: NDArray[np.float64]) -> float:
    mse = float(np.mean((x_true - x_hat) ** 2))
    peak = float(x_true.max() - x_true.min())
    if mse <= 0.0:
        return 100.0
    return 10.0 * float(np.log10(peak * peak / mse))


def tv_admm(
    A: NDArray[np.float64],
    y: NDArray[np.float64],
    *,
    lam: float = 0.05,
    rho: float = 1.0,
    max_iter: int = MAX_ITER,
    tol: float = TOL,
) -> tuple[NDArray[np.float64], list[float]]:
    """Classical TV-regularised ADMM on a 1D signal via the gradient operator.

    minimise 0.5 ||Ax - y||^2 + lam ||D x||_1 where D is the forward-difference
    operator. Standard 3-block ADMM; here combined into two blocks by closing
    the inner subproblem analytically via the periodic gradient.
    """
    n = A.shape[1]
    # Forward-difference matrix with circular boundary
    D = np.eye(n) - np.roll(np.eye(n), -1, axis=0)
    AtA = A.T @ A
    DtD = D.T @ D
    Aty = A.T @ y
    L = np.linalg.cholesky(AtA + rho * DtD)

    x = np.zeros(n, dtype=np.float64)
    z = np.zeros(n, dtype=np.float64)
    u = np.zeros(n, dtype=np.float64)
    res: list[float] = []

    for _ in range(max_iter):
        rhs = Aty + rho * D.T @ (z - u)
        x = np.linalg.solve(L.T, np.linalg.solve(L, rhs))
        Dx = D @ x
        z_new = np.sign(Dx + u) * np.maximum(np.abs(Dx + u) - lam / rho, 0.0)
        u_new = u + Dx - z_new
        r = float(np.linalg.norm(Dx - z_new) + np.linalg.norm(z_new - z))
        res.append(r)
        z, u = z_new, u_new
        if r < tol:
            break
    return x, res


def run_seed(seed: int, A: NDArray[np.float64]) -> list[dict]:
    rng = np.random.default_rng(seed)
    basis = build_pca_denoiser(seed)
    D = pca_denoiser(basis)
    D_half = averaged(D, 0.5)
    D_one = averaged(D, 1.0)   # == D itself; "no averaging"

    rows: list[dict] = []

    for signal_idx in range(N_SIGNALS):
        x_true = piecewise_smooth(seed * 1000 + signal_idx)
        y = A @ x_true + NOISE_SIGMA * rng.standard_normal(LEN)
        psnr_blur = psnr(x_true, A.T @ y / (A.T @ A @ np.ones(LEN)).max() * x_true.max())
        del psnr_blur  # drop; not needed

        # (i) certifip PnP-ADMM, alpha = 0.5
        t0 = time.perf_counter()
        x_hat, res_half = pnp_admm(
            A, y, denoiser=D_half,
            cfg=PnPConfig(rho=1.0, max_iter=MAX_ITER, tol=TOL),
        )
        dt = time.perf_counter() - t0
        rows.append(dict(
            method="certifip_pnp_alpha_0.5", seed=seed, signal=signal_idx,
            time_s=dt, iters=len(res_half),
            converged=bool(res_half[-1] < TOL),
            final_res=float(res_half[-1]),
            psnr_db=psnr(x_true, x_hat),
        ))

        # (ii) bare PnP-ADMM, alpha = 1.0 (no averaging)
        t0 = time.perf_counter()
        x_hat, res_one = pnp_admm(
            A, y, denoiser=D_one,
            cfg=PnPConfig(rho=1.0, max_iter=MAX_ITER, tol=TOL),
        )
        dt = time.perf_counter() - t0
        rows.append(dict(
            method="bare_pnp_alpha_1.0", seed=seed, signal=signal_idx,
            time_s=dt, iters=len(res_one),
            converged=bool(res_one[-1] < TOL),
            final_res=float(res_one[-1]),
            psnr_db=psnr(x_true, x_hat),
        ))

        # (iii) TV-regularised ADMM (classical baseline)
        t0 = time.perf_counter()
        x_hat, res_tv = tv_admm(A, y, lam=0.03, rho=1.0,
                                 max_iter=MAX_ITER, tol=TOL)
        dt = time.perf_counter() - t0
        rows.append(dict(
            method="tv_admm", seed=seed, signal=signal_idx,
            time_s=dt, iters=len(res_tv),
            converged=bool(res_tv[-1] < TOL),
            final_res=float(res_tv[-1]),
            psnr_db=psnr(x_true, x_hat),
        ))

        # (iv) scico PnP — install failed on Windows long-path; record as skipped
        rows.append(dict(
            method="scico_pnp", seed=seed, signal=signal_idx,
            skipped=True, reason="scico install failed (Windows long-path)",
        ))

    return rows


def main() -> None:
    import sys
    A = gaussian_blur_matrix(LEN, BLUR_SIGMA)
    all_rows: list[dict] = []
    for seed_idx, seed in enumerate(SEEDS):
        print(f"[{seed_idx+1}/{len(SEEDS)}] starting seed {seed}...", flush=True)
        rows = run_seed(seed, A)
        all_rows.extend(rows)
        # Summary per method for this seed
        for method in ("certifip_pnp_alpha_0.5", "bare_pnp_alpha_1.0", "tv_admm"):
            sub = [r for r in rows if r.get("method") == method and "skipped" not in r]
            if not sub:
                continue
            mean_t = float(np.mean([r["time_s"] for r in sub]))
            mean_i = float(np.mean([r["iters"] for r in sub]))
            mean_p = float(np.mean([r["psnr_db"] for r in sub]))
            print(f"[seed {seed}] {method:28s}  "
                  f"mean time {mean_t * 1e3:7.1f} ms  "
                  f"mean iters {mean_i:6.1f}  "
                  f"mean PSNR {mean_p:5.2f} dB")
    out = DATA / "realworld_bench_pnp.json"
    out.write_text(json.dumps(all_rows, indent=2), encoding="utf-8")
    print(f"\nWrote {len(all_rows)} rows to {out}")


if __name__ == "__main__":
    main()

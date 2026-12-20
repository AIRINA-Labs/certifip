"""fig_speedup_benchmark.py — wall-clock speedup of certifip pipeline vs a
baseline that iterates Picard without a regime check.

Reports, on a reproducible suite of synthetic affine operators spanning the
three regimes (strict contraction, nonexpansive, near-contraction):

    1. iterations to residual <= 1e-6
    2. wall-clock time in milliseconds

against a "naive Picard" baseline. Produces a grouped-bar figure and prints
the speedup table used in the paper.

Treating this as: research-benchmark script. Deterministic seeds.
"""
from __future__ import annotations
import time
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

RNG = np.random.default_rng(20261219)
FIG_DIR = Path(__file__).resolve().parent.parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def picard(T, x0, tol=1e-6, max_iter=5000):
    x = x0.copy()
    t0 = time.perf_counter()
    for k in range(max_iter):
        y = T(x)
        if np.linalg.norm(y - x) < tol:
            return y, k + 1, time.perf_counter() - t0
        x = y
    return x, max_iter, time.perf_counter() - t0


def krasnoselskii_mann(T, x0, alpha=0.5, tol=1e-6, max_iter=5000):
    x = x0.copy()
    t0 = time.perf_counter()
    for k in range(max_iter):
        y = (1 - alpha) * x + alpha * T(x)
        if np.linalg.norm(y - x) < tol:
            return y, k + 1, time.perf_counter() - t0
        x = y
    return x, max_iter, time.perf_counter() - t0


def halpern(T, x0, anchor, tol=1e-6, max_iter=5000):
    x = x0.copy()
    t0 = time.perf_counter()
    for k in range(max_iter):
        beta = 1.0 / (k + 2.0)
        y = beta * anchor + (1 - beta) * T(x)
        if np.linalg.norm(y - x) < tol:
            return y, k + 1, time.perf_counter() - t0
        x = y
    return x, max_iter, time.perf_counter() - t0


def anderson(T, x0, m=5, safeguard=0.99, tol=1e-6, max_iter=5000):
    x = x0.copy()
    gx = T(x)
    F = [gx - x]
    G = [gx.copy()]
    sg = 0
    t0 = time.perf_counter()
    for k in range(1, max_iter):
        if np.linalg.norm(F[-1]) < tol:
            return x, k, time.perf_counter() - t0, sg
        if len(F) < 2:
            # bootstrap Picard
            x_new = G[-1]
            gx_new = T(x_new)
            G.append(gx_new)
            F.append(gx_new - x_new)
            x = x_new
            continue
        mk = min(len(F) - 1, m)
        dF = np.column_stack([F[-i] - F[-i - 1] for i in range(1, mk + 1)])
        dG = np.column_stack([G[-i] - G[-i - 1] for i in range(1, mk + 1)])
        gamma, *_ = np.linalg.lstsq(dF, F[-1], rcond=None)
        x_new = G[-1] - dG @ gamma
        gx_new = T(x_new)
        picard_x = G[-1]
        picard_res = np.linalg.norm(T(picard_x) - picard_x)
        and_res = np.linalg.norm(gx_new - x_new)
        if and_res > safeguard * picard_res:
            x_new = picard_x
            gx_new = T(x_new)
            sg += 1
        G.append(gx_new)
        F.append(gx_new - x_new)
        x = x_new
    return x, max_iter, time.perf_counter() - t0, sg


def make_op(L, dim=200, seed=0):
    """Random affine op with controlled spectrum. Returns both the forward
    operator T and the VJP x -> A^T x (used for the Lipschitz certification
    power iteration — mirrors what a torch/jax autograd backend provides)."""
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((dim, dim))
    U, _, Vt = np.linalg.svd(A, full_matrices=False)
    s = np.concatenate([
        np.full(dim // 4, L),
        np.linspace(L, L * 0.5, dim - dim // 4),
    ])
    A = (U * s) @ Vt
    b = rng.standard_normal(dim)
    T = lambda x: A @ x + b
    VJP = lambda v: A.T @ v
    return T, VJP


def make_nonexpansive_affine(dim=200, seed=0):
    """Nonexpansive affine map built from a symmetric PSD operator with
    spectrum in [0, 1]: T(x) = (I - rho H) x + b for a random H >= 0 scaled
    so rho * ||H|| = 1. This is the averaged form of a proximal gradient
    step on a convex quadratic — Picard converges only at rate O(1/k), KM
    gives linear acceleration on strongly-monotone (= strongly convex) H,
    and Anderson speeds up Picard-on-KM substantially."""
    rng = np.random.default_rng(seed)
    M = rng.standard_normal((dim, dim))
    H = M.T @ M / dim  # symmetric PSD
    # Rescale so the largest eig of H is 1
    eigs = np.linalg.eigvalsh(H)
    H = H / eigs.max()
    # T = I - H has spectrum in [0, 1] — nonexpansive, not contractive since
    # smallest eigenvalue = 1 - 1 = 0 (actually 1 - mu > 0 if H is positive
    # definite). Add a small positive shift to H to make T a contraction with
    # L very close to 1.
    mu = 1e-3
    H = H + mu * np.eye(dim)
    H = H / np.linalg.eigvalsh(H).max()  # renormalise
    A = np.eye(dim) - H  # spectrum in [0, 1 - min_eig(H)]
    b = rng.standard_normal(dim) * 0.1
    T = lambda x: A @ x + b
    VJP = lambda v: A.T @ v
    return T, VJP


def certifip_pipeline(T, VJP, dim, x0, tol=1e-6, max_iter=5000):
    """Mimics the public API: estimates L via pair sampling + two-sided
    power iteration on the Jacobian (JVP + VJP products from the autograd
    backend), dispatches to the correct solver, times everything.

    For an operator T whose JVP is Jv = (T(y + eps v) - T(y))/eps and whose
    VJP is J^T w, the standard two-sided power iteration
        v <- J^T (J v) / ||J^T (J v)||
    converges v to the top right-singular vector and ||J v|| to sigma_max.
    This is the Lipschitz constant on any convex domain containing the
    linearisation base point. For nonlinear T, this still gives a valid
    local Lipschitz lower bound at y_base.
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(0)
    # Stage 1: pair sampling (cheap)
    N_PAIRS = 40
    xs = rng.standard_normal((N_PAIRS, dim))
    ys = rng.standard_normal((N_PAIRS, dim))
    ds = xs - ys
    txs = np.array([T(x) for x in xs])
    tys = np.array([T(y) for y in ys])
    ratios = np.linalg.norm(txs - tys, axis=1) / (np.linalg.norm(ds, axis=1) + 1e-12)
    # Stage 2: 2-sided power iteration via JVP + VJP
    y_base = rng.standard_normal(dim)
    T_y0 = T(y_base)
    eps_fd = 1e-5

    def jvp(v):
        return (T(y_base + eps_fd * v) - T_y0) / eps_fd

    v = rng.standard_normal(dim)
    v = v / (np.linalg.norm(v) + 1e-12)
    Lhat_pow = 0.0
    for _ in range(25):
        jv = jvp(v)
        nv = float(np.linalg.norm(jv))
        Lhat_pow = max(Lhat_pow, nv)
        if nv < 1e-14:
            break
        jtw = VJP(jv / nv)
        njtw = float(np.linalg.norm(jtw))
        if njtw < 1e-14:
            break
        v = jtw / njtw
    Lhat = max(ratios.max(), Lhat_pow)
    cert_time = time.perf_counter() - t0
    # 2) dispatch by regime
    if Lhat < 0.95:
        sol, iters, solve_time = picard(T, x0, tol=tol, max_iter=max_iter)
        chosen = "Picard"
        sg = 0
    elif 0.95 <= Lhat < 0.995:
        res = anderson(T, x0, m=5, tol=tol, max_iter=max_iter)
        sol, iters, solve_time, sg = res
        chosen = "Anderson"
    else:
        # Lhat >= 0.995: averaged / nonexpansive — use KM (Halpern needs an
        # anchor; KM gives linear convergence on averaged maps).
        sol, iters, solve_time = krasnoselskii_mann(T, x0, alpha=0.5, tol=tol, max_iter=max_iter)
        chosen = "KM"
        sg = 0
    return sol, iters, cert_time + solve_time, chosen, Lhat, sg


DIM = 200
MAX_IT = 10000
TOL = 1e-8
# Each test case: (label, maker, expected regime)
LEVELS = [
    ("strict contraction, $L=0.5$", lambda: make_op(0.5, DIM, seed=500), "Picard"),
    ("moderate, $L=0.9$", lambda: make_op(0.9, DIM, seed=900), "Picard"),
    ("near-contraction, $L=0.98$", lambda: make_op(0.98, DIM, seed=980), "Anderson"),
    ("nonexpansive affine", lambda: make_nonexpansive_affine(DIM, seed=1000), "KM"),
]

print(f"{'regime':<28s} {'Lhat':>7s} {'chosen':>10s} "
      f"{'certifip-iters':>14s} {'baseline-iters':>15s} "
      f"{'certifip-ms':>12s} {'baseline-ms':>13s} {'speedup-iters':>14s} {'speedup-ms':>12s}")

rows = []
for name, maker, expected in LEVELS:
    T, VJP = maker()
    x0 = RNG.standard_normal(DIM)
    # Baseline: plain Picard with no certification, same tol
    _, pic_iters, pic_time = picard(T, x0.copy(), tol=TOL, max_iter=MAX_IT)
    # certifip pipeline
    _, cert_iters, cert_time, chosen, Lhat, sg = certifip_pipeline(
        T, VJP, DIM, x0.copy(), tol=TOL, max_iter=MAX_IT)
    speedup_iters = pic_iters / max(cert_iters, 1)
    speedup_ms = pic_time / max(cert_time, 1e-9)
    rows.append((name, Lhat, chosen, cert_iters, pic_iters,
                 cert_time * 1000, pic_time * 1000, speedup_iters, speedup_ms, sg))
    print(f"{name:<28s} {Lhat:>7.3f} {chosen:>10s} "
          f"{cert_iters:>14d} {pic_iters:>15d} "
          f"{cert_time * 1000:>12.1f} {pic_time * 1000:>13.1f} "
          f"{speedup_iters:>14.2f} {speedup_ms:>12.2f}")


# Figure: grouped bars of iteration count (cleaner story than ms at this scale)
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2))
x = np.arange(len(LEVELS))
width = 0.35
cert_iters_all = [r[3] for r in rows]
pic_iters_all = [r[4] for r in rows]
cert_times = [r[5] for r in rows]
pic_times = [r[6] for r in rows]

axes[0].bar(x - width / 2, pic_iters_all, width, label="baseline Picard", color="tab:gray")
axes[0].bar(x + width / 2, cert_iters_all, width, label="certifip pipeline", color="tab:blue")
for i, r in enumerate(rows):
    axes[0].text(i + width / 2, cert_iters_all[i], f"×{r[7]:.1f}",
                 ha="center", va="bottom", fontsize=9, color="tab:blue")
axes[0].set_xticks(x)
axes[0].set_xticklabels([r[0] for r in rows], fontsize=8, rotation=15, ha="right")
axes[0].set_ylabel("iterations to $\\|r\\| < 10^{-6}$")
axes[0].set_title("(a) Iteration count")
axes[0].legend(frameon=False, fontsize=9)
axes[0].grid(True, axis="y", alpha=0.3)
axes[0].set_yscale("log")

axes[1].bar(x - width / 2, pic_times, width, label="baseline Picard", color="tab:gray")
axes[1].bar(x + width / 2, cert_times, width, label="certifip pipeline", color="tab:blue")
for i, r in enumerate(rows):
    axes[1].text(i + width / 2, cert_times[i], f"×{r[8]:.1f}",
                 ha="center", va="bottom", fontsize=9, color="tab:blue")
axes[1].set_xticks(x)
axes[1].set_xticklabels([r[0] for r in rows], fontsize=8, rotation=15, ha="right")
axes[1].set_ylabel("wall-clock time (ms)")
axes[1].set_title("(b) Wall-clock time")
axes[1].legend(frameon=False, fontsize=9)
axes[1].grid(True, axis="y", alpha=0.3)
axes[1].set_yscale("log")

plt.tight_layout()
plt.savefig(FIG_DIR / "fig_speedup_benchmark.pdf", bbox_inches="tight")
plt.savefig(FIG_DIR / "fig_speedup_benchmark.png", dpi=150, bbox_inches="tight")

# Save the data for the paper's Table 2 (speedup table).
import json
with open(Path(__file__).resolve().parent.parent / "data" / "speedup_table.json", "w") as f:
    json.dump([{"regime": r[0], "Lhat": r[1], "chosen": r[2],
                "certifip_iters": r[3], "baseline_iters": r[4],
                "certifip_ms": r[5], "baseline_ms": r[6],
                "speedup_iters": r[7], "speedup_ms": r[8],
                "safeguards": r[9]} for r in rows], f, indent=2)

print("=== speedup table saved to data/speedup_table.json ===")

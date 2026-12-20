"""fig_sinkhorn_hilbert.py — Hilbert-projective-metric contraction factor of Sinkhorn.

Produces figures/fig_sinkhorn_hilbert.pdf and a residual-trajectory file consumed
by the paper's OT application section.

Two panels:
    (a) Empirical and theoretical contraction factor
          kappa = tanh(diam_H(C) / 4)
        where diam_H(C) is the Hilbert-projective diameter of the Gibbs kernel
        K = exp(-C/eps). Theoretical from Franklin-Lorenz-style analysis
        (Franklin & Lorenz 1989; Peyre & Cuturi 2019, Remark 4.15).
    (b) Empirical Hilbert residual decay for a batch of (mu, nu) pairs; slope
        on log-y equals the empirical contraction factor.

Treating this as: research-code figure generator; deterministic seeds.
"""
from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

RNG = np.random.default_rng(20261219)
FIG_DIR = Path(__file__).resolve().parent.parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def sinkhorn_log(a, b, C, eps, n_iter=200):
    """Log-domain Sinkhorn; returns u-iterate history, duals, residuals in
    Hilbert projective metric (max - min of log-ratio of successive u)."""
    n, m = C.shape
    log_a = np.log(a + 1e-300)
    log_b = np.log(b + 1e-300)
    M = -C / eps
    f = np.zeros(n)
    g = np.zeros(m)
    hilbert_res = []
    f_prev = f.copy()
    for k in range(n_iter):
        # update g
        g = log_b - logsumexp_rows(M.T + f)  # shape (m,)
        f_new = log_a - logsumexp_rows(M + g)  # shape (n,)
        # Hilbert projective residual on u = exp(f)
        diff = f_new - f_prev
        hilbert_res.append(float(diff.max() - diff.min()))
        f_prev = f.copy()
        f = f_new
    return np.asarray(hilbert_res), f, g


def logsumexp_rows(M):
    mx = M.max(axis=1, keepdims=True)
    return (mx + np.log(np.exp(M - mx).sum(axis=1, keepdims=True))).ravel()


def hilbert_diameter_of_kernel(C, eps):
    """diam_H(K) where K = exp(-C/eps); for a positive matrix K,
    diam_H(K) = log max_{i,j,k,l}  K_{ik} K_{jl} / (K_{il} K_{jk})."""
    logK = -C / eps
    # Compute the 4-tensor max over i,j,k,l of (logK[i,k] + logK[j,l] - logK[i,l] - logK[j,k])
    # vectorised: for every pair of rows (i,j), the max over k,l of
    #   (logK[i,k] - logK[j,k]) - (logK[i,l] - logK[j,l])
    # which equals max_k D[i,j,k] - min_l D[i,j,l] where D[i,j,k] = logK[i,k] - logK[j,k].
    n, m = logK.shape
    # D has shape (n, n, m); may be too big — compute pairwise diameter streamingly.
    best = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            d = logK[i] - logK[j]
            best = max(best, d.max() - d.min())
    return best


def build_problem(n=60, seed=1):
    rng = np.random.default_rng(seed)
    xs = rng.uniform(0, 1, size=(n, 2))
    ys = rng.uniform(0, 1, size=(n, 2))
    C = np.sqrt(((xs[:, None, :] - ys[None, :, :]) ** 2).sum(axis=-1))
    a = rng.uniform(0.5, 1.5, n)
    a /= a.sum()
    b = rng.uniform(0.5, 1.5, n)
    b /= b.sum()
    return a, b, C


# ---- Panel (a): empirical vs theoretical contraction as eps varies
eps_grid = np.logspace(-2, 0.5, 10)
empirical_kappa = []
theoretical_kappa = []
for eps in eps_grid:
    a, b, C = build_problem(n=40, seed=7)
    diam = hilbert_diameter_of_kernel(C, eps)
    kappa_th = np.tanh(diam / 4.0)
    theoretical_kappa.append(kappa_th)

    hres, _, _ = sinkhorn_log(a, b, C, eps, n_iter=120)
    # empirical rate: median ratio of successive residuals in the regime where
    # residuals are above numerical floor (~ 1e-13); skip the first few bootstrap
    # iterations.
    above_floor_idx = np.where(hres > 1e-12)[0]
    if len(above_floor_idx) >= 8:
        # use the last half of the above-floor range
        start = above_floor_idx[len(above_floor_idx) // 2]
        end = above_floor_idx[-1]
        valid = hres[start:end + 1]
        ratios = valid[1:] / valid[:-1]
        good = ratios[(ratios > 0) & (ratios < 1.0)]
        kappa_emp = float(np.median(good)) if len(good) else np.nan
    else:
        kappa_emp = np.nan
    empirical_kappa.append(kappa_emp)
    print(f"eps={eps:.3f}  diam_H={diam:.3f}  kappa_th={kappa_th:.4f}  kappa_emp={kappa_emp:.4f}")

fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.8))
axes[0].loglog(eps_grid, theoretical_kappa, "o-", color="tab:blue", lw=1.6,
               label=r"$\tanh(\mathrm{diam}_H(K)/4)$ (theoretical)")
axes[0].loglog(eps_grid, empirical_kappa, "s--", color="tab:orange", lw=1.4,
               label="empirical median ratio")
axes[0].set_xlabel(r"regularisation $\varepsilon$")
axes[0].set_ylabel(r"contraction factor $\kappa$")
axes[0].set_title(r"(a) Sinkhorn Hilbert contraction vs $\varepsilon$")
axes[0].legend(frameon=False, fontsize=9)
axes[0].grid(True, alpha=0.3, which="both")

# ---- Panel (b): residual decay on log-y for three eps
colors = {"0.05": "tab:red", "0.2": "tab:blue", "1.0": "tab:green"}
for eps in [0.05, 0.2, 1.0]:
    a, b, C = build_problem(n=60, seed=7)
    hres, _, _ = sinkhorn_log(a, b, C, eps, n_iter=100)
    axes[1].semilogy(hres, color=colors[str(eps)], lw=1.6,
                     label=rf"$\varepsilon = {eps}$")
axes[1].set_xlabel("Sinkhorn iteration $k$")
axes[1].set_ylabel(r"$d_H(u^{k+1}, u^k)$")
axes[1].set_title("(b) Hilbert residual decay")
axes[1].legend(frameon=False, fontsize=9)
axes[1].grid(True, alpha=0.3, which="both")

plt.tight_layout()
plt.savefig(FIG_DIR / "fig_sinkhorn_hilbert.pdf", bbox_inches="tight")
plt.savefig(FIG_DIR / "fig_sinkhorn_hilbert.png", dpi=150, bbox_inches="tight")

print("=== fig_sinkhorn_hilbert ===")
print(f"eps grid: {list(np.round(eps_grid, 4))}")
print(f"kappa theoretical: {[float(f'{x:.4f}') for x in theoretical_kappa]}")
print(f"kappa empirical  : {empirical_kappa}")

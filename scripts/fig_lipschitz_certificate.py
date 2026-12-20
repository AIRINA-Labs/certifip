"""fig_lipschitz_certificate.py — sample-based Lipschitz certification diagnostic.

Produces figures/fig_lipschitz_certificate.pdf — two panels:
    (a) Pair-sampling estimator of L converging to the true L (concentration).
    (b) Bootstrap-CI width vs sample count n (Dvoretzky-Kiefer-Wolfowitz-style
        convergence). Useful to tell the user how many samples are needed to
        certify the regime at confidence 1 - delta.

Treating this as: research-code figure generator. Deterministic seeds.
"""
from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

RNG = np.random.default_rng(20261219)
FIG_DIR = Path(__file__).resolve().parent.parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def lipschitz_pairs(T, dim, n_pairs, radius=1.0, rng=None):
    """Pair-sampling estimator of the Lipschitz constant on a ball of radius `radius`.

    Returns the per-pair ratios ||T(x)-T(y)|| / ||x-y||.
    """
    rng = rng if rng is not None else np.random.default_rng()
    xs = rng.standard_normal((n_pairs, dim))
    xs /= np.linalg.norm(xs, axis=1, keepdims=True) + 1e-12
    xs *= rng.uniform(0, radius, size=(n_pairs, 1))
    ys = rng.standard_normal((n_pairs, dim))
    ys /= np.linalg.norm(ys, axis=1, keepdims=True) + 1e-12
    ys *= rng.uniform(0, radius, size=(n_pairs, 1))
    tx = np.array([T(x) for x in xs])
    ty = np.array([T(y) for y in ys])
    num = np.linalg.norm(tx - ty, axis=1)
    den = np.linalg.norm(xs - ys, axis=1) + 1e-12
    return num / den


def make_op(L_true, dim=50, seed=0):
    """Random affine op x -> Ax + b with spectral norm exactly L_true."""
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((dim, dim))
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    s = np.linspace(L_true, L_true * 0.3, dim)
    A = (U * s) @ Vt
    b = rng.standard_normal(dim)
    return lambda x: A @ x + b, L_true


L_TRUE_LIST = [0.5, 0.9, 1.0, 1.1]
DIM = 50
N_PAIRS = 4000

fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.8))

# Panel (a): cumulative-max estimator across pairs
for L_true in L_TRUE_LIST:
    T, _ = make_op(L_true, dim=DIM, seed=int(L_true * 1000))
    ratios = lipschitz_pairs(T, DIM, N_PAIRS, radius=1.0, rng=RNG)
    cummax = np.maximum.accumulate(ratios)
    axes[0].plot(cummax, label=rf"true $L={L_true:.1f}$", lw=1.3)
    axes[0].axhline(L_true, color="gray", ls=":", lw=0.8)

axes[0].set_xlabel("number of sampled pairs $n$")
axes[0].set_ylabel(r"$\widehat L_n = \max_{i \leq n} \|T(x_i)-T(y_i)\| / \|x_i - y_i\|$")
axes[0].set_title("(a) Pair-sampled Lipschitz estimator")
axes[0].legend(frameon=False, fontsize=9, loc="lower right")
axes[0].grid(True, alpha=0.3)

# Panel (b): bootstrap-CI width vs n (for L_true = 0.9)
T, _ = make_op(0.9, dim=DIM, seed=900)
ratios_big = lipschitz_pairs(T, DIM, 8000, radius=1.0, rng=RNG)
ns = np.unique(np.round(np.logspace(1.5, 3.8, 20)).astype(int))
boot_widths = []
B = 200
for n in ns:
    boots = []
    for _ in range(B):
        idx = RNG.integers(0, len(ratios_big), size=n)
        boots.append(ratios_big[idx].max())
    boot_widths.append(np.std(boots))

axes[1].loglog(ns, boot_widths, "o-", color="tab:blue", lw=1.4, markersize=5,
               label=r"empirical bootstrap $\sigma$")
# Reference n^{-1/2}
ref = boot_widths[0] * (ns[0] / ns) ** 0.5
axes[1].loglog(ns, ref, ls="--", color="tab:gray", lw=1.0,
               label=r"$n^{-1/2}$ reference")
axes[1].set_xlabel("sample count $n$")
axes[1].set_ylabel(r"bootstrap std of $\widehat L_n$")
axes[1].set_title(r"(b) CI width vs $n$ (true $L=0.9$)")
axes[1].legend(frameon=False, fontsize=9)
axes[1].grid(True, alpha=0.3, which="both")

plt.tight_layout()
plt.savefig(FIG_DIR / "fig_lipschitz_certificate.pdf", bbox_inches="tight")
plt.savefig(FIG_DIR / "fig_lipschitz_certificate.png", dpi=150, bbox_inches="tight")

print("=== fig_lipschitz_certificate ===")
print(f"True L values: {L_TRUE_LIST}")
for L_true in L_TRUE_LIST:
    T, _ = make_op(L_true, dim=DIM, seed=int(L_true * 1000))
    r = lipschitz_pairs(T, DIM, N_PAIRS, radius=1.0, rng=np.random.default_rng(1))
    print(f"  L_true={L_true:.2f}: Lhat_n={r.max():.4f}, "
          f"mean ratio={r.mean():.4f}")
print(f"Bootstrap-std ns: {list(ns)}")
print(f"Bootstrap stds:   {[float(f'{x:.4f}') for x in boot_widths]}")

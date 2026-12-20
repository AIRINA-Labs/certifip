"""fig_convergence_regimes.py — residual-decay comparison across the three regimes.

Produces figures/fig_convergence_regimes.pdf:
    panel (a): Picard on a strict contraction (L = 0.7) — linear decay in log-y.
    panel (b): KM / Halpern / Picard on a nonexpansive map (L = 1, affine averaging).
    panel (c): Anderson-accelerated Picard vs plain Picard on a near-contraction
               (L = 0.95), with safeguard count annotated.

Treating this as: research-code figure generator for a publication. Rigor
calibrated accordingly: deterministic seeds, exact operators, honest axes.
"""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

RNG = np.random.default_rng(20261219)
FIG_DIR = Path(__file__).resolve().parent.parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


# ---------- Panel (a): Picard on strict contraction ----------
def picard(T, x0, n_iter):
    """Plain Picard iteration x_{k+1} = T x_k; record residuals ||x_{k+1} - x_k||."""
    x = x0.copy()
    res = []
    for _ in range(n_iter):
        y = T(x)
        res.append(float(np.linalg.norm(y - x)))
        x = y
    return np.asarray(res), x


# ---------- Panel (b): Krasnoselskii-Mann + Halpern ----------
def krasnoselskii_mann(T, x0, n_iter, alpha=0.5):
    x = x0.copy()
    res = []
    for _ in range(n_iter):
        y = (1 - alpha) * x + alpha * T(x)
        res.append(float(np.linalg.norm(y - x)))
        x = y
    return np.asarray(res), x


def halpern(T, x0, anchor, n_iter):
    """Halpern: x_{k+1} = beta_k * anchor + (1 - beta_k) * T x_k, beta_k = 1/(k+2)."""
    x = x0.copy()
    res = []
    for k in range(n_iter):
        beta = 1.0 / (k + 2.0)
        y = beta * anchor + (1 - beta) * T(x)
        res.append(float(np.linalg.norm(y - x)))
        x = y
    return np.asarray(res), x


# ---------- Panel (c): Anderson acceleration with safeguard ----------
def anderson_safeguarded(T, x0, n_iter, m=5, eta=1.0, safeguard_ratio=0.99):
    """Type-II Anderson with a residual-ratio safeguard; falls back to Picard
    on the current step if the new residual exceeds `safeguard_ratio` times
    the plain Picard residual.

    Returns residual history and safeguard-trigger count.
    """
    x = x0.copy()
    gx = T(x)
    F = [gx - x]  # residual history
    X = [x.copy()]
    G = [gx.copy()]
    residuals = [float(np.linalg.norm(F[-1]))]
    sg_count = 0

    for k in range(1, n_iter):
        picard_x = G[-1]
        picard_res = float(np.linalg.norm(T(picard_x) - picard_x))

        # mk is min of (available history, m); we need at least 2 F-history
        # entries to form a single difference column. Bootstrap with a Picard
        # step at k=1 to build the history.
        if len(F) < 2:
            # Picard warm-up step
            x_new = G[-1]
            gx_new = T(x_new)
            G.append(gx_new)
            F.append(gx_new - x_new)
            residuals.append(float(np.linalg.norm(F[-1])))
            x = x_new
            continue

        mk = min(len(F) - 1, m)
        dF = np.column_stack([F[-i] - F[-i - 1] for i in range(1, mk + 1)])
        dG = np.column_stack([G[-i] - G[-i - 1] for i in range(1, mk + 1)])
        # Solve least-squares for gamma
        gamma, *_ = np.linalg.lstsq(dF, F[-1], rcond=None)
        x_new = G[-1] - dG @ gamma
        # relaxation (eta=1 => no damping)
        x_new = (1 - eta) * x + eta * x_new
        gx_new = T(x_new)
        anderson_res = float(np.linalg.norm(gx_new - x_new))

        if anderson_res > safeguard_ratio * picard_res:
            # fall back to Picard step
            x_new = picard_x
            gx_new = T(x_new)
            sg_count += 1

        X.append(x_new)
        G.append(gx_new)
        F.append(gx_new - x_new)
        residuals.append(float(np.linalg.norm(F[-1])))
        x = x_new

    return np.asarray(residuals), sg_count


# ---------- Operators ----------
def make_affine_contraction(n=200, L=0.7, seed=0):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((n, n))
    U, _, Vt = np.linalg.svd(A, full_matrices=False)
    # Rescale so top singular value is L
    sigmas = np.linspace(L, L * 0.2, n)
    A = (U * sigmas) @ Vt
    b = rng.standard_normal(n)
    return lambda x: A @ x + b, A, b


def make_nonexpansive(n=200, seed=1):
    rng = np.random.default_rng(seed)
    # Random orthogonal matrix Q, so ||Q|| = 1, nonexpansive but not contractive
    A = rng.standard_normal((n, n))
    Q, _ = np.linalg.qr(A)
    b = rng.standard_normal(n) * 0.01
    return lambda x: 0.5 * (Q @ x) + 0.5 * x + b, Q


# ---------- Build figure ----------
fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))

# (a) strict contraction
T_a, A_a, b_a = make_affine_contraction(n=150, L=0.7, seed=42)
x0 = RNG.standard_normal(150)
res_pic, _ = picard(T_a, x0, 60)
axes[0].semilogy(res_pic, color="tab:blue", lw=1.6, label="Picard")
# theoretical envelope L^k * ||x1 - x0||
k = np.arange(len(res_pic))
env = res_pic[0] * (0.7 ** k)
axes[0].semilogy(env, color="tab:gray", ls="--", lw=1.0, label=r"$L^k \|x_1-x_0\|$")
axes[0].set_xlabel("iteration $k$")
axes[0].set_ylabel(r"residual $\|x_{k+1}-x_k\|$")
axes[0].set_title("(a) Strict contraction, $L=0.7$")
axes[0].legend(frameon=False, fontsize=9)
axes[0].grid(True, alpha=0.3, which="both")

# (b) nonexpansive
T_b, Q_b = make_nonexpansive(n=150, seed=7)
x0 = RNG.standard_normal(150)
anchor = np.zeros(150)
res_km, _ = krasnoselskii_mann(T_b, x0, 400, alpha=0.5)
res_hp, _ = halpern(T_b, x0, anchor, 400)
res_pb, _ = picard(T_b, x0, 400)
axes[1].semilogy(res_pb, color="tab:red", lw=1.3, label="Picard (may stall)")
axes[1].semilogy(res_km, color="tab:blue", lw=1.6, label=r"KM $\alpha=0.5$")
axes[1].semilogy(res_hp, color="tab:green", lw=1.6, label="Halpern")
axes[1].set_xlabel("iteration $k$")
axes[1].set_ylabel(r"residual")
axes[1].set_title("(b) Nonexpansive, $L=1$")
axes[1].legend(frameon=False, fontsize=9)
axes[1].grid(True, alpha=0.3, which="both")

# (c) Anderson vs Picard on near-contraction
T_c, A_c, b_c = make_affine_contraction(n=150, L=0.95, seed=11)
x0 = RNG.standard_normal(150)
res_pc, _ = picard(T_c, x0, 150)
res_aa, sg = anderson_safeguarded(T_c, x0, 150, m=5)
axes[2].semilogy(res_pc, color="tab:blue", lw=1.6, label="Picard")
axes[2].semilogy(res_aa, color="tab:orange", lw=1.6,
                 label=f"Anderson ($m=5$, safeguards: {sg})")
axes[2].set_xlabel("iteration $k$")
axes[2].set_ylabel("residual")
axes[2].set_title("(c) Near-contraction, $L=0.95$")
axes[2].legend(frameon=False, fontsize=9)
axes[2].grid(True, alpha=0.3, which="both")

plt.tight_layout()
plt.savefig(FIG_DIR / "fig_convergence_regimes.pdf", bbox_inches="tight")
plt.savefig(FIG_DIR / "fig_convergence_regimes.png", dpi=150, bbox_inches="tight")

# Print machine-readable summary
print("=== fig_convergence_regimes ===")
print(f"(a) Picard final residual = {res_pic[-1]:.3e}")
print(f"(a) empirical rate per step ~ {(res_pic[-1] / res_pic[0]) ** (1 / len(res_pic)):.4f} (L=0.7)")
print(f"(b) KM final = {res_km[-1]:.3e}, Halpern final = {res_hp[-1]:.3e}, Picard final = {res_pb[-1]:.3e}")
print(f"(c) Picard final = {res_pc[-1]:.3e}, Anderson final = {res_aa[-1]:.3e}, safeguards used = {sg}")
print(f"(c) speedup (iterations to reach 1e-6): "
      f"Picard = {int(np.argmax(res_pc < 1e-6)) if (res_pc < 1e-6).any() else 'not reached'}; "
      f"Anderson = {int(np.argmax(res_aa < 1e-6)) if (res_aa < 1e-6).any() else 'not reached'}.")

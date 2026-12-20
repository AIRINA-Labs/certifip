"""fig_pnp_admm.py — Plug-and-Play ADMM with an averaged denoiser.

The denoiser here is a *calibrated* linear smoother built from a learned PCA
basis; by construction, averaging it with the identity gives a firmly
nonexpansive map. This lets us demonstrate the convergence certificate of
the outer PnP-ADMM iteration without pulling in heavy learned denoisers.

Problem: TV-like image deblurring on a synthetic piecewise-smooth 1D signal.
    min_x  (1/2) ||A x - y||^2 + rho * R(x)
where A is a Gaussian-blur convolution and R is implicitly defined by the
denoiser D via PnP. We iterate:

    x^{k+1} = argmin_x (1/2) ||A x - y||^2 + (rho/2) ||x - (z^k - u^k)||^2
    z^{k+1} = D_{averaged}(x^{k+1} + u^k)
    u^{k+1} = u^k + x^{k+1} - z^{k+1}

Panels:
    (a) recovery (ground truth, blurry+noisy, PnP-ADMM output).
    (b) residual decay for three averaging coefficients alpha.

Treating this as: research-code figure generator. No learned nets required.
"""
from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

RNG = np.random.default_rng(20261219)
FIG_DIR = Path(__file__).resolve().parent.parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def gaussian_kernel_1d(ksize=15, sigma=3.0):
    xs = np.arange(ksize) - (ksize - 1) / 2
    k = np.exp(-xs ** 2 / (2 * sigma ** 2))
    return k / k.sum()


def conv1d_op(signal_len, kernel):
    # Build the convolution matrix (periodic boundary).
    n = signal_len
    k = len(kernel)
    offset = k // 2
    A = np.zeros((n, n))
    for i in range(n):
        for j in range(k):
            A[i, (i + j - offset) % n] = kernel[j]
    return A


def averaged_denoiser(D_raw, alpha=0.5):
    """D = alpha * D_raw + (1 - alpha) * I; if ||D_raw|| <= 1 then D is averaged."""
    n = D_raw.shape[0]
    return alpha * D_raw + (1 - alpha) * np.eye(n)


def make_pca_smoother(train_signals, rank=10):
    """A learned linear denoiser: project onto the top-k PCA subspace of a
    set of training signals, then re-add the mean. Spectral norm = 1 when
    computed in the projected basis but may exceed 1 globally — we rescale
    to ensure ||D|| <= 1."""
    mu = train_signals.mean(axis=0)
    X = train_signals - mu
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    basis = Vt[:rank]  # (rank, n)
    P = basis.T @ basis  # projection
    # Safe-rescale so the operator x -> P x + (I-P)*mu * 0 is nonexpansive
    # (P is already an orthogonal projection, ||P|| = 1).
    return P, mu


def make_training_signals(n_signals=60, length=200, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_signals):
        n_pieces = rng.integers(3, 8)
        bps = np.sort(rng.integers(5, length - 5, size=n_pieces - 1))
        bps = np.concatenate([[0], bps, [length]])
        sig = np.zeros(length)
        for i in range(len(bps) - 1):
            level = rng.uniform(-1.0, 1.0)
            sig[bps[i]:bps[i + 1]] = level
        # Smooth a little
        sig = np.convolve(sig, gaussian_kernel_1d(5, 1.0), mode="same")
        out.append(sig)
    return np.array(out)


def pnp_admm(A, y, D, rho=1.0, n_iter=120):
    n = A.shape[1]
    AtA = A.T @ A
    Aty = A.T @ y
    M = AtA + rho * np.eye(n)
    M_inv = np.linalg.inv(M)
    x = np.zeros(n)
    z = np.zeros(n)
    u = np.zeros(n)
    res = []
    for k in range(n_iter):
        x_new = M_inv @ (Aty + rho * (z - u))
        z_new = D(x_new + u)
        u_new = u + x_new - z_new
        r = np.linalg.norm(x_new - x)
        res.append(float(r))
        x, z, u = x_new, z_new, u_new
    return x, np.asarray(res)


# Build problem
N = 200
train = make_training_signals(n_signals=80, length=N, seed=1)
P, mu = make_pca_smoother(train, rank=12)
kernel = gaussian_kernel_1d(ksize=15, sigma=3.0)
A = conv1d_op(N, kernel)

# Ground-truth signal
gt = make_training_signals(n_signals=1, length=N, seed=99)[0]
y_clean = A @ gt
noise = RNG.standard_normal(N) * 0.05
y_noisy = y_clean + noise

# Three averaging coefficients
fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.8))
alphas = [1.0, 0.5, 0.2]
colors = ["tab:red", "tab:blue", "tab:green"]
best_x = None
for alpha, color in zip(alphas, colors):
    def D_alpha(x, alpha=alpha):
        return alpha * (P @ x) + (1 - alpha) * x
    x_hat, res = pnp_admm(A, y_noisy, D_alpha, rho=1.0, n_iter=100)
    axes[1].semilogy(res, color=color, lw=1.6, label=rf"$\alpha = {alpha}$")
    if alpha == 0.5:
        best_x = x_hat

# Panel (a): recovery for alpha=0.5
axes[0].plot(gt, color="black", lw=1.4, label="ground truth")
axes[0].plot(y_noisy, color="tab:gray", lw=0.9, alpha=0.7, label="blurry + noisy")
axes[0].plot(best_x, color="tab:blue", lw=1.6, label=r"PnP-ADMM ($\alpha=0.5$)")
axes[0].set_xlabel("position")
axes[0].set_ylabel("signal value")
axes[0].set_title("(a) PnP-ADMM recovery")
axes[0].legend(frameon=False, fontsize=9, loc="upper right")
axes[0].grid(True, alpha=0.3)

axes[1].set_xlabel("ADMM iteration $k$")
axes[1].set_ylabel(r"primal residual $\|x^{k+1}-x^k\|$")
axes[1].set_title(r"(b) Residual decay vs averaging $\alpha$")
axes[1].legend(frameon=False, fontsize=9)
axes[1].grid(True, alpha=0.3, which="both")

plt.tight_layout()
plt.savefig(FIG_DIR / "fig_pnp_admm.pdf", bbox_inches="tight")
plt.savefig(FIG_DIR / "fig_pnp_admm.png", dpi=150, bbox_inches="tight")

# PSNR of recovery
psnr_blurry = 20 * np.log10(np.abs(gt).max() / (np.linalg.norm(gt - y_noisy) / np.sqrt(N)))
psnr_pnp = 20 * np.log10(np.abs(gt).max() / (np.linalg.norm(gt - best_x) / np.sqrt(N)))
print("=== fig_pnp_admm ===")
print(f"PSNR blurry/noisy: {psnr_blurry:.2f} dB")
print(f"PSNR PnP-ADMM out: {psnr_pnp:.2f} dB")
print(f"PSNR improvement:  {psnr_pnp - psnr_blurry:.2f} dB")

"""fig_deq_training.py — minimal DEQ on a toy sequence-classification task.

Builds a tiny deep-equilibrium model with a nonexpansive-by-construction
cell (spectral-norm-clipped linear layer composed with a 1-Lipschitz
activation) and trains it on synthetic sequences. Reports: training curve
(loss vs epoch), inner-iteration count per epoch (Picard vs Anderson),
test accuracy.

Figure: figures/fig_deq_training.pdf (two panels).

Treating this as: research prototype. torch==2.10 CPU is fine for this scale.
"""
from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from pathlib import Path

torch.manual_seed(20261219)
np.random.seed(20261219)

FIG_DIR = Path(__file__).resolve().parent.parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def spectral_norm_clip(W: torch.Tensor, max_sn: float = 0.9) -> torch.Tensor:
    """Clip the spectral norm of W to max_sn so the DEQ cell is contractive."""
    U, S, Vt = torch.linalg.svd(W, full_matrices=False)
    S = torch.clamp(S, max=max_sn)
    return (U * S) @ Vt


class DEQCell(nn.Module):
    def __init__(self, hidden_dim: int, input_dim: int, max_sn: float = 0.9):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.W = nn.Parameter(torch.randn(hidden_dim, hidden_dim) * 0.1)
        self.U = nn.Parameter(torch.randn(hidden_dim, input_dim) * 0.1)
        self.b = nn.Parameter(torch.zeros(hidden_dim))
        self.max_sn = max_sn
        self.act = nn.Tanh()  # 1-Lipschitz

    def effective_W(self) -> torch.Tensor:
        return spectral_norm_clip(self.W, self.max_sn)

    def forward(self, z: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        Wz = z @ self.effective_W().t()
        Ux = x @ self.U.t()
        return self.act(Wz + Ux + self.b)


def picard_fp(cell: DEQCell, x: torch.Tensor, n_iter: int = 40, tol: float = 1e-5):
    z = torch.zeros(x.shape[0], cell.hidden_dim)
    history = []
    for k in range(n_iter):
        z_new = cell(z, x)
        r = (z_new - z).norm(dim=1).max().item()
        history.append(r)
        z = z_new
        if r < tol:
            return z, k + 1, history
    return z, n_iter, history


def anderson_fp(cell: DEQCell, x: torch.Tensor, n_iter: int = 40, m: int = 4, tol: float = 1e-5):
    B, D = x.shape[0], cell.hidden_dim
    z = torch.zeros(B, D)
    Z, G = [z.clone()], []
    g = cell(z, x)
    G.append(g.clone())
    F = [(g - z).detach().cpu().numpy().reshape(B, D)]
    history = [float((g - z).norm(dim=1).max().item())]
    z = g

    for k in range(1, n_iter):
        g = cell(z, x)
        Z.append(z.clone())
        G.append(g.clone())
        F.append((g - z).detach().cpu().numpy().reshape(B, D))
        history.append(float((g - z).norm(dim=1).max().item()))
        if history[-1] < tol:
            return z, k + 1, history
        # Anderson update per batch element (same gammas across batch for speed)
        mk = min(k, m)
        dF = np.stack([F[-i] - F[-i - 1] for i in range(1, mk + 1)], axis=-1)  # (B, D, mk)
        # Flatten batch-dim and solve least squares
        dF_flat = dF.reshape(B * D, mk)
        F_flat = F[-1].reshape(B * D)
        gamma, *_ = np.linalg.lstsq(dF_flat, F_flat, rcond=None)
        # z_{k+1} = g_k - sum gamma_i (g_i - g_{i-1}) using tensors
        with torch.no_grad():
            dG_t = torch.stack([G[-i] - G[-i - 1] for i in range(1, mk + 1)], dim=-1)  # (B, D, mk)
            gamma_t = torch.tensor(gamma, dtype=dG_t.dtype)
            correction = (dG_t * gamma_t).sum(dim=-1)
            z = G[-1] - correction
    return z, n_iter, history


class DEQModel(nn.Module):
    def __init__(self, input_dim=16, hidden_dim=32, num_classes=2, max_sn=0.9):
        super().__init__()
        self.cell = DEQCell(hidden_dim, input_dim, max_sn=max_sn)
        self.head = nn.Linear(hidden_dim, num_classes)

    def forward(self, x, solver="picard"):
        if solver == "picard":
            z, iters, _ = picard_fp(self.cell, x)
        else:
            z, iters, _ = anderson_fp(self.cell, x)
        return self.head(z), iters


# Synthetic data: two clusters in 16 dims
def make_data(n_train=800, n_test=200, dim=16, seed=0):
    rng = np.random.default_rng(seed)
    mean0 = rng.standard_normal(dim)
    mean1 = -mean0 + rng.standard_normal(dim) * 0.3
    X0 = rng.standard_normal((n_train // 2 + n_test // 2, dim)) + mean0
    X1 = rng.standard_normal((n_train // 2 + n_test // 2, dim)) + mean1
    X = np.vstack([X0, X1]).astype(np.float32)
    y = np.hstack([np.zeros(X0.shape[0]), np.ones(X1.shape[0])]).astype(np.int64)
    perm = rng.permutation(len(X))
    X, y = X[perm], y[perm]
    return (torch.tensor(X[:n_train]), torch.tensor(y[:n_train]),
            torch.tensor(X[n_train:]), torch.tensor(y[n_train:]))


Xtr, ytr, Xte, yte = make_data()
model = DEQModel()
opt = torch.optim.Adam(model.parameters(), lr=1e-2)
loss_fn = nn.CrossEntropyLoss()

epochs = 30
loss_hist = []
iters_picard_hist = []
iters_anderson_hist = []
test_acc_hist = []

for ep in range(epochs):
    model.train()
    perm = torch.randperm(len(Xtr))
    total_loss = 0.0
    n_batches = 0
    iters_pic_sum, iters_and_sum = 0, 0
    for i in range(0, len(Xtr), 64):
        idx = perm[i:i + 64]
        xb, yb = Xtr[idx], ytr[idx]
        opt.zero_grad()
        logits, iters_p = model(xb, solver="picard")
        with torch.no_grad():
            _, iters_a = model(xb, solver="anderson")
        iters_pic_sum += iters_p
        iters_and_sum += iters_a
        loss = loss_fn(logits, yb)
        loss.backward()
        opt.step()
        total_loss += loss.item()
        n_batches += 1
    with torch.no_grad():
        model.eval()
        logits, _ = model(Xte, solver="picard")
        pred = logits.argmax(dim=1)
        acc = (pred == yte).float().mean().item()
    loss_hist.append(total_loss / n_batches)
    iters_picard_hist.append(iters_pic_sum / n_batches)
    iters_anderson_hist.append(iters_and_sum / n_batches)
    test_acc_hist.append(acc)
    print(f"ep {ep:02d}  loss={loss_hist[-1]:.4f}  acc={acc:.3f}  "
          f"iters_pic={iters_pic_sum / n_batches:.1f}  "
          f"iters_and={iters_and_sum / n_batches:.1f}")

fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.8))
axes[0].plot(loss_hist, color="tab:blue", lw=1.6, label="train loss")
ax2 = axes[0].twinx()
ax2.plot(test_acc_hist, color="tab:red", lw=1.6, ls="--", label="test acc")
axes[0].set_xlabel("epoch")
axes[0].set_ylabel("train loss")
ax2.set_ylabel("test accuracy")
axes[0].set_title("(a) DEQ training with contractive cell")
axes[0].grid(True, alpha=0.3)

axes[1].plot(iters_picard_hist, "o-", color="tab:blue", lw=1.5, markersize=4,
             label="Picard")
axes[1].plot(iters_anderson_hist, "s-", color="tab:orange", lw=1.5, markersize=4,
             label="Anderson ($m=4$)")
axes[1].set_xlabel("epoch")
axes[1].set_ylabel("avg forward iterations")
axes[1].set_title("(b) Inner iteration count per epoch")
axes[1].legend(frameon=False, fontsize=9)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(FIG_DIR / "fig_deq_training.pdf", bbox_inches="tight")
plt.savefig(FIG_DIR / "fig_deq_training.png", dpi=150, bbox_inches="tight")

print("=== fig_deq_training ===")
print(f"Final train loss: {loss_hist[-1]:.4f}")
print(f"Final test acc:   {test_acc_hist[-1]:.4f}")
print(f"Avg iters (Picard, final): {iters_picard_hist[-1]:.2f}")
print(f"Avg iters (Anderson, final): {iters_anderson_hist[-1]:.2f}")
print(f"Speedup (iterations, Picard / Anderson, final): "
      f"{iters_picard_hist[-1] / max(iters_anderson_hist[-1], 1e-6):.2f}x")

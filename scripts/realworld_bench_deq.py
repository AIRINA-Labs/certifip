"""realworld_bench_deq.py — real-world DEQ-cell forward-pass benchmark.

Compares four fixed-point solvers for driving a spectrally-clipped DEQ cell
on a batch of random inputs to residual < 1e-6:

    (i)   certifip Picard (dispatched choice given L < 0.95);
    (ii)  bare Picard (same iteration, exposed for timing-parity control);
    (iii) hand-rolled type-II Anderson a la Walker & Ni (2011);
    (iv)  torchdeq anderson_solver (if torchdeq is importable).

10 seeds in [20261219, 20261228], one row per (method, seed) written to
`data/realworld_bench_deq.json`. Bootstrap 95% CIs are computed at plot
time, not here.

Treating this as: research benchmark script. Rigor calibrated accordingly:
deterministic seeding, no tests, dense inline instrumentation.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

# certifip
from certifip.iterate import picard

# optional torch / torchdeq
try:
    import torch  # noqa: F401

    HAS_TORCH = True
except Exception:  # pragma: no cover
    HAS_TORCH = False

try:
    from torchdeq.solver import anderson_solver  # type: ignore

    HAS_TORCHDEQ = True
except Exception:  # pragma: no cover
    HAS_TORCHDEQ = False


ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)

SEEDS = list(range(20261219, 20261229))  # 10 seeds
DIM_Z = 128
DIM_X = 32
BATCH = 64
SPECTRAL_CLIP = 0.9
TOL = 1e-6
MAX_ITER = 500


def build_deq_cell(seed: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return (W_z, W_x) for the DEQ cell `T(z, x) = tanh(W_z z + W_x x)`.

    `W_z` is spectrally clipped to `SPECTRAL_CLIP` (so the cell's Lipschitz
    constant in `z` is at most that value since `tanh` is 1-Lipschitz).
    """
    rng = np.random.default_rng(seed)
    W_z = rng.standard_normal((DIM_Z, DIM_Z)).astype(np.float64)
    U, s, Vt = np.linalg.svd(W_z, full_matrices=False)
    s = np.minimum(s, SPECTRAL_CLIP)
    W_z = (U * s) @ Vt
    W_x = rng.standard_normal((DIM_Z, DIM_X)).astype(np.float64) * 0.1
    return W_z, W_x


def batched_operator(
    W_z: NDArray[np.float64],
    W_x: NDArray[np.float64],
    x_batch: NDArray[np.float64],
):
    """Return `T : Z -> tanh(W_z Z + W_x x_batch^T broadcast)` acting on
    batched z of shape `(BATCH, DIM_Z)` — flattened to a vector by the caller.
    """
    xW = x_batch @ W_x.T  # (BATCH, DIM_Z)

    def T_flat(z_flat: NDArray[np.float64]) -> NDArray[np.float64]:
        Z = z_flat.reshape(BATCH, DIM_Z)
        return np.tanh(Z @ W_z.T + xW).reshape(-1)

    return T_flat


def hand_anderson(
    T,
    x0: NDArray[np.float64],
    *,
    m: int = 5,
    max_iter: int = MAX_ITER,
    tol: float = TOL,
) -> tuple[NDArray[np.float64], list[float], bool]:
    """Type-II Anderson acceleration, Walker & Ni (2011) regularised form.

    No safeguard — this is the reference baseline, not certifip's safeguarded
    variant. Regularisation `lam * I` on the normal equations stabilises the
    least-squares at near-singular residual bases.
    """
    x = np.asarray(x0, dtype=np.float64).copy()
    gx = T(x)
    F = [gx - x]
    G = [gx.copy()]
    residuals: list[float] = [float(np.linalg.norm(F[-1]))]
    for k in range(1, max_iter):
        if len(F) < 2:
            x_new = G[-1]
        else:
            mk = min(len(F) - 1, m)
            dF = np.column_stack([F[-i] - F[-i - 1] for i in range(1, mk + 1)])
            dG = np.column_stack([G[-i] - G[-i - 1] for i in range(1, mk + 1)])
            lam = 1e-10 * float(np.linalg.norm(F[-1]))
            # (dF^T dF + lam I) gamma = dF^T F[-1]
            ATA = dF.T @ dF + lam * np.eye(dF.shape[1])
            gamma = np.linalg.solve(ATA, dF.T @ F[-1])
            x_new = G[-1] - dG @ gamma
        gx_new = T(x_new)
        G.append(gx_new)
        F.append(gx_new - x_new)
        residuals.append(float(np.linalg.norm(F[-1])))
        x = x_new
        if residuals[-1] < tol:
            return x, residuals, True
    return x, residuals, False


def torchdeq_anderson(T, x0: NDArray[np.float64], tol: float = TOL,
                     max_iter: int = MAX_ITER):
    """Wrap certifip's T (numpy) so torchdeq's anderson_solver can call it.

    torchdeq's `anderson_solver(func, x0, ...)` expects a batched tensor of
    shape `(B, *)` and returns `(final_tensor, indexing_list, stat_dict)`.
    We reshape our flat vector to `(1, BATCH*DIM_Z)` for torchdeq's bookkeeping.
    Timing thus reflects numpy-side cost + per-step tensor copies.
    """
    import torch

    x0_t = torch.from_numpy(x0.copy().reshape(1, -1))

    def T_torch(z_t: "torch.Tensor") -> "torch.Tensor":
        # z_t: (1, dim). Flatten to 1-D for numpy T.
        z_np = z_t.detach().cpu().numpy().astype(np.float64).reshape(-1)
        y_np = T(z_np)
        return torch.from_numpy(y_np.reshape(1, -1)).to(z_t.dtype)

    # anderson_solver returns (torch.Tensor final, list, dict stats)
    final_t, _indexing, stats = anderson_solver(
        T_torch, x0_t, max_iter=max_iter, tol=tol, m=5, lam=1e-4,
        stop_mode="abs",
    )
    x_final = final_t.detach().cpu().numpy().astype(np.float64).reshape(-1)

    # stats is a dict whose values can be tensors or lists of tensors.
    # The useful entries are 'abs_trace' (per-step absolute residuals,
    # shape (max_iter_done, B)) and 'nstep' (shape (B,)).
    abs_trace_raw = stats.get("abs_trace", None)
    if abs_trace_raw is None:
        abs_trace = [float(np.linalg.norm(T(x_final) - x_final))]
    else:
        # abs_trace: list of per-step scalars (B=1)
        abs_trace = [float(v.detach().cpu().numpy().ravel()[0]) for v in abs_trace_raw]
    nstep_raw = stats.get("nstep", None)
    if nstep_raw is not None:
        nstep = int(nstep_raw.detach().cpu().numpy().ravel()[0])
    else:
        nstep = len(abs_trace)
    converged = (len(abs_trace) > 0) and (abs_trace[-1] < tol)
    # Report iters as number of function evaluations actually taken
    iters_reported = max(nstep, len(abs_trace))
    return x_final, abs_trace, converged, iters_reported


def run_seed(seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    W_z, W_x = build_deq_cell(seed)
    x_batch = rng.standard_normal((BATCH, DIM_X)).astype(np.float64)
    T = batched_operator(W_z, W_x, x_batch)
    z0 = np.zeros(BATCH * DIM_Z, dtype=np.float64)
    rows: list[dict] = []

    # (i) certifip Picard (dispatched)
    t0 = time.perf_counter()
    res_cf = picard(T, z0, max_iter=MAX_ITER, tol=TOL)
    dt_cf = time.perf_counter() - t0
    rows.append(
        dict(method="certifip_picard", seed=seed, time_s=dt_cf,
             iters=int(res_cf.n_iter), converged=bool(res_cf.converged),
             final_res=float(res_cf.residuals[-1]))
    )

    # (ii) bare Picard (reimplemented identically — control for certifip overhead)
    t0 = time.perf_counter()
    x = z0.copy()
    bare_residuals: list[float] = []
    for k in range(MAX_ITER):
        y = T(x)
        r = float(np.linalg.norm(y - x))
        bare_residuals.append(r)
        x = y
        if r < TOL:
            break
    dt_bare = time.perf_counter() - t0
    rows.append(
        dict(method="bare_picard", seed=seed, time_s=dt_bare,
             iters=len(bare_residuals), converged=bare_residuals[-1] < TOL,
             final_res=bare_residuals[-1])
    )

    # (iii) hand-rolled Anderson (Walker-Ni)
    t0 = time.perf_counter()
    x_a, res_a, conv_a = hand_anderson(T, z0, m=5)
    dt_a = time.perf_counter() - t0
    rows.append(
        dict(method="hand_anderson", seed=seed, time_s=dt_a,
             iters=len(res_a), converged=bool(conv_a), final_res=float(res_a[-1]))
    )

    # (iv) torchdeq.anderson_solver — only if available
    if HAS_TORCHDEQ and HAS_TORCH:
        try:
            t0 = time.perf_counter()
            x_td, res_td, conv_td, iters_td = torchdeq_anderson(T, z0)
            dt_td = time.perf_counter() - t0
            rows.append(
                dict(method="torchdeq_anderson", seed=seed, time_s=dt_td,
                     iters=int(iters_td), converged=bool(conv_td),
                     final_res=float(res_td[-1]))
            )
        except Exception as e:
            rows.append(
                dict(method="torchdeq_anderson", seed=seed,
                     error=f"{type(e).__name__}: {e}")
            )
    return rows


def main() -> None:
    all_rows: list[dict] = []
    for seed in SEEDS:
        rows = run_seed(seed)
        all_rows.extend(rows)
        for r in rows:
            label = r["method"]
            if "error" in r:
                print(f"[seed {seed}] {label:22s}  ERROR: {r['error']}")
            else:
                print(
                    f"[seed {seed}] {label:22s}  time={r['time_s']*1e3:7.2f} ms  "
                    f"iters={r['iters']:4d}  conv={r['converged']}"
                )
    out = DATA / "realworld_bench_deq.json"
    out.write_text(json.dumps(all_rows, indent=2), encoding="utf-8")
    print(f"\nWrote {len(all_rows)} rows to {out}")


if __name__ == "__main__":
    main()

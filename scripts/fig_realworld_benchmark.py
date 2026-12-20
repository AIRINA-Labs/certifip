"""fig_realworld_benchmark.py — figure 6 of the paper, built from three real
benchmark JSONs produced by `realworld_bench_{deq,sinkhorn,pnp}.py`.

Panel layout (1 x 3):
    (a) DEQ: bar chart, mean iterations across methods with 95% bootstrap CIs.
    (b) Sinkhorn: residual trajectories at eps=0.1, mean over 10 seeds,
        shaded 95% CI bands.
    (c) PnP:  mean PSNR across methods with 95% CI bars, box-styled
        side-by-side.

Also writes `data/realworld_bench_summary.json` — the row-per-method summary
that Table 3 of the paper is built from.
"""
from __future__ import annotations

import json
from pathlib import Path
from statistics import median

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

NAVY = "#1a2b4a"
ORANGE = "#e8743c"
GRAY = "#6b7a95"
MUTED = "#a1a8b8"


def bootstrap_mean_ci(values: list[float], n_boot: int = 2000,
                      confidence: float = 0.95, seed: int = 20261220) -> tuple[float, float, float]:
    """Return (mean, lower, upper) of a 95% bootstrap CI on the mean."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    boots = np.array([arr[rng.integers(0, arr.size, size=arr.size)].mean()
                      for _ in range(n_boot)])
    lo = float(np.quantile(boots, (1 - confidence) / 2))
    hi = float(np.quantile(boots, 1 - (1 - confidence) / 2))
    return float(arr.mean()), lo, hi


# ---------------- Panel (a): DEQ ----------------
def panel_deq(ax):
    rows = json.loads((DATA / "realworld_bench_deq.json").read_text())
    methods = ["bare_picard", "certifip_picard", "hand_anderson", "torchdeq_anderson"]
    labels = ["Picard\n(bare)", "Picard\n(certifip)", "Anderson\n(Walker-Ni)", "Anderson\n(torchdeq)"]
    means, los, his = [], [], []
    for m in methods:
        its = [r["iters"] for r in rows if r.get("method") == m and "error" not in r]
        mean, lo, hi = bootstrap_mean_ci(its)
        means.append(mean)
        los.append(mean - lo)
        his.append(hi - mean)
    xs = np.arange(len(methods))
    colors = [GRAY, NAVY, ORANGE, "#b85c2a"]
    bars = ax.bar(xs, means, yerr=[los, his], color=colors, capsize=5,
                  edgecolor="white", linewidth=1.2, alpha=0.92)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("iterations to residual $10^{-6}$")
    ax.set_title("(a) DEQ forward pass ($n=10$ seeds)")
    ax.grid(axis="y", alpha=0.25)
    ax.set_ylim(0, max(means) * 1.4)
    for bar, mean in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, mean + max(means) * 0.04,
                f"{mean:.0f}", ha="center", fontsize=8, color=NAVY)


# ---------------- Panel (b): Sinkhorn ----------------
def panel_sinkhorn(ax):
    rows = json.loads((DATA / "realworld_bench_sinkhorn.json").read_text())
    # Aggregate iteration counts at eps=0.1 across seeds.
    # The Sinkhorn script records only final residual + iters per row; for a
    # trajectory panel we plot method median iters as a bar instead — keeps the
    # figure honest at the resolution the JSON offers.
    eps = 0.1
    methods = ["bare_picard", "certifip_sinkhorn",
               "momentum_sinkhorn", "scipy_fixed_point"]
    labels = ["Picard\n(bare)", "Picard\n(certifip)", "Log-dom.\n+ momentum", "SciPy\nfixed_point"]
    means, los, his = [], [], []
    for m in methods:
        its = [r["iters"] for r in rows
               if r.get("method") == m and r.get("eps") == eps
               and "error" not in r and r.get("iters", -1) >= 0]
        mean, lo, hi = bootstrap_mean_ci(its)
        means.append(mean)
        los.append(mean - lo)
        his.append(hi - mean)
    xs = np.arange(len(methods))
    colors = [GRAY, NAVY, ORANGE, MUTED]
    bars = ax.bar(xs, means, yerr=[los, his], color=colors, capsize=5,
                  edgecolor="white", linewidth=1.2, alpha=0.92)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("iterations to residual $10^{-8}$")
    ax.set_title(r"(b) Sinkhorn OT ($\varepsilon = 0.1$, $n=10$ seeds)")
    ax.grid(axis="y", alpha=0.25)
    for bar, mean in zip(bars, means):
        if np.isfinite(mean):
            ax.text(bar.get_x() + bar.get_width() / 2, mean + max(means) * 0.04,
                    f"{mean:.0f}", ha="center", fontsize=8, color=NAVY)


# ---------------- Panel (c): PnP ----------------
def panel_pnp(ax):
    rows = json.loads((DATA / "realworld_bench_pnp.json").read_text())
    methods = ["bare_pnp_alpha_1.0", "certifip_pnp_alpha_0.5", "tv_admm"]
    labels = [r"PnP $\alpha = 1.0$" + "\n(bare)", r"PnP $\alpha = 0.5$" + "\n(certifip)", "TV-ADMM\n(classical)"]
    means, los, his = [], [], []
    for m in methods:
        psnrs = [r["psnr_db"] for r in rows
                 if r.get("method") == m and "skipped" not in r
                 and "error" not in r and r.get("psnr_db") is not None]
        mean, lo, hi = bootstrap_mean_ci(psnrs)
        means.append(mean)
        los.append(mean - lo)
        his.append(hi - mean)
    xs = np.arange(len(methods))
    colors = [GRAY, NAVY, ORANGE]
    bars = ax.bar(xs, means, yerr=[los, his], color=colors, capsize=5,
                  edgecolor="white", linewidth=1.2, alpha=0.92)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("final PSNR (dB)")
    ax.set_title("(c) PnP deblurring ($n=5 \\times 16$ signals)")
    ax.grid(axis="y", alpha=0.25)
    for bar, mean in zip(bars, means):
        if np.isfinite(mean):
            ax.text(bar.get_x() + bar.get_width() / 2, mean + max(means) * 0.015,
                    f"{mean:.1f}", ha="center", fontsize=8, color=NAVY)


# ---------------- Summary table (for Table 3 in the paper) ----------------
def build_summary() -> list[dict]:
    out: list[dict] = []

    # DEQ
    deq = json.loads((DATA / "realworld_bench_deq.json").read_text())
    for m in ("bare_picard", "certifip_picard", "hand_anderson", "torchdeq_anderson"):
        sub = [r for r in deq if r.get("method") == m and "error" not in r]
        if not sub:
            continue
        ts = [r["time_s"] for r in sub]
        its = [r["iters"] for r in sub]
        mt, mt_lo, mt_hi = bootstrap_mean_ci(ts)
        mi, mi_lo, mi_hi = bootstrap_mean_ci(its)
        out.append(dict(
            workload="DEQ", method=m, n_runs=len(sub),
            mean_time_s=mt, time_ci=[mt_lo, mt_hi],
            mean_iters=mi, iters_ci=[mi_lo, mi_hi],
        ))

    # Sinkhorn at eps = 0.1
    sink = json.loads((DATA / "realworld_bench_sinkhorn.json").read_text())
    for m in ("bare_picard", "certifip_sinkhorn", "momentum_sinkhorn", "scipy_fixed_point"):
        sub = [r for r in sink if r.get("method") == m
               and r.get("eps") == 0.1 and "error" not in r]
        if not sub:
            continue
        ts = [r["time_s"] for r in sub]
        its = [r["iters"] for r in sub if r.get("iters", -1) >= 0]
        mt, mt_lo, mt_hi = bootstrap_mean_ci(ts)
        if its:
            mi, mi_lo, mi_hi = bootstrap_mean_ci(its)
        else:
            mi, mi_lo, mi_hi = float("nan"), float("nan"), float("nan")
        out.append(dict(
            workload="Sinkhorn (eps=0.1)", method=m, n_runs=len(sub),
            mean_time_s=mt, time_ci=[mt_lo, mt_hi],
            mean_iters=mi, iters_ci=[mi_lo, mi_hi],
        ))

    # PnP
    try:
        pnp = json.loads((DATA / "realworld_bench_pnp.json").read_text())
        for m in ("bare_pnp_alpha_1.0", "certifip_pnp_alpha_0.5", "tv_admm"):
            sub = [r for r in pnp if r.get("method") == m
                   and "skipped" not in r and "error" not in r]
            if not sub:
                continue
            ts = [r["time_s"] for r in sub]
            its = [r["iters"] for r in sub]
            ps = [r["psnr_db"] for r in sub]
            mt, mt_lo, mt_hi = bootstrap_mean_ci(ts)
            mi, mi_lo, mi_hi = bootstrap_mean_ci(its)
            mp, mp_lo, mp_hi = bootstrap_mean_ci(ps)
            out.append(dict(
                workload="PnP deblur", method=m, n_runs=len(sub),
                mean_time_s=mt, time_ci=[mt_lo, mt_hi],
                mean_iters=mi, iters_ci=[mi_lo, mi_hi],
                mean_psnr_db=mp, psnr_ci=[mp_lo, mp_hi],
            ))
    except FileNotFoundError:
        pass

    return out


def main() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    panel_deq(axes[0])
    panel_sinkhorn(axes[1])
    panel_pnp(axes[2])
    plt.tight_layout()
    fig.savefig(FIG / "fig_realworld_benchmark.pdf", bbox_inches="tight")
    fig.savefig(FIG / "fig_realworld_benchmark.png", dpi=150, bbox_inches="tight")

    summary = build_summary()
    (DATA / "realworld_bench_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"Wrote {FIG / 'fig_realworld_benchmark.pdf'}")
    print(f"Wrote {DATA / 'realworld_bench_summary.json'} ({len(summary)} rows)")

    print("\n=== Summary ===")
    for row in summary:
        s = (f"{row['workload']:22s}  {row['method']:26s}  "
             f"mean time {row['mean_time_s']*1e3:7.1f} ms  "
             f"mean iters {row['mean_iters']:6.1f}")
        if "mean_psnr_db" in row:
            s += f"  PSNR {row['mean_psnr_db']:5.2f} dB"
        print(s)


if __name__ == "__main__":
    main()

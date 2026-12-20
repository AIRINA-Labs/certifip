"""Substitute [X_Y_Z] placeholders in main.tex with real numbers from the
realworld_bench_summary.json file.

Run AFTER:
    python scripts/realworld_bench_deq.py
    python scripts/realworld_bench_sinkhorn.py
    python scripts/realworld_bench_pnp.py
    python scripts/fig_realworld_benchmark.py

Then:
    python scripts/_substitute_placeholders.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEX = ROOT / "main.tex"
SUMMARY = ROOT / "data" / "realworld_bench_summary.json"

# ---- per-workload lookup ----
METHOD_MAP = {
    # (workload, method) -> placeholder prefix
    ("DEQ", "bare_picard"): "DEQ_BARE",
    ("DEQ", "certifip_picard"): "DEQ_CFP",
    ("DEQ", "hand_anderson"): "DEQ_WN",
    ("DEQ", "torchdeq_anderson"): "DEQ_TD",
    ("Sinkhorn (eps=0.1)", "bare_picard"): "SNK_BARE",
    ("Sinkhorn (eps=0.1)", "certifip_sinkhorn"): "SNK_CFP",
    ("Sinkhorn (eps=0.1)", "momentum_sinkhorn"): "SNK_MOM",
    ("Sinkhorn (eps=0.1)", "scipy_fixed_point"): "SNK_SP",
    ("PnP deblur", "bare_pnp_alpha_1.0"): "PNP_BARE",
    ("PnP deblur", "certifip_pnp_alpha_0.5"): "PNP_CFP",
    ("PnP deblur", "tv_admm"): "PNP_TV",
}


def main() -> None:
    summary = json.loads(SUMMARY.read_text())
    tex = TEX.read_text(encoding="utf-8")

    for row in summary:
        key = (row["workload"], row["method"])
        prefix = METHOD_MAP.get(key)
        if prefix is None:
            continue

        # Time
        t_ms = row["mean_time_s"] * 1000.0
        t_lo = row["time_ci"][0] * 1000.0
        t_hi = row["time_ci"][1] * 1000.0
        time_str = f"${t_ms:.1f}~[{t_lo:.1f},{t_hi:.1f}]$"
        tex = tex.replace(f"[{prefix}_T]", time_str)
        # Legacy forms (kept for compat with earlier draft sentinels)
        tex = tex.replace(f"[{prefix}_T_BARE]", time_str)
        tex = tex.replace(f"[{prefix}_T_CFP]", time_str)
        tex = tex.replace(f"[{prefix}_T_WN]", time_str)
        tex = tex.replace(f"[{prefix}_T_TD]", time_str)
        tex = tex.replace(f"[{prefix}_T_MOM]", time_str)
        tex = tex.replace(f"[{prefix}_T_SP]", time_str)
        tex = tex.replace(f"[{prefix}_T_TV]", time_str)

        # Iters — Sinkhorn SciPy and some cells may have NaN mean
        if not (row["mean_iters"] != row["mean_iters"]):  # not NaN
            i_mean = row["mean_iters"]
            i_lo = row["iters_ci"][0]
            i_hi = row["iters_ci"][1]
            iters_str = f"${i_mean:.0f}~[{i_lo:.0f},{i_hi:.0f}]$"
            tex = tex.replace(f"[{prefix}_I]", iters_str)
            tex = tex.replace(f"[{prefix}_I_BARE]", iters_str)
            tex = tex.replace(f"[{prefix}_I_CFP]", iters_str)
            tex = tex.replace(f"[{prefix}_I_WN]", iters_str)
            tex = tex.replace(f"[{prefix}_I_TD]", iters_str)
            tex = tex.replace(f"[{prefix}_I_MOM]", iters_str)
            tex = tex.replace(f"[{prefix}_I_TV]", iters_str)

        # PSNR for PnP
        if "mean_psnr_db" in row:
            p_mean = row["mean_psnr_db"]
            p_lo = row["psnr_ci"][0]
            p_hi = row["psnr_ci"][1]
            psnr_str = f"${p_mean:.1f}~[{p_lo:.1f},{p_hi:.1f}]$"
            tex = tex.replace(f"[{prefix}_P]", psnr_str)
            tex = tex.replace(f"[{prefix}_P_BARE]", psnr_str)
            tex = tex.replace(f"[{prefix}_P_CFP]", psnr_str)
            tex = tex.replace(f"[{prefix}_P_TV]", psnr_str)

    # Sinkhorn convergence rate — special
    with open(ROOT / "data" / "realworld_bench_sinkhorn.json") as f:
        sink = json.load(f)
    for method, prefix in (("bare_picard", "SNK_BARE"), ("certifip_sinkhorn", "SNK_CFP"),
                          ("momentum_sinkhorn", "SNK_MOM"), ("scipy_fixed_point", "SNK_SP")):
        sub = [r for r in sink if r.get("method") == method and r.get("eps") == 0.1 and "error" not in r]
        conv = sum(1 for r in sub if r.get("converged"))
        tex = tex.replace(f"[{prefix}_C]", f"${conv}$")
        tex = tex.replace(f"[{prefix}_C_BARE]", f"${conv}$")
        tex = tex.replace(f"[{prefix}_C_CFP]", f"${conv}$")
        tex = tex.replace(f"[{prefix}_C_MOM]", f"${conv}$")
        tex = tex.replace(f"[{prefix}_C_SP]", f"${conv}$")

    # PnP paragraph has [PNP_PSNR_GAP] and [PNP_ITER_ADV] — fill from PnP summary.
    pnp_rows = [r for r in summary if r["workload"] == "PnP deblur"]
    if pnp_rows:
        cfp = next((r for r in pnp_rows if r["method"] == "certifip_pnp_alpha_0.5"), None)
        bare = next((r for r in pnp_rows if r["method"] == "bare_pnp_alpha_1.0"), None)
        if cfp and bare:
            psnr_gap = cfp["mean_psnr_db"] - bare["mean_psnr_db"]
            iter_adv = bare["mean_iters"] - cfp["mean_iters"]
            tex = tex.replace("[PNP_PSNR_GAP]", f"${psnr_gap:+.2f}$")
            tex = tex.replace("[PNP_ITER_ADV]", f"${iter_adv:+.1f}$")

    # Find any remaining placeholders
    leftover = re.findall(r"\[(?:DEQ|SNK|PNP)_[A-Z_]+\]", tex)
    if leftover:
        print(f"WARNING: {len(leftover)} placeholders unresolved: {sorted(set(leftover))}")

    TEX.write_text(tex, encoding="utf-8")
    print(f"Updated {TEX}")


if __name__ == "__main__":
    main()

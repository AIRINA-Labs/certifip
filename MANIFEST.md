# Reproducibility manifest — certifip paper

Every figure and table in `main.pdf` is reproduced by the following scripts.
Seeds are fixed (seed = 20261219) in each file.

| Paper artefact | Script | Output files |
|---|---|---|
| Fig. 1 (Lipschitz certificate) | `scripts/fig_lipschitz_certificate.py` | `figures/fig_lipschitz_certificate.{pdf,png}` |
| Fig. 2 (convergence regimes) | `scripts/fig_convergence_regimes.py` | `figures/fig_convergence_regimes.{pdf,png}` |
| Fig. 3 (DEQ training) | `scripts/fig_deq_training.py` | `figures/fig_deq_training.{pdf,png}` |
| Fig. 4 (Sinkhorn Hilbert) | `scripts/fig_sinkhorn_hilbert.py` | `figures/fig_sinkhorn_hilbert.{pdf,png}` |
| Fig. 5 (PnP ADMM) | `scripts/fig_pnp_admm.py` | `figures/fig_pnp_admm.{pdf,png}` |
| Fig. 6 (speedup benchmark) | `scripts/fig_speedup_benchmark.py` | `figures/fig_speedup_benchmark.{pdf,png}` |
| Tab. 2 (speedup numbers) | `scripts/fig_speedup_benchmark.py` | `data/speedup_table.json` |
| Tab. 1 (comparator matrix) | manually curated in `main.tex`  | --- |
| Tab. 3 (dependencies) | manually curated in `main.tex` | --- |
| Tab. 4 (reproducibility map) | manually curated in `main.tex` (this file) | --- |

## Run order

Any order works — scripts are independent. To regenerate all:

```bash
cd certifip
for s in scripts/fig_*.py; do python "$s"; done
```

Each script also writes an ASCII run log to `data/log_<name>.txt`.

## Headline numbers printed to stdout

- Convergence regimes: empirical Picard rate ~ 0.54 vs theoretical L = 0.7 (asymptotic transient); nonexpansive Picard final residual = 5.6e-2; nonexpansive Halpern final residual = 6.6e-3.
- Lipschitz certification: max estimator $\widehat L_n$ reaches within 10% of true L at n ~ 4000 pairs in dim 50.
- Sinkhorn: theoretical and empirical contraction factors agree over $\varepsilon \in [0.01, 1.0]$.
- DEQ training: 100% test acc; final avg iters per batch: Picard 16.5, Anderson 13.2 (× 1.25 speedup).
- PnP ADMM: PSNR 22.07 → 23.40 dB (+1.33 dB) on 1D piecewise-smooth deblurring.
- Speedup benchmark: nonexpansive regime, Picard does not reach 1e-8 in 10 000 iters; KM 413 iters (24.2× iteration speedup, 3.7× wall-clock speedup).

Hardware: single-core Intel i5-1335U @ 3.4 GHz, Python 3.13.5, numpy 2.1.3,
scipy 1.16.3, matplotlib 3.10.0, torch 2.10.0 CPU.

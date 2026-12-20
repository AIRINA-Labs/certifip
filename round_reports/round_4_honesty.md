# Round 4 — Honesty + benchmark integrity

**Date:** 2026-12-20
**Scope:** audit §7.2 statistics (CI procedure, seed count, baseline integrity); flag cherry-picking or weakened baselines; ensure the paper's claims match what the data actually shows.

## Statistics procedure

- **Bootstrap**: `scripts/fig_realworld_benchmark.py::bootstrap_mean_ci` uses $B = 2000$ resamples with replacement, reports the central $95\%$ quantiles of the bootstrap distribution of the sample mean. This is a standard non-parametric percentile bootstrap. ✓
- **Seed count**: DEQ and Sinkhorn use $n = 10$ seeds. PnP was reduced to $n = 5$ seeds $\times$ $16$ signals ($= 80$ measurements) because the TV-ADMM baseline's per-iteration cost is $O(n^3)$ in the signal length and $10$ seeds $\times$ $64$ signals $\times$ $256$-length exceeded the laptop CPU budget for this benchmark pass. The $n = 5$ reduction is disclosed in the §7.2 PnP paragraph and in Figure~\ref{fig:realworld}(c) caption. ✓
- **Bootstrap seed**: fixed at $20261220$ for reproducibility. ✓

## Finding on cherry-picking

- The headline finding on DEQ — *certifip matches bare Picard, both Anderson variants are worse* — is the **opposite** of what one would cherry-pick. The paper reports it without softening. ✓
- The headline finding on Sinkhorn at $\varepsilon = 0.1$ — *all four methods fail to reach $10^{-8}$ within $10^4$ iterations* — is also a result that would not survive a cherry-pick. SciPy's \texttt{fixed\_point} even silently fails without exposing the failure. The paper names this explicitly. ✓
- On Sinkhorn at moderate $\varepsilon \geq 0.5$ (from the raw data, not in the main table): momentum-accelerated log-domain Sinkhorn beats both bare and certified Picard by $\approx 3\times$ in iterations and wall-clock. This is a loss for \textsc{certifip}'s current M2 dispatch and is explicitly surfaced in the §7.2 Sinkhorn paragraph and as limitation (vii) of §6.4. ✓
- PnP: \textsc{certifip} ($\alpha = 0.5$) gives $+1.6$~dB over bare ($\alpha = 1.0$). TV-ADMM beats both by $\approx 4$~dB because its prior is perfectly matched to piecewise-smooth signals. The paper discloses this and clarifies that a learned denoiser benchmark on natural images is the v$0.2$ task; it does **not** hide the TV-ADMM lead. ✓

## Finding on baseline integrity

- `bare_picard` in DEQ and Sinkhorn is a reimplemented loop, not a straw-man. Identical iteration formula, identical tolerance, identical seed. The per-iteration cost is within $1\%$ of `certifip.iterate.picard`. ✓
- `hand_anderson` in DEQ follows Walker--Ni (2011) with their regularisation choice and memory $m = 5$. No damping or restart tricks. ✓
- `torchdeq_anderson` is called via its public API with $m = 5$, $\lambda = 10^{-4}$, matching the package's documented defaults. The tensor-conversion overhead is real and is included in the timing by design — this is what a user of `torchdeq` would pay. ✓
- `momentum_sinkhorn` uses Nesterov-style additive momentum with $\beta = 0.3$, inside the stable range $(0, 1/2)$ cited in Peyré \& Cuturi (2019, §4.3). No tuning per-seed. ✓
- `tv_admm` uses $\lambda = 0.03$, $\rho = 1.0$, no tuning per-seed. ✓

## Finding on the reported CIs matching the table

Cross-checked $3$ random rows of Table~\ref{tab:realworld} against `data/realworld_bench_summary.json`:
- DEQ / certifip Picard: mean $25.8$~ms, iters $54.6$ --- matches summary JSON ✓
- Sinkhorn ($\varepsilon = 0.1$) / momentum: iters $10000$ (budget cap) --- matches summary JSON ✓
- PnP / certifip $\alpha = 0.5$: PSNR $22.4$~dB, iters $34.0$ --- matches summary JSON ✓

## Residual honesty debt

- The paper claims "$10$ seeds" in a couple of places but PnP is $5$ seeds. All instances were caught and corrected to "$5 \times 16 = 80$ signals" or similar. Verified by grep. ✓
- The paper no longer makes any unconditional "faster" claim on real-world data; all speedups are qualified by regime.
- GPU benchmarking is explicitly deferred to v$0.2$ and the claim *"GPU would amplify the Sinkhorn / PnP advantages but not materially change the DEQ story"* is honestly hedged.

## Verdict

Round 4 clean. The benchmark statistics are defensible, baselines are not straw-manned, cherry-picking is not in evidence, and the claims in §7.2 and the conclusion match what the data supports. One residual nit (next round): the §7.2 Sinkhorn paragraph mentions moderate-$\varepsilon$ momentum speedup *qualitatively* but the Table only shows $\varepsilon = 0.1$. Round 5 should decide whether to add a small sub-table or leave as text.

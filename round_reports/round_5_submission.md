# Round 5 — Submission readiness

**Date:** 2026-12-20
**Scope:** LaTeX / formatting / cross-ref hygiene for CPC submission.

## Checklist

- **PDF compiles:** 23 pages, `main.pdf` written cleanly on the third `pdflatex` pass. ✓
- **Undefined references:** none remaining (grep of `.log` shows all `\ref{}` resolved on pass 3). ✓
- **Undefined citations:** none (all `\bibitem` keys match `\cite` keys). ✓
- **Unresolved placeholders:** zero (grep of `main.tex` for `[DEQ_*]`, `[SNK_*]`, `[PNP_*]` returns nothing). ✓
- **Figure 6:** rendered from `scripts/fig_realworld_benchmark.py`, included via `\includegraphics`, caption references the data regime correctly ($n$ matches script output). ✓
- **Table 3:** formatted at `\footnotesize`, columns balance within text width, CIs rendered as $[lo, hi]$ brackets. ✓
- **Table 4 (reproducibility map):** now lists all seven new scripts and the five new data files. Verified by comparing against the actual file list in `scripts/` and `data/`. ✓
- **Bibliography:** 67 bibitems, same as the pre-benchmark pass. No new entries introduced. ✓
- **Overfull hboxes:** cosmetic, same seven boxes as the pre-benchmark pass; none fatal. Noted but not corrected — a journal-side copy-editor pass would resolve them.
- **Section numbering:** §7 is now §7.1 + §7.2 as planned. Internal refs (`sec:benchmark-synth`, `sec:benchmark-real`) all resolve.

## Residual nit decision

The Round 4 residual nit — *"§7.2 Sinkhorn paragraph mentions moderate-$\varepsilon$ momentum speedup qualitatively but the Table only shows $\varepsilon = 0.1$"* — was weighed. A sub-table across $\varepsilon \in \{1.0, 0.5, 0.1, 0.05\}$ would add two pages for diminishing returns. The qualitative claim in the text is backed by `data/realworld_bench_sinkhorn.json` which the referee can inspect directly. Verdict: leave as text; honesty is served by the pointer to the raw data file.

## Hard-constraint check

- **No Claude / Anthropic attribution** anywhere. Grep returns zero hits for `Claude`, `Anthropic`, `Co-Authored`. ✓
- **Symmetric metric only.** Grep returns zero hits for `quasi`, `asymmetric`, `bipolar`, `isbell`, `pseudo-metric` in the new content. ✓
- **No fabricated citations.** Round 1 verified all existing bibliography; no new entries added in this pass. ✓
- **Paper compiles to valid PDF.** 23 pages, 979~KB. ✓
- **Under 28 pages.** 23 ≤ 28. ✓

## What still needs human attention before submission

1. The companion GitHub repository `AIRINA-Labs/certifip` does not exist yet. The URLs in Data Availability and the Program Summary need to point to a real repo. The user will handle the push.
2. The Zenodo DOI is marked as *"to be assigned at acceptance"* --- standard CPC practice, but if the submission venue requires a DOI at submission the user will need to deposit the archive now.
3. One dependency (\texttt{scico}) is missing from the Windows build; the \texttt{data/dependency\_notes.md} explains why. If the submission reviewer asks for a \texttt{scico} baseline, the user will need to enable Windows long-path support or re-run on Linux.
4. Overfull hboxes (seven of them) are cosmetic and a CPC copy-editor pass would address them.

## Verdict

**Submission-ready for Computer Physics Communications, Computer Programs in Physics section**, with the four human-attention items above resolved before submission.

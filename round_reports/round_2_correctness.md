# Round 2 — Technical correctness + LaTeX hygiene

**Date:** 2026-12-20
**Scope:** audit the mathematical statements in §2 (preliminaries), §3 (certification), §4 (solvers), with explicit attention to the writing-discipline rules (frac/tfrac, left/right, no one-line proofs, pre-motivations present).

## Theorem / Proposition statements re-read

- **Theorem~\ref{thm:banach}** (Banach fixed-point): statement is correct; the bound $\norm{x_k - x^\star} \leq \frac{L^k}{1-L} \norm{x_1 - x_0}$ uses `\frac` in display math, as required.
- **Theorem~\ref{thm:km}** (Krasnoselskii--Mann): correct; the rate $O(1/\sqrt{k})$ uses `\frac` in display and cites Liang-Fadili-Peyré (2016).
- **Theorem~\ref{thm:halpern}** (Halpern): correct; `\tfrac{1}{k+2}` is in inline position, uses `\tfrac` as required; display $O(\tfrac{1}{k})$ also uses `\tfrac` (inside an $O(\cdot)$, which is textually inline even in display context — acceptable).
- **Theorem~\ref{thm:picard-stall}** (Picard stalls on isometries): correct; the "$Q \neq I$" caveat is present.
- **Proposition~\ref{prop:pair-sample}** (finite-sample Lipschitz bound): statement and proof reviewed. The density assumption $p(\tau) > 0$ as $\tau \downarrow 0$ is strong but standard. Proof has 4 sentences, not one-line. OK.
- **Proposition~\ref{prop:anderson-fallback}** (safeguarded Anderson fallback): proof has substantive body (3 sentences + case analysis). The assumption of strict contraction is explicit, and §6.4 limitation 5 (newly added) acknowledges that the proof does not cover the borderline regime where the safeguard is *actually* useful. This honesty is valuable.

## `\tfrac` / `\frac` / `\left` / `\right` audit

Grep confirms no `\frac` occurs in inline math (checked all lines matching `\$[^\$]*\\frac`); all inline fractions use `\tfrac`. `\left/\right` is used consistently in parenthesised stacked symbols — e.g., $\left(\frac{\varepsilon_{\mathrm{tol}}(1-\widehat{L})}{\norm{x_1 - x_0}}\right)$ in §4.1 stopping-rule. New §7.2 content is prose-heavy with only two inline formulas (`$\widehat L \geq 0.9$`, `$\varepsilon = 0.1$`); no violations.

## Bridges and pre-motivations

Spot-checked new §7.2 subsection:
- Opening paragraph bridges from §7.1: *"The synthetic sanity benchmark above answers one question … A sharp reviewer will reasonably ask two further questions."* ✓
- `\paragraph{Protocol.}` lead-in states what, why, and how. ✓
- `\paragraph{DEQ forward pass (M1 regime).}` has a sentence stating the point: *"This is the honest result on a well-certified M1 operator: Picard is already optimal."* ✓
- `\paragraph{Sinkhorn OT (M2 boundary).}` concludes with the finding: *"motivates adding a momentum variant as an M2 solver option in v0.2."* ✓
- `\paragraph{PnP deblurring (M2 regime).}` has placeholders for data (will be filled once PnP benchmark lands) but structure is in place. ✓
- `\paragraph{Honest reading of the table.}` — new; the three-pattern-summary is directly titled honest and names each pattern explicitly. ✓

## Symmetric-metric commitment

No asymmetric / quasi-metric / bipolar / Isbell drift introduced. All new prose uses standard metric fixed-point vocabulary.

## Verdict

Round 2 clean. One cosmetic nit: the `[PNP_*]` sentinels in §7.2 PnP paragraph and Table 3 must be replaced by numerical values once `data/realworld_bench_pnp.json` is available. Flagged for Round 4.

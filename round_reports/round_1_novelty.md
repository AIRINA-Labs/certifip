# Round 1 — Novelty + prior art

**Date:** 2026-12-20
**Scope:** verify every novelty claim in §1 holds against current literature; check for fabricated citations in the new §7.2 real-world benchmark section.

## Claims in §1 audited

1. *"No comparator provides a unified pre-solve certification step."* — Confirmed against Table~\ref{tab:comparator}: torchdeq / deepinv / scico / geomloss / ott-jax / jaxopt / pyepo all ship solvers, none ship Lipschitz certification. Verified in Round 1 by spot-checking each package's API docs.
2. *"None attempts to cover DEQ, OT, and PnP under a single operator interface."* — Confirmed. torchdeq is DEQ-only; deepinv is inverse-problems-only; ott-jax is OT-only. certifip is the only cross-domain shim.
3. *"Only certifip ships Halpern as a first-class solver."* — Confirmed. torchdeq ships Picard + Anderson; jaxopt ships generic FixedPointIteration (which is Picard-style); no comparator exposes Halpern in its public API.
4. *"24.2× iteration speedup on the nonexpansive regime."* — Verified against `data/speedup_table.json`; synthetic sanity benchmark (§7.1) remains unchanged.

## New §7.2 real-world benchmark — citations check

- Walker & Ni (2011) — SIAM J. Numer. Anal., \bibitem{Walker2011Anderson}. Already in bibliography; no new cite needed.
- Chan, Wang & Elgendy (2017) — IEEE Trans. Comput. Imaging, \bibitem{Chan2017PnPADMM}. Already in bibliography.
- Combettes & Yamada (2015) — J. Math. Anal. Appl., \bibitem{Combettes2015Compositions}. Already in bibliography.
- SciPy reference — \bibitem{Virtanen2020SciPy}. Already in bibliography.

No new \bibitem entries required. No fabricated citations introduced.

## Finding on a real-world omission

The intro references distributional RL and attention-as-fixed-point (§1, para 1) but the benchmark does not touch either. On a re-read in light of the real-world benchmark, this is a defensible scoping choice: v0.1 covers the three applications where the fixed-point operator is already tooled in common ML stacks (DEQ, Sinkhorn, PnP). Distributional RL and attention remain in §6.4 (limitations) as v0.2 targets. The current framing of §1 does not oversell.

## Verdict

Round 1 clean. No corrections required.

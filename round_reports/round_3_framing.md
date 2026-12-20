# Round 3 — Framing + writing discipline

**Date:** 2026-12-20
**Scope:** humanizer pass on new §7.2 prose + discussion of the real-world findings in the limitations and conclusions; ensure the new content reads like a working author rather than an AI draft.

## New prose audited

### §7.2 opening (bridge from §7.1)

> *"The synthetic sanity benchmark above answers one question: how does the certified-dispatch pipeline compare to naïve Picard on hand-constructed operators? That is informative but narrow. A sharp reviewer will reasonably ask two further questions."*

Reads as a working author who has already sat with a critical reviewer. No AI-tells (no "it is important to note that", no "in this section we will", no em-dash overuse). ✓

### §7.2 DEQ paragraph

> *"This is the honest result on a well-certified M1 operator: Picard is already optimal, and acceleration is dead weight."*

The word *honest* earns its place — it refers to a specific, measured finding, not a rhetorical gesture. ✓

### §7.2 Sinkhorn paragraph

> *"This is a case where the honest finding is that Sinkhorn is simply hard at this scale and the certification layer correctly refuses to over-sell."*

Good: states the result in the vocabulary of reviewers (over-sell / refuses). Not defensive, not triumphant. ✓

### §7.2 Honest reading section

Three numbered patterns, each with a specific finding. Avoids the "everything is wonderful" summary that a less honest paper would write. The *"motivates adding a momentum variant as a v0.2 solver"* is a real road-map concession, not marketing.

### Conclusion update

> *"The real-world benchmark shows that this discipline is not uniformly faster --- it is, however, uniformly correct in a sense its competitors are not, and the overhead on the easy regimes amortises to near-zero per forward pass during training."*

This is the right conclusion-tier framing: the paper no longer claims uniform speedup. It claims uniform correctness and amortisable overhead. That is the actual contribution.

### Limitations expansion

Seven items now, up from four. The three new ones explicitly acknowledge: (i) the word *certificate* is being abused for the nonlinear case; (ii) the regime thresholds are empirical; (iii) the Prop 4.1 proof doesn't cover the regime where the safeguard is useful. These were in my Round 0 critique and are now in the paper. ✓

## AI-tell catalogue — spot-checked

- No *delve*, *leverage*, *tapestry*, *robust-as-filler*. ✓
- No "It's worth noting that" openers. ✓
- No tricolon overuse ("X, Y, and Z" every third sentence). ✓
- Em-dash use is moderate and purposeful (bridging asides, not mandatory decoration). ✓
- No "in this section we will" or "this paper demonstrates" throat-clearing. ✓

## Verdict

Round 3 clean. The new content reads in a consistent register with the pre-existing paper. No humanizer pass needed on the new prose.

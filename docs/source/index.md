# certifip

**Certified fixed-point iteration for machine-learning operators.**

certifip bundles the classical metric fixed-point toolkit — Picard, Krasnoselskii-Mann,
Halpern, and safeguarded Anderson acceleration — with sample-based Lipschitz and
averaged-coefficient certificates, and ships adapters for the three recurring
fixed-point maps in modern ML: DEQ, Sinkhorn, and Plug-and-Play ADMM.

## The discipline

Fixed-point maps are everywhere in modern ML — equilibrium layers, Sinkhorn,
plug-and-play inverse problems, distributional Bellman operators, iterated
attention. Implementations typically pick one scheme (usually Picard) with
heuristic stopping and no check on whether the map is actually contractive.
certifip inverts that discipline:

1. **Certify** the operator's regime (contraction / nonexpansive / unknown)
   with an explicit confidence bound.
2. **Iterate** with the scheme that provably converges in that regime:
   Picard for strict contraction, Halpern or averaged KM for nonexpansive,
   safeguarded Anderson for the near-contraction frontier.
3. **Diagnose** convergence with the empirical contraction factor and
   residual summary; raise if the trajectory contradicts the certified regime.

## At a glance

```python
from certifip.certify import certify_lipschitz, Regime
from certifip.iterate import picard, halpern, anderson_safeguarded

cert = certify_lipschitz(T, dim=d, n_pairs=2000)
match cert.regime:
    case Regime.STRICT_CONTRACTION:
        result = anderson_safeguarded(T, x0)    # safe + fast
    case Regime.NONEXPANSIVE:
        result = halpern(T, x0, anchor=x0)      # strong convergence
    case Regime.UNKNOWN:
        raise ValueError(
            f"operator is not certifiably contractive on the sampled ball "
            f"(upper CI = {cert.upper_ci:.3f})"
        )
```

## Where to go next

- [Install](install.md) — pip, conda, from source.
- [Certify a regime](certify.md) — Lipschitz estimation, confidence bounds, verdict.
- [Iterate](iterate.md) — Picard, KM, Halpern, Anderson with safeguards.
- [Applications](applications.md) — DEQ, Sinkhorn, PnP-ADMM.
- [Paper](paper.md) — the CPC manuscript, benchmarks, and reproducibility index.

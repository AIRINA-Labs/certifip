# Certify a regime

## Why certify

Every iteration scheme in certifip is paired with a convergence guarantee that
holds only in a specific operator regime:

| Regime                       | Guarantee                               | Correct scheme          |
| ---------------------------- | --------------------------------------- | ----------------------- |
| Strict contraction ($L < 1$) | Linear in $L^k$; unique fixed point     | Picard / Anderson       |
| Nonexpansive ($L = 1$)       | Residual $\to 0$ in norm (weak / strong) | Krasnoselskii-Mann / Halpern |
| Unknown ($L > 1$ possible)   | None                                    | — refuse to iterate     |

Running Picard on an operator you believe is contractive but which is in fact
nonexpansive can silently stall — the residual plateaus and the scheme never
reaches the requested tolerance. certifip's job is to prevent that.

## The pair-sampling estimator

$$
\widehat{L}_n(T) = \max_{1 \le i \le n} \frac{\|T(x_i) - T(y_i)\|}{\|x_i - y_i\|}
$$

where $(x_i, y_i)$ are i.i.d. from the uniform distribution on a ball of radius
$r$ around the origin in $\mathbb{R}^d$. The estimator is conservative (it
converges to the true Lipschitz constant on that ball from below in the
population limit, from above on finite samples with positive probability).

```python
from certifip.certify import lipschitz_pair_sampled

ratios = lipschitz_pair_sampled(T, dim=d, n_pairs=2000, radius=1.0)
print(f"point estimate: {ratios.max():.4f}")
```

## Bootstrap upper CI

The maximum is heavy-tailed under resampling. certifip reports a bootstrap-quantile
upper bound:

```python
from certifip.certify import bootstrap_upper_ci

upper = bootstrap_upper_ci(ratios, confidence=0.95, n_boot=400)
print(f"upper 95% CI: {upper:.4f}")
```

## End-to-end verdict

```python
from certifip.certify import certify_lipschitz

cert = certify_lipschitz(T, dim=d, n_pairs=2000, confidence=0.95)
# cert.regime is one of STRICT_CONTRACTION, NONEXPANSIVE, UNKNOWN
```

The decision rule:

- `upper_ci <= 1 - slack` → strict contraction (default slack = $10^{-3}$).
- `upper_ci <= 1 + slack` → nonexpansive.
- Otherwise → unknown; downstream iteration refuses to proceed.

## Averaged coefficient

For a map $T = (1 - \alpha) I + \alpha N$ with $N$ nonexpansive (an
$\alpha$-averaged operator), certifip searches for the smallest $\alpha$ for
which the implied $N$ is nonexpansive at the $95$-quantile of the ratio sample:

```python
from certifip.certify import averaged_coefficient

alpha_hat = averaged_coefficient(T, dim=d, n_pairs=2000)
```

This is the input that lets Krasnoselskii-Mann pick its own step length.

## When sampling is not enough

For some operators the sampling ball misses the spectral extreme (e.g. a
Lipschitz constant realised only on a measure-zero direction). certifip's
confidence bound is w.r.t. the sampling distribution; it does not certify the
Lipschitz constant on the whole space. When analytic bounds are available
(spectral norm of an affine map, product of layer-wise Lipschitz constants for a
feed-forward network), prefer those and use certifip as an empirical sanity check.

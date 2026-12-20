# Iterate

Every scheme returns an `IterationResult` carrying the final iterate, the
residual trajectory, a converged flag, and scheme-specific extras.

## Picard

$$
x_{k+1} = T(x_k)
$$

Banach's theorem: when $T$ is an $L$-contraction with $L < 1$, Picard converges
linearly in $L^k$ to the unique fixed point.

```python
from certifip.iterate import picard

result = picard(T, x0, max_iter=1000, tol=1e-8)
```

**Correct regime**: strict contraction. On a nonexpansive map Picard may stall.

## Krasnoselskii-Mann

$$
x_{k+1} = (1 - \alpha) x_k + \alpha T(x_k), \quad \alpha \in (0, 1)
$$

Weakly convergent in Hilbert space when $T$ is nonexpansive and $\alpha$ is
chosen in $(0, 1)$. Averaged step size $\alpha = 1/2$ is the standard choice.

```python
from certifip.iterate import krasnoselskii_mann

result = krasnoselskii_mann(T, x0, alpha=0.5, max_iter=2000, tol=1e-8)
```

**Correct regime**: nonexpansive. The averaged form means $(1 - \alpha) I + \alpha T$
is itself averaged, so the Mann iteration is a Picard iteration of an averaged
operator — hence the weak-convergence guarantee.

## Halpern

$$
x_{k+1} = \beta_k\, a + (1 - \beta_k)\, T(x_k), \quad \beta_k = \tfrac{1}{k + 2}
$$

Strongly convergent (in norm) for nonexpansive $T$ on a Hilbert space to the
point of $\mathrm{Fix}(T)$ closest to the anchor $a$. The anchor controls which
fixed point you select when $T$ has many.

```python
from certifip.iterate import halpern

result = halpern(T, x0, anchor=x0, max_iter=2000, tol=1e-8)
```

**Correct regime**: nonexpansive. Prefer Halpern over KM when strong convergence
to a specific fixed point is required.

## Anderson acceleration (safeguarded)

Type-II Anderson stacks the last $m$ residuals and solves a small least-squares
problem to propose an accelerated update. certifip's variant runs a Picard
safeguard: if the proposed Anderson step would blow up the residual beyond
`safeguard_ratio` times the Picard residual, it falls back to the Picard step.

```python
from certifip.iterate import anderson_safeguarded

result = anderson_safeguarded(
    T, x0, m=5, eta=1.0, safeguard_ratio=0.99, max_iter=500, tol=1e-8,
)
print(result.extra["safeguards"])  # how many times the fallback triggered
```

**Correct regime**: strict contraction or strong near-contraction. Not safe on
raw nonexpansive maps without the safeguard (and even with it, Anderson may
offer no acceleration on them).

## Choosing a scheme

Given a `certifip.certify.LipschitzCertificate`:

| Certified regime      | Default scheme             |
| --------------------- | -------------------------- |
| `STRICT_CONTRACTION`  | `anderson_safeguarded`     |
| `NONEXPANSIVE`        | `halpern` with anchor = $x_0$ |
| `UNKNOWN`             | refuse to iterate          |

## Stopping

All schemes use the same stopping rule: $\|x_{k+1} - x_k\| < \texttt{tol}$. For
strict contractions this is standard. For nonexpansive $T$ a small residual is
necessary but not sufficient for convergence to a fixed point; use
`diagnose.contraction_estimate` to see whether the trajectory is on a
geometric-decay regime, and tighten `max_iter` otherwise.

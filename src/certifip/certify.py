"""certify.py — operator-regime certification.

Sample-based estimators of Lipschitz constants, averaged coefficients, and
regime verdicts (contraction / nonexpansive / unknown). The certificate is a
bootstrap confidence bound on the empirical Lipschitz estimator.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Callable

import numpy as np
from numpy.typing import NDArray

Operator = Callable[[NDArray[np.float64]], NDArray[np.float64]]


class Regime(str, Enum):
    STRICT_CONTRACTION = "strict_contraction"
    NONEXPANSIVE = "nonexpansive"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class LipschitzCertificate:
    """Output of a sample-based Lipschitz certification run."""

    estimate: float
    upper_ci: float
    confidence: float
    n_pairs: int
    regime: Regime


def lipschitz_pair_sampled(
    T: Operator,
    dim: int,
    *,
    n_pairs: int = 2000,
    radius: float = 1.0,
    rng: np.random.Generator | None = None,
) -> NDArray[np.float64]:
    """Pair-sampling estimator: returns the sampled ratios `||Tx - Ty|| / ||x - y||`.

    Sampling is from the uniform distribution on the ball of radius `radius`
    around the origin in R^dim. The maximum of the returned array is a
    conservative point estimate of the Lipschitz constant on that ball.
    """
    rng = rng if rng is not None else np.random.default_rng()
    xs = rng.standard_normal((n_pairs, dim))
    xs /= np.linalg.norm(xs, axis=1, keepdims=True) + 1e-12
    xs *= rng.uniform(0, radius, size=(n_pairs, 1))
    ys = rng.standard_normal((n_pairs, dim))
    ys /= np.linalg.norm(ys, axis=1, keepdims=True) + 1e-12
    ys *= rng.uniform(0, radius, size=(n_pairs, 1))
    tx = np.array([T(x) for x in xs])
    ty = np.array([T(y) for y in ys])
    num = np.linalg.norm(tx - ty, axis=1)
    den = np.linalg.norm(xs - ys, axis=1) + 1e-12
    return num / den


def bootstrap_upper_ci(
    ratios: NDArray[np.float64],
    *,
    confidence: float = 0.95,
    n_boot: int = 400,
    rng: np.random.Generator | None = None,
) -> float:
    """Upper 1-sided bootstrap confidence bound on max(ratios).

    Resamples with replacement, records the max of each resample, returns the
    `confidence`-quantile of those maxes as an upper CI on the true Lipschitz
    estimate. No smoothness assumption on `T` beyond integrability of the ratios.
    """
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must lie in (0, 1); got {confidence}")
    rng = rng if rng is not None else np.random.default_rng()
    n = len(ratios)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[b] = ratios[idx].max()
    return float(np.quantile(boots, confidence))


def certify_lipschitz(
    T: Operator,
    dim: int,
    *,
    n_pairs: int = 2000,
    radius: float = 1.0,
    confidence: float = 0.95,
    nonexpansive_slack: float = 1e-3,
    rng: np.random.Generator | None = None,
) -> LipschitzCertificate:
    """End-to-end Lipschitz certification.

    Verdict rule:
        upper_ci <= 1 - nonexpansive_slack  ->  STRICT_CONTRACTION
        upper_ci <= 1 + nonexpansive_slack  ->  NONEXPANSIVE
        otherwise                           ->  UNKNOWN
    """
    rng = rng if rng is not None else np.random.default_rng()
    ratios = lipschitz_pair_sampled(T, dim, n_pairs=n_pairs, radius=radius, rng=rng)
    est = float(ratios.max())
    upper = bootstrap_upper_ci(ratios, confidence=confidence, rng=rng)
    if upper <= 1.0 - nonexpansive_slack:
        regime = Regime.STRICT_CONTRACTION
    elif upper <= 1.0 + nonexpansive_slack:
        regime = Regime.NONEXPANSIVE
    else:
        regime = Regime.UNKNOWN
    return LipschitzCertificate(
        estimate=est,
        upper_ci=upper,
        confidence=confidence,
        n_pairs=n_pairs,
        regime=regime,
    )


def averaged_coefficient(
    T: Operator,
    dim: int,
    *,
    n_pairs: int = 2000,
    radius: float = 1.0,
    rng: np.random.Generator | None = None,
) -> float:
    """Estimate alpha in `T = (1 - alpha) I + alpha N` with `N` nonexpansive.

    When `T` is in fact `alpha`-averaged, the pair-sampling Lipschitz estimator
    of `(T - (1 - alpha) I) / alpha` lies at or below 1. We search alpha in
    (0, 1] for the smallest value that still yields nonexpansive residue.
    Returns the smallest alpha witnessed as feasible at the 0.95 quantile; falls
    back to 1.0 if no smaller alpha is feasible.
    """
    rng = rng if rng is not None else np.random.default_rng()
    xs = rng.standard_normal((n_pairs, dim))
    xs /= np.linalg.norm(xs, axis=1, keepdims=True) + 1e-12
    xs *= rng.uniform(0, radius, size=(n_pairs, 1))
    ys = rng.standard_normal((n_pairs, dim))
    ys /= np.linalg.norm(ys, axis=1, keepdims=True) + 1e-12
    ys *= rng.uniform(0, radius, size=(n_pairs, 1))
    tx = np.array([T(x) for x in xs])
    ty = np.array([T(y) for y in ys])

    for alpha in np.linspace(0.1, 1.0, 10):
        nx = (tx - (1 - alpha) * xs) / alpha
        ny = (ty - (1 - alpha) * ys) / alpha
        ratios = np.linalg.norm(nx - ny, axis=1) / (np.linalg.norm(xs - ys, axis=1) + 1e-12)
        if float(np.quantile(ratios, 0.95)) <= 1.0 + 1e-3:
            return float(alpha)
    return 1.0

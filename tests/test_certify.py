"""Tests for certify.{lipschitz_pair_sampled, certify_lipschitz, averaged_coefficient}."""
from __future__ import annotations

import numpy as np
import pytest

from certifip.certify import (
    Regime,
    averaged_coefficient,
    bootstrap_upper_ci,
    certify_lipschitz,
    lipschitz_pair_sampled,
)
from certifip.operators import affine_contraction


class TestLipschitzPairSampled:
    def test_recovers_known_contraction(self):
        T, _, _ = affine_contraction(dim=30, lipschitz=0.5, seed=1)
        rng = np.random.default_rng(0)
        ratios = lipschitz_pair_sampled(T, dim=30, n_pairs=2000, rng=rng)
        assert ratios.max() <= 0.55  # slight over-bound due to finite sample
        assert ratios.max() >= 0.25  # not vanishingly small

    def test_recovers_known_nonexpansive(self):
        # Permutation matrix: isometry, L=1
        rng = np.random.default_rng(0)

        def T(x):
            return x[::-1]

        ratios = lipschitz_pair_sampled(T, dim=20, n_pairs=1500, rng=rng)
        # Exact L=1 for any pair; sample max is 1 within fp tolerance
        assert abs(ratios.max() - 1.0) < 1e-10


class TestBootstrapUpperCI:
    def test_ci_contains_estimate(self):
        rng = np.random.default_rng(0)
        ratios = rng.uniform(0, 0.8, size=500)
        upper = bootstrap_upper_ci(ratios, confidence=0.95, rng=rng)
        assert upper >= ratios.max() - 1e-9

    def test_rejects_bad_confidence(self):
        ratios = np.array([0.1, 0.5, 0.9])
        with pytest.raises(ValueError, match="confidence"):
            bootstrap_upper_ci(ratios, confidence=0.0)
        with pytest.raises(ValueError, match="confidence"):
            bootstrap_upper_ci(ratios, confidence=1.0)


class TestCertifyLipschitz:
    def test_strict_contraction_verdict(self):
        T, _, _ = affine_contraction(dim=30, lipschitz=0.5, seed=1)
        rng = np.random.default_rng(0)
        cert = certify_lipschitz(T, dim=30, n_pairs=1500, rng=rng)
        assert cert.regime == Regime.STRICT_CONTRACTION
        assert cert.upper_ci <= 0.9

    def test_nonexpansive_verdict(self):
        rng = np.random.default_rng(0)

        def T(x):
            return x[::-1]  # isometry

        cert = certify_lipschitz(T, dim=20, n_pairs=1500, rng=rng)
        assert cert.regime == Regime.NONEXPANSIVE

    def test_unknown_verdict_on_blowup(self):
        rng = np.random.default_rng(0)

        def T(x):
            return 2.0 * x

        cert = certify_lipschitz(T, dim=10, n_pairs=600, rng=rng)
        assert cert.regime == Regime.UNKNOWN


class TestAveragedCoefficient:
    def test_half_averaged_identity_plus_isometry(self):
        # T = 0.5 I + 0.5 Q for Q orthogonal -> 0.5-averaged
        rng = np.random.default_rng(0)
        d = 20
        A = rng.standard_normal((d, d))
        Q, _ = np.linalg.qr(A)

        def T(x):
            return 0.5 * x + 0.5 * (Q @ x)

        alpha = averaged_coefficient(T, dim=d, n_pairs=800, rng=rng)
        assert 0.4 <= alpha <= 1.0

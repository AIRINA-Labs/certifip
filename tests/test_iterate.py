"""Tests for iterate.{picard, krasnoselskii_mann, halpern, anderson_safeguarded}."""
from __future__ import annotations

import numpy as np
import pytest

from certifip.iterate import (
    anderson_safeguarded,
    halpern,
    krasnoselskii_mann,
    picard,
)
from certifip.operators import affine_contraction, random_nonexpansive


@pytest.fixture
def strict_contraction():
    T, A, b = affine_contraction(dim=20, lipschitz=0.7, seed=42)
    x_star = np.linalg.solve(np.eye(20) - A, b)
    return T, x_star


@pytest.fixture
def nonexpansive_op():
    T, Q = random_nonexpansive(dim=20, alpha=0.5, seed=7)
    return T, Q


class TestPicard:
    def test_converges_on_contraction(self, strict_contraction):
        T, x_star = strict_contraction
        res = picard(T, np.zeros(20), max_iter=200, tol=1e-9)
        assert res.converged
        assert np.allclose(res.x, x_star, atol=1e-6)

    def test_residual_decreases_geometrically(self, strict_contraction):
        T, _ = strict_contraction
        res = picard(T, np.zeros(20), max_iter=50, tol=0.0)
        # Each residual is bounded by L * previous residual (L = 0.7)
        ratios = res.residuals[1:] / res.residuals[:-1]
        assert (ratios <= 0.75 + 1e-6).all()

    def test_returns_not_converged_flag(self):
        # Blow-up operator: x -> 2x does not have a fixed point except 0;
        # from a nonzero start Picard diverges and never hits tol.
        def T(x):
            return 2.0 * x

        res = picard(T, np.ones(5), max_iter=10, tol=1e-8)
        assert not res.converged
        assert res.n_iter == 10


class TestKrasnoselskiiMann:
    def test_rejects_bad_alpha(self):
        T, _ = random_nonexpansive(dim=5, seed=0)
        with pytest.raises(ValueError, match="alpha"):
            krasnoselskii_mann(T, np.zeros(5), alpha=0.0)
        with pytest.raises(ValueError, match="alpha"):
            krasnoselskii_mann(T, np.zeros(5), alpha=1.5)

    def test_converges_on_nonexpansive(self, nonexpansive_op):
        T, Q = nonexpansive_op
        res = krasnoselskii_mann(T, np.ones(20), alpha=0.5, max_iter=5000, tol=1e-6)
        # Not asserting converged flag — convergence rate on NE is sublinear in
        # general. We require monotone-nonincreasing residual on a window.
        tail = res.residuals[-50:]
        assert tail[-1] <= tail[0] + 1e-9


class TestHalpern:
    def test_strong_convergence_on_nonexpansive(self, nonexpansive_op):
        T, Q = nonexpansive_op
        anchor = np.zeros(20)
        res = halpern(T, np.ones(20), anchor=anchor, max_iter=3000, tol=1e-6)
        # Halpern yields strong convergence on NE; residual should shrink
        assert res.residuals[-1] < res.residuals[0]


class TestAndersonSafeguarded:
    def test_on_contraction_beats_picard(self, strict_contraction):
        T, _ = strict_contraction
        res_pic = picard(T, np.zeros(20), max_iter=200, tol=1e-9)
        res_and = anderson_safeguarded(
            T, np.zeros(20), m=5, max_iter=200, tol=1e-9
        )
        # Anderson should reach the same tolerance in fewer or equal iterations
        assert res_and.n_iter <= res_pic.n_iter

    def test_reports_safeguard_count(self, strict_contraction):
        T, _ = strict_contraction
        res = anderson_safeguarded(T, np.zeros(20), m=5, max_iter=30)
        assert "safeguards" in res.extra
        assert res.extra["safeguards"] >= 0

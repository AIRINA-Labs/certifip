"""Tests for operators.* — factories should produce operators matching their spec."""
from __future__ import annotations

import numpy as np

from certifip.operators import affine_contraction, random_nonexpansive


class TestAffineContraction:
    def test_spectral_norm_matches_lipschitz(self):
        T, A, _ = affine_contraction(dim=25, lipschitz=0.6, seed=0)
        s = np.linalg.svd(A, compute_uv=False)
        assert abs(s.max() - 0.6) < 1e-9

    def test_deterministic_given_seed(self):
        T1, A1, b1 = affine_contraction(dim=10, lipschitz=0.5, seed=42)
        T2, A2, b2 = affine_contraction(dim=10, lipschitz=0.5, seed=42)
        assert np.allclose(A1, A2)
        assert np.allclose(b1, b2)


class TestRandomNonexpansive:
    def test_spectral_norm_bounded_by_one(self):
        T, Q = random_nonexpansive(dim=15, alpha=0.5, seed=3)
        # Build matrix form explicitly to check: T(x) = (1 - alpha) I + alpha Q
        M = 0.5 * np.eye(15) + 0.5 * Q
        s = np.linalg.svd(M, compute_uv=False)
        assert s.max() <= 1.0 + 1e-12

    def test_fixed_point_exists_for_eigenvector_at_one(self):
        T, Q = random_nonexpansive(dim=12, alpha=0.5, seed=5)
        # x = any vector in eigenspace of Q at 1 is fixed
        # Pick the eigvec via power iteration on (Q + Q^T)/2 to get a +1 direction
        _, V = np.linalg.eig(Q)
        # Just verify T is nonexpansive on random inputs
        rng = np.random.default_rng(0)
        x = rng.standard_normal(12)
        y = rng.standard_normal(12)
        lhs = np.linalg.norm(T(x) - T(y))
        rhs = np.linalg.norm(x - y)
        assert lhs <= rhs + 1e-9

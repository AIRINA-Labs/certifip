"""Tests for the application adapters."""
from __future__ import annotations

import numpy as np
import pytest

from certifip.applications import deq, pnp, sinkhorn
from certifip.iterate import picard


class TestSinkhorn:
    def test_kernel_rejects_bad_epsilon(self):
        C = np.array([[0.0, 1.0], [1.0, 0.0]])
        with pytest.raises(ValueError, match="epsilon"):
            sinkhorn.kernel(C, epsilon=0.0)

    def test_hilbert_diameter_positive_on_nontrivial_cost(self):
        rng = np.random.default_rng(0)
        C = rng.uniform(0, 1, size=(5, 5))
        K = sinkhorn.kernel(C, epsilon=0.1)
        assert sinkhorn.hilbert_diameter(K) > 0.0

    def test_contraction_rate_in_unit_interval(self):
        rng = np.random.default_rng(0)
        C = rng.uniform(0, 1, size=(5, 5))
        K = sinkhorn.kernel(C, epsilon=0.1)
        rate = sinkhorn.contraction_rate(K)
        assert 0.0 <= rate < 1.0

    def test_sinkhorn_iterate_converges(self):
        rng = np.random.default_rng(0)
        n, m = 6, 5
        C = rng.uniform(0, 1, size=(n, m))
        a = np.ones(n) / n
        b = np.ones(m) / m
        K = sinkhorn.kernel(C, epsilon=0.1)
        T = sinkhorn.sinkhorn_step(K, a, b)
        res = picard(T, np.ones(n), max_iter=500, tol=1e-9)
        assert res.converged


class TestPnP:
    def test_soft_threshold_is_odd(self):
        x = np.array([-1.0, 0.0, 0.5, 2.0])
        assert np.allclose(pnp.soft_threshold(x, 0.3), [-0.7, 0.0, 0.2, 1.7])

    def test_pnp_admm_recovers_sparse_signal(self):
        rng = np.random.default_rng(0)
        n, p = 30, 40
        A = rng.standard_normal((n, p))
        x_true = np.zeros(p)
        x_true[[3, 11, 29]] = [1.0, -0.8, 0.5]
        y = A @ x_true + 0.01 * rng.standard_normal(n)
        x_hat, res = pnp.pnp_admm(
            A, y, denoiser=lambda z: pnp.soft_threshold(z, 0.05)
        )
        # Residual should decrease to reasonable precision
        assert res[-1] < res[0]
        # Recovered x should be in the right support ballpark (loose check)
        top3 = np.argsort(np.abs(x_hat))[-3:]
        assert set(top3.tolist()) == {3, 11, 29}


class TestDEQ:
    def test_fix_input_signature(self):
        def T(z, x):
            return 0.5 * z + x

        Tf = deq.fix_input(T, np.ones(3))
        assert np.allclose(Tf(np.zeros(3)), np.ones(3))

    def test_contractive_linear_deq_converges(self):
        T_two_arg = deq.contractive_linear_deq(d_z=32, d_x=8, lipschitz=0.9, seed=0)
        x = np.ones(8) * 0.1
        T = deq.fix_input(T_two_arg, x)
        res = picard(T, np.zeros(32), max_iter=300, tol=1e-6)
        assert res.converged

"""Tests for diagnose.*"""
from __future__ import annotations

import numpy as np

from certifip.diagnose import contraction_estimate, residual_log


class TestContractionEstimate:
    def test_matches_known_ratio(self):
        # Geometric sequence with ratio 0.3
        res = np.array([1.0, 0.3, 0.09, 0.027, 0.0081, 0.00243])
        est = contraction_estimate(res, window=4)
        assert abs(est.factor - 0.3) < 1e-6

    def test_handles_short_trajectory(self):
        res = np.array([1.0])
        est = contraction_estimate(res)
        assert np.isnan(est.factor)
        assert est.n_samples == 1


class TestResidualLog:
    def test_summary_fields(self):
        res = np.array([2.0, 1.0, 0.5, 0.25])
        log = residual_log(res)
        assert log["n_iter"] == 4
        assert log["first"] == 2.0
        assert log["final"] == 0.25
        assert log["min"] == 0.25
        assert abs(log["contraction_factor"] - 0.5) < 1e-6

    def test_empty_trajectory(self):
        log = residual_log(np.array([]))
        assert log["n_iter"] == 0

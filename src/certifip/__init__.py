"""certifip — certified fixed-point iteration for machine-learning models.

Public surface:
    certify.lipschitz_pair_sampled   — sample-based Lipschitz estimator with bootstrap CI
    certify.averaged_coefficient     — detect the averaged coefficient of a nonexpansive map
    iterate.picard                   — Picard iteration (for strict contractions)
    iterate.krasnoselskii_mann       — KM iteration (for nonexpansive)
    iterate.halpern                  — Halpern iteration (strong convergence for nonexpansive)
    iterate.anderson_safeguarded     — Type-II Anderson with Picard safeguard
    diagnose.residual_log            — residual trajectory recorder
    diagnose.contraction_estimate    — empirical contraction-factor estimator
    operators.affine_contraction     — deterministic affine contraction constructor
    operators.random_nonexpansive    — deterministic nonexpansive constructor
"""
from certifip import applications, certify, diagnose, iterate, operators

__all__ = ["applications", "certify", "diagnose", "iterate", "operators"]
__version__ = "0.1.0"

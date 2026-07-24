"""Synthetic validation suite verifying iprof accuracy and overhead (M2)."""

from .suite import (
    ValidationCheck,
    ValidationReport,
    evaluate_energy_agreement,
    evaluate_roofline_separation,
    evaluate_timing_accuracy,
    run_validation_suite,
    trapezoidal_integrate_watts,
)

__all__ = [
    "ValidationCheck",
    "ValidationReport",
    "evaluate_energy_agreement",
    "evaluate_roofline_separation",
    "evaluate_timing_accuracy",
    "run_validation_suite",
    "trapezoidal_integrate_watts",
]

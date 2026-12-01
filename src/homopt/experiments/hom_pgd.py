"""Hom-PGD experiment entrypoints.

This module is the public home for inequality-only Hom-PGD experiments.
Scripts should import benchmark entrypoints from here.
"""

from __future__ import annotations

from .adversarial.experiment import adversarial_attack_experiment
from .benchmarks.convex import convex_algorithm_comparison
from .benchmarks.hom_pgd_ablation import (
    convex_ineq_center_ablation,
    convex_ineq_smoothing_ablation,
    sos_polynomial_hompgd_bisection_ablation,
)
from .benchmarks.maxcut import maxcut_algorithm_comparison
from .benchmarks.polynomial import sos_polynomial_hompgd_benchmark
from .benchmarks.star import build_poly_star_toy_context, poly_star_benchmark, solve_poly_star_toy_reference

__all__ = [
    "adversarial_attack_experiment",
    "build_poly_star_toy_context",
    "convex_algorithm_comparison",
    "convex_ineq_center_ablation",
    "convex_ineq_smoothing_ablation",
    "maxcut_algorithm_comparison",
    "poly_star_benchmark",
    "solve_poly_star_toy_reference",
    "sos_polynomial_hompgd_benchmark",
    "sos_polynomial_hompgd_bisection_ablation",
]

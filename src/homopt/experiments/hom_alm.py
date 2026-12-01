"""Hom-ALM experiment entrypoints."""

from __future__ import annotations

from .benchmarks.convex import convex_algorithm_comparison
from .benchmarks.convex_eq_2d import CONVEX_EQ_2D_ALGORITHMS, TOY_PROBLEM_OVERRIDES, convex_eq_2d_benchmark
from .benchmarks.hom_alm_ablation import (
    convex_eq_center_ablation,
    convex_eq_smoothing_ablation,
    sos_polynomial_homalm_bisection_ablation,
)
from .benchmarks.polynomial import sos_polynomial_homalm_benchmark
from .benchmarks.stiefel import stiefel_algorithm_comparison
from .benchmarks.stiefel.compare import STIEFEL_PLOT_ALGORITHM_ORDER, STIEFEL_PLOT_LABELS

__all__ = [
    "CONVEX_EQ_2D_ALGORITHMS",
    "STIEFEL_PLOT_ALGORITHM_ORDER",
    "STIEFEL_PLOT_LABELS",
    "TOY_PROBLEM_OVERRIDES",
    "convex_eq_center_ablation",
    "convex_eq_smoothing_ablation",
    "convex_algorithm_comparison",
    "convex_eq_2d_benchmark",
    "sos_polynomial_homalm_benchmark",
    "sos_polynomial_homalm_bisection_ablation",
    "stiefel_algorithm_comparison",
]

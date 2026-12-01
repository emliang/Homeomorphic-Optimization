"""Hom-ALM semantic wrappers over the shared gauge-ablation framework."""

from __future__ import annotations

from .convex import convex_algorithm_comparison
from .gauge_ablation import (
    require_single_algorithm,
    run_bisection_ablation,
    run_center_ablation,
    run_smoothing_ablation,
    with_shared_convex_reference_cache,
)
from .polynomial import sos_polynomial_homalm_benchmark


_CONVEX_EQ_HOM_ALM_ALGORITHMS = {"Hom-ALM", "Prox-Hom-ALM"}
_SOS_POLYNOMIAL_HOM_ALM_ALGORITHMS = {"Hom-ALM", "Prox-Hom-ALM"}


def convex_eq_center_ablation(
    *,
    center_options,
    fixed_mapping,
    output_dir=None,
    **base_params,
):
    """Sweep ConvexEq gauge centers with one fixed Hom-ALM map setting.

    Equality constraints remain Hom-ALM dualized; the gauge map represents
    only the inequality set. The raw/smoothed map is held fixed explicitly so
    this experiment changes center construction only.
    """

    algorithm = require_single_algorithm(
        base_params,
        benchmark="convex_eq_center_ablation",
        supported_algorithms=_CONVEX_EQ_HOM_ALM_ALGORITHMS,
        default_algorithm="Prox-Hom-ALM",
    )
    base_params = with_shared_convex_reference_cache(base_params, output_dir)
    return run_center_ablation(
        ablation="convex_eq_center",
        summary_name="convex_eq_center_ablation",
        algorithm=algorithm,
        base_params=base_params,
        center_options=center_options,
        fixed_mapping=fixed_mapping,
        output_dir=output_dir,
        run_benchmark=convex_algorithm_comparison,
    )


def convex_eq_smoothing_ablation(
    *,
    fixed_center,
    smooth_options,
    output_dir=None,
    **base_params,
):
    """Sweep ConvexEq smoothing settings with one equality-compatible center fixed."""

    algorithm = require_single_algorithm(
        base_params,
        benchmark="convex_eq_smoothing_ablation",
        supported_algorithms=_CONVEX_EQ_HOM_ALM_ALGORITHMS,
        default_algorithm="Prox-Hom-ALM",
    )
    base_params = with_shared_convex_reference_cache(base_params, output_dir)
    return run_smoothing_ablation(
        ablation="convex_eq_smoothing",
        summary_name="convex_eq_smoothing_ablation",
        algorithm=algorithm,
        base_params=base_params,
        fixed_center=fixed_center,
        smooth_options=smooth_options,
        output_dir=output_dir,
        run_benchmark=convex_algorithm_comparison,
    )


def sos_polynomial_homalm_bisection_ablation(
    *,
    bisection_tolerances,
    output_dir=None,
    **base_params,
):
    """Sweep polynomial-gauge bisection accuracy with one fixed Hom-ALM variant."""

    algorithm = require_single_algorithm(
        base_params,
        benchmark="sos_polynomial_homalm_bisection_ablation",
        supported_algorithms=_SOS_POLYNOMIAL_HOM_ALM_ALGORITHMS,
        default_algorithm="Hom-ALM",
    )
    return run_bisection_ablation(
        ablation="sos_polynomial_homalm_bisection",
        summary_name="sos_polynomial_homalm_bisection_ablation",
        algorithm=algorithm,
        base_params=base_params,
        bisection_tolerances=bisection_tolerances,
        output_dir=output_dir,
        run_benchmark=sos_polynomial_homalm_benchmark,
    )


__all__ = [
    "convex_eq_center_ablation",
    "convex_eq_smoothing_ablation",
    "sos_polynomial_homalm_bisection_ablation",
]

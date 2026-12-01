"""Hom-PGD semantic wrappers over the shared gauge-ablation framework."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from .convex import convex_algorithm_comparison
from .gauge_ablation import (
    require_single_algorithm,
    run_bisection_ablation,
    run_center_ablation,
    run_smoothing_ablation,
    with_shared_convex_reference_cache,
)
from .polynomial import sos_polynomial_hompgd_benchmark


_HOM_PGD_ALGORITHMS = {"Hom-PGD"}


def _require_inequality_only_convex_semantics(
    base_params: Mapping,
    center_configs: Sequence[Mapping] | None,
) -> None:
    """Reject equality-bearing ConvexEq settings instead of silently ignoring them."""

    if str(base_params.get("problem_type", "socp")).lower() != "socp":
        raise ValueError("Convex inequality gauge ablations require problem_type='socp'.")
    if int(base_params.get("n_lin_eq", 0) or 0) != 0:
        raise ValueError("Convex inequality gauge ablations require n_lin_eq=0.")
    problem_config = base_params.get("problem_config")
    if isinstance(problem_config, Mapping) and any(key in problem_config for key in {"A_eq", "b_eq"}):
        raise ValueError("Convex inequality gauge ablations do not accept equality overrides.")

    default_origin_constraints = str(base_params.get("hom_origin_constraints", "ineq")).lower()
    raw_configs = list(center_configs or [])
    for index, center in enumerate(raw_configs):
        if not isinstance(center, Mapping):
            continue  # The shared option validator raises the canonical TypeError.
        origin_constraints = str(center.get("hom_origin_constraints", default_origin_constraints)).lower()
        if origin_constraints != "ineq":
            raise ValueError(
                "Convex inequality gauge ablations require every gauge center to use "
                f"inequality-only origin constraints; center configuration {index} has "
                f"hom_origin_constraints={origin_constraints!r}."
            )


def convex_ineq_center_ablation(
    *,
    center_options,
    fixed_mapping,
    output_dir=None,
    **base_params,
):
    """Sweep Hom-PGD gauge centers while holding one map setting fixed."""

    algorithm = require_single_algorithm(
        base_params,
        benchmark="convex_ineq_center_ablation",
        supported_algorithms=_HOM_PGD_ALGORITHMS,
        default_algorithm="Hom-PGD",
    )
    _require_inequality_only_convex_semantics(base_params, center_options)
    base_params = with_shared_convex_reference_cache(base_params, output_dir)
    return run_center_ablation(
        ablation="convex_ineq_center",
        summary_name="convex_ineq_center_ablation",
        algorithm=algorithm,
        base_params=base_params,
        center_options=center_options,
        fixed_mapping=fixed_mapping,
        output_dir=output_dir,
        run_benchmark=convex_algorithm_comparison,
    )


def convex_ineq_smoothing_ablation(
    *,
    fixed_center,
    smooth_options,
    output_dir=None,
    **base_params,
):
    """Sweep Hom-PGD map smoothing while holding one inequality center fixed."""

    algorithm = require_single_algorithm(
        base_params,
        benchmark="convex_ineq_smoothing_ablation",
        supported_algorithms=_HOM_PGD_ALGORITHMS,
        default_algorithm="Hom-PGD",
    )
    _require_inequality_only_convex_semantics(base_params, [fixed_center])
    base_params = with_shared_convex_reference_cache(base_params, output_dir)
    return run_smoothing_ablation(
        ablation="convex_ineq_smoothing",
        summary_name="convex_ineq_smoothing_ablation",
        algorithm=algorithm,
        base_params=base_params,
        fixed_center=fixed_center,
        smooth_options=smooth_options,
        output_dir=output_dir,
        run_benchmark=convex_algorithm_comparison,
    )


def sos_polynomial_hompgd_bisection_ablation(
    *,
    bisection_tolerances,
    output_dir=None,
    **base_params,
):
    """Sweep SOS-polynomial gauge bisection accuracy for Hom-PGD."""

    algorithm = require_single_algorithm(
        base_params,
        benchmark="sos_polynomial_hompgd_bisection_ablation",
        supported_algorithms=_HOM_PGD_ALGORITHMS,
        default_algorithm="Hom-PGD",
    )
    return run_bisection_ablation(
        ablation="sos_polynomial_hompgd_bisection",
        summary_name="sos_polynomial_hompgd_bisection_ablation",
        algorithm=algorithm,
        base_params=base_params,
        bisection_tolerances=bisection_tolerances,
        output_dir=output_dir,
        run_benchmark=sos_polynomial_hompgd_benchmark,
    )


__all__ = [
    "convex_ineq_center_ablation",
    "convex_ineq_smoothing_ablation",
    "sos_polynomial_hompgd_bisection_ablation",
]

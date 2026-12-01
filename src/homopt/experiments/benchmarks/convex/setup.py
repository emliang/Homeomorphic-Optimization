"""Method configuration and geometry setup for convex comparisons."""

from __future__ import annotations

import numpy as np
from homopt.experiments.common.config import (
    ALM_CVXPY_ALGORITHMS,
    ALM_CVXPY_CONFIG_KEYS,
    ALM_CVXPY_ONLY_CONFIG_KEYS,
    ALM_FAMILY_ALGORITHMS,
    ALM_ITERATIVE_ALGORITHMS,
    LINEARIZED_ALM_OUTER_CONFIG_KEYS,
    align_outer_iterations_with_max_iterations,
    apply_config_groups,
    enforce_alm_outer_iteration_budget,
    merged,
    normalize_alm_common_config_groups,
)
from homopt.experiments.method_specs import (
    EQ_CVXPY_BASELINE_SPECS,
    build_convex_penalty_method_kwargs,
    build_eq_cvxpy_baseline_params,
    build_first_order_method_params,
    build_iterative_alm_family_params,
    build_linearized_alm_method_params,
)
from homopt.experiments.common.convex_reference import build_convex_hom_map_from_config
from homopt.optim.registry import requires_hom_map


def _default_convex_algorithms(problem_type):
    if problem_type == "socp_eq":
        return [
            "Penalty",
            "Prox-Penalty",
            "ALM",
            "Prox-ALM",
            *EQ_CVXPY_BASELINE_SPECS,
            "Hom-ALM",
            "Prox-Hom-ALM",
        ]
    return ["PGD", "FW", "RD", "Hom-PGD"]


_CONVEX_MAPPING_CONFIG_SCHEMA = "convex_method_owned_mapping_v3"

_CONVEX_FIRST_ORDER_ALGORITHMS = frozenset({"PGD", "FW", "RD", "Hom-PGD"})
_CONVEX_SUPPORTED_ALGORITHMS = frozenset(
    {
        *_CONVEX_FIRST_ORDER_ALGORITHMS,
        *ALM_FAMILY_ALGORITHMS,
    }
)

# These controls configure the first-order optimizers.  ALM schedules have
# explicit owners in ``outer_common`` and ``inner_solver_common``.  Keeping
# this set in one place lets both validation and run identity use the same
# scientific meaning.
_FIRST_ORDER_ONLY_COMMON_CONFIG_KEYS = frozenset(
    {
        "learning_rate",
        "stepsize_rule",
        "lr_decay",
        "min_lr",
        "opt",
        "momentum",
        "acceleration_method",
        "acceleration_space",
    }
)

# ALM schedules deliberately have their own owner.  ``common_config`` controls
# first-order methods only; runnable script configs state both ALM loop
# schedules explicitly in ``outer_common`` and ``inner_solver_common``.
_DEFAULT_CONVEX_ALM_OUTER_COMMON = {
    "learning_rate": 1e-2,
    "outer_stepsize_rule": "adaptive",
    "outer_lr_decay": 0.999,
    "min_lr": 1e-6,
}
_DEFAULT_CONVEX_ALM_INNER_COMMON = {
    "inner_lr_decay": 0.999,
    "inner_min_lr": 1e-6,
}


def _convex_mapping_defaults(*, convergence_threshold):
    """Return the fully resolved GaugeMap defaults for one Convex method."""

    return {
        "hom_p_norm": 2,
        "smooth": False,
        "hom_map_smooth_scope": "all",
        "hom_map_smooth_tie_tol": 1e-7,
        "hom_map_smooth_temperature": 1e-4,
        # Preserve the historical Convex behavior while making the effective
        # map tolerance explicit in every active method record.
        "general_bisection_epsilon": convergence_threshold,
        "general_bisection_max_iterations": 60,
    }


def _build_method_hom_map(problem, reference, mapping_config, *, runtime_device, runtime_dtype):
    """Build an isolated map for exactly one map-dependent Convex method."""

    return build_convex_hom_map_from_config(
        problem,
        runtime_device=runtime_device,
        runtime_dtype=runtime_dtype,
        x_origin=reference["x_origin"],
        mapping_config=mapping_config,
    )


def _active_algorithm_config(params, algorithm):
    """Materialize the exact route that produced one active Convex record."""

    config = {"optimizer": dict(params[algorithm])}
    if requires_hom_map(algorithm):
        config["mapping"] = dict(params["mapping_config"][algorithm])
    return config


def _shared_identity_common_config(common):
    """Keep only base-experiment controls shared across method subsets."""

    method_owned_controls = {
        "verbose",
        "verbose_interval",
        "visualize",
        "initial_point_mode",
        *_FIRST_ORDER_ONLY_COMMON_CONFIG_KEYS,
    }
    return {
        key: value
        for key, value in dict(common).items()
        if key not in method_owned_controls
    }


def _reject_inert_first_order_common_config(common_config, *, algorithms):
    """Reject explicit first-order schedules when no selected method uses them."""

    if _CONVEX_FIRST_ORDER_ALGORITHMS.intersection(algorithms):
        return
    inert = sorted(set(common_config).intersection(_FIRST_ORDER_ONLY_COMMON_CONFIG_KEYS))
    if inert:
        raise ValueError(
            f"common_config contains first-order-only controls {inert}, but no first-order "
            "algorithm is selected. Use outer_common/inner_solver_common for shared ALM "
            "schedules or algorithm_config for a selected-method override."
        )


def _materialize_selected_convex_algorithm_params(
    *,
    algorithms,
    common,
    prob,
    problem_config,
    algorithm_config,
    mapping_config,
    outer_common,
    inner_solver_common,
    is_eq,
):
    """Resolve effective configs once, and only for selected algorithms."""

    selected_algorithms = list(algorithms)
    selected_algorithm_set = set(selected_algorithms)
    unsupported = sorted(selected_algorithm_set - _CONVEX_SUPPORTED_ALGORITHMS)
    if unsupported:
        raise ValueError(f"Unsupported Convex algorithms: {unsupported}")

    unknown_config_algorithms = sorted(
        set(dict(algorithm_config or {})) - _CONVEX_SUPPORTED_ALGORITHMS
    )
    if unknown_config_algorithms:
        raise ValueError(f"Unknown algorithm_config entries: {unknown_config_algorithms}")
    selected_algorithm_config = {
        name: config
        for name, config in dict(algorithm_config or {}).items()
        if name in selected_algorithm_set
    }

    effective_max_iterations = int(common["max_iterations"])
    requested_outer_common = align_outer_iterations_with_max_iterations(
        outer_common,
        max_iterations=effective_max_iterations,
    )
    normalized_outer_common, normalized_inner_solver_common = normalize_alm_common_config_groups(
        outer_common=requested_outer_common,
        inner_solver_common=inner_solver_common,
    )
    effective_outer_common = merged(_DEFAULT_CONVEX_ALM_OUTER_COMMON, normalized_outer_common)
    effective_inner_solver_common = merged(
        _DEFAULT_CONVEX_ALM_INNER_COMMON,
        normalized_inner_solver_common,
    )

    # ALM factories consume shared budgets/stopping controls from ``common``
    # and their schedules from the two ALM-owned groups.  First-order schedule
    # defaults must not silently become ALM settings.
    alm_factory_common = {
        key: value
        for key, value in common.items()
        if key not in _FIRST_ORDER_ONLY_COMMON_CONFIG_KEYS
    }
    alm_factory_common = merged(alm_factory_common, effective_outer_common)
    alm_factory_common = merged(alm_factory_common, effective_inner_solver_common)
    iterative_shared_overrides = {
        key: value
        for key, value in effective_outer_common.items()
        if key not in ALM_CVXPY_ONLY_CONFIG_KEYS
    }
    iterative_shared_overrides = merged(
        iterative_shared_overrides,
        effective_inner_solver_common,
    )
    linearized_outer_overrides = {
        key: value
        for key, value in effective_outer_common.items()
        if key in LINEARIZED_ALM_OUTER_CONFIG_KEYS
    }
    cvxpy_outer_overrides = {
        key: value
        for key, value in effective_outer_common.items()
        if key in ALM_CVXPY_CONFIG_KEYS
    }

    active_mapping_config = {
        name: dict(mapping_config[name])
        for name in selected_algorithms
        if requires_hom_map(name)
    }
    method_params = build_first_order_method_params(
        common,
        projection_outer_iterations=10,
        projection_inner_iterations=100,
        linearization_outer_iterations=10,
        linearization_inner_iterations=100,
        algorithms=selected_algorithms,
    )
    if selected_algorithm_set.intersection(ALM_ITERATIVE_ALGORITHMS):
        method_params.update(
            build_iterative_alm_family_params(
                alm_factory_common,
                x_space_kwargs=build_convex_penalty_method_kwargs(
                    alm_factory_common,
                    outer_iterations=effective_max_iterations,
                    dual_learning_rate=1e-1 if is_eq else 5e-3,
                    proximal_space="x",
                ),
                hom_space_kwargs=build_convex_penalty_method_kwargs(
                    alm_factory_common,
                    outer_iterations=effective_max_iterations,
                    dual_learning_rate=1e-1,
                    proximal_space="z",
                ),
                shared_overrides=iterative_shared_overrides,
                algorithms=selected_algorithms,
            )
        )
    if "Linearized-ALM" in selected_algorithm_set:
        method_params["Linearized-ALM"] = merged(
            build_linearized_alm_method_params(
                alm_factory_common,
                outer_iterations=effective_max_iterations,
                dual_learning_rate=1e-1 if is_eq else 5e-3,
            ),
            linearized_outer_overrides,
        )
    if selected_algorithm_set.intersection(ALM_CVXPY_ALGORITHMS):
        method_params.update(
            {
                name: merged(config, cvxpy_outer_overrides)
                for name, config in build_eq_cvxpy_baseline_params(
                    alm_factory_common,
                    outer_iterations=effective_max_iterations,
                    algorithms=selected_algorithms,
                ).items()
            }
        )

    params = {
        "prob": dict(prob),
        "common": dict(common),
        "mapping_config": active_mapping_config,
        **method_params,
    }
    # Per-method overrides are the final and only post-factory merge.
    params = apply_config_groups(
        params,
        problem_config=problem_config,
        algorithm_config=selected_algorithm_config,
    )
    return enforce_alm_outer_iteration_budget(
        params,
        max_iterations=effective_max_iterations,
    )


def _resolve_single_problem_initial_point(problem, reference, mode, *, seed):
    """Return the explicit shared initial point for single-problem comparisons."""

    normalized = str(mode or "gauge_center").lower()
    if normalized == "gauge_center":
        return reference["x_origin"]
    if normalized == "random":
        rng = np.random.default_rng(seed)
        return rng.standard_normal((1, int(problem.nvar)))
    raise ValueError(f"Unsupported initial_point_mode: {mode}")

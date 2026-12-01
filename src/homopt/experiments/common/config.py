"""Shared experiment configuration normalization helpers."""

from __future__ import annotations

import copy


# Gauge-map construction belongs to the methods that actually consume a map,
# rather than to the shared primal-optimizer configuration.  These names are
# intentionally kept separate from ``ALM_FAMILY_ALGORITHMS`` below: ``RD`` is
# map-dependent but not an ALM method, while several ALM variants are x-space.
HOM_MAPPING_ALGORITHMS = frozenset({"Hom-PGD", "RD", "Hom-ALM", "Prox-Hom-ALM"})
HOM_MAPPING_CONFIG_KEYS = frozenset(
    {
        "hom_p_norm",
        "smooth",
        "hom_map_smooth_scope",
        "hom_map_smooth_tie_tol",
        "hom_map_smooth_temperature",
        "general_bisection_epsilon",
        "general_bisection_max_iterations",
    }
)


def merged(base, overrides=None):
    if base is None:
        payload = {}
    elif isinstance(base, dict):
        payload = copy.deepcopy(base)
    else:
        payload = dict(base)
    if overrides:
        payload.update(copy.deepcopy(dict(overrides)))
    return payload


def deep_merged(base, overrides=None):
    payload = copy.deepcopy(base) if isinstance(base, dict) else ({} if base is None else dict(base))
    for key, value in dict(overrides or {}).items():
        if isinstance(value, dict) and isinstance(payload.get(key), dict):
            payload[key] = deep_merged(payload[key], value)
        else:
            payload[key] = copy.deepcopy(value)
    return payload


def resolve_method_owned_mapping_config_groups(
    *,
    algorithms,
    common_config=None,
    algorithm_config=None,
    mapping_config=None,
    defaults=None,
    mapping_algorithms=HOM_MAPPING_ALGORITHMS,
    allowed_mapping_keys=HOM_MAPPING_CONFIG_KEYS,
    recognized_mapping_algorithms=HOM_MAPPING_ALGORITHMS,
    family_name=None,
):
    """Resolve canonical, method-owned map settings for one benchmark family.

    Each benchmark supplies the map-dependent algorithms it can construct and
    the exact controls its map consumes.  The resolver owns the common schema
    rules: no map controls in optimizer groups, no no-op controls, complete
    per-method records, and materialized defaults.

    The returned mapping has three explicit fields:

    ``common_config``
        Shared optimizer controls.  Map controls here are rejected rather than
        copied to every selected method.
    ``algorithm_config``
        Per-optimizer controls.  Map controls here are likewise rejected.
    ``mapping_config``
        Fully resolved map settings, keyed by map-dependent method.

    ``recognized_mapping_algorithms`` is the global set used to distinguish a
    selected x-space algorithm from a selected map-dependent algorithm which
    this benchmark cannot construct.
    """

    mapping_algorithms = frozenset(mapping_algorithms or ())
    allowed_mapping_keys = frozenset(allowed_mapping_keys or ())
    recognized_mapping_algorithms = frozenset(recognized_mapping_algorithms or ())
    family_label = "mapping" if family_name is None else str(family_name)
    family_prefix = "" if family_name is None else f"{family_label} "
    if not mapping_algorithms.issubset(recognized_mapping_algorithms):
        raise ValueError("mapping_algorithms must be a subset of recognized_mapping_algorithms.")

    if mapping_config is not None and not isinstance(mapping_config, dict):
        raise TypeError("mapping_config must be a mapping keyed by algorithm name.")

    active_algorithms = list(algorithms or ())
    normalized_common = deep_merged(None, common_config)
    normalized_algorithm = deep_merged(None, algorithm_config)
    normalized_mapping = deep_merged(None, mapping_config)
    default_mapping = deep_merged(None, defaults)

    unsupported_selected_maps = sorted(
        name
        for name in active_algorithms
        if name in recognized_mapping_algorithms and name not in mapping_algorithms
    )
    if unsupported_selected_maps:
        raise ValueError(
            f"{family_label} does not provide map construction for {unsupported_selected_maps}; "
            f"supported map-dependent methods are {sorted(mapping_algorithms)!r}."
        )

    unknown_mapping_algorithms = sorted(set(normalized_mapping) - mapping_algorithms)
    if unknown_mapping_algorithms:
        raise ValueError(
            f"{family_label} mapping_config is only valid for map-dependent algorithms "
            f"{sorted(mapping_algorithms)!r}; got {unknown_mapping_algorithms!r}."
        )
    for name, config in normalized_mapping.items():
        if not isinstance(config, dict):
            raise TypeError(f"mapping_config for {name} must be a mapping.")
        unsupported = sorted(set(config) - allowed_mapping_keys)
        if unsupported:
            raise ValueError(f"Unsupported {family_label} mapping_config keys for {name}: {unsupported}.")

    unsupported_mapping_controls = HOM_MAPPING_CONFIG_KEYS - allowed_mapping_keys
    misplaced_unsupported_common = sorted(set(normalized_common) & unsupported_mapping_controls)
    if misplaced_unsupported_common:
        raise ValueError(
            f"{family_label} does not support map-only controls {misplaced_unsupported_common}. "
            f"Use only mapping_config keys {sorted(allowed_mapping_keys)!r}."
        )
    for name, config in normalized_algorithm.items():
        if not isinstance(config, dict):
            continue
        misplaced_unsupported = sorted(set(config) & unsupported_mapping_controls)
        if misplaced_unsupported:
            raise ValueError(
                f"algorithm_config for {name} contains {family_label}-unsupported map controls "
                f"{misplaced_unsupported}."
            )
    misplaced_common = sorted(set(normalized_common) & allowed_mapping_keys)
    if misplaced_common:
        raise ValueError(
            f"common_config contains {family_prefix}map-only controls "
            f"{misplaced_common}. Move them to mapping_config[method]."
        )
    for name, config in normalized_algorithm.items():
        if not isinstance(config, dict):
            continue
        misplaced = sorted(set(config) & allowed_mapping_keys)
        if misplaced:
            raise ValueError(
                f"algorithm_config for {name} contains {family_prefix}map-only controls {misplaced}. "
                "Move them to mapping_config[method]."
            )

    selected_mapping_algorithms = [
        name for name in active_algorithms if name in mapping_algorithms
    ]
    if normalized_mapping:
        missing = [name for name in selected_mapping_algorithms if name not in normalized_mapping]
        if missing:
            raise ValueError(
                "mapping_config must provide one entry for every selected map-dependent algorithm; "
                f"missing {missing!r}."
            )
        resolved_mapping = {
            name: deep_merged(default_mapping, config)
            for name, config in normalized_mapping.items()
        }
    else:
        resolved_mapping = {
            name: deep_merged(default_mapping)
            for name in selected_mapping_algorithms
        }

    return {
        "common_config": normalized_common,
        "algorithm_config": normalized_algorithm,
        "mapping_config": resolved_mapping,
    }


def resolve_hom_mapping_config_groups(
    *,
    algorithms,
    common_config=None,
    algorithm_config=None,
    mapping_config=None,
    defaults=None,
    extra_mapping_config_keys=(),
):
    """Resolve canonical GaugeMap settings for full GaugeMap benchmark families."""

    return resolve_method_owned_mapping_config_groups(
        algorithms=algorithms,
        common_config=common_config,
        algorithm_config=algorithm_config,
        mapping_config=mapping_config,
        defaults=defaults,
        allowed_mapping_keys=HOM_MAPPING_CONFIG_KEYS | frozenset(extra_mapping_config_keys or ()),
    )


def _reject_config_keys(config, *, keys, context, message):
    invalid = sorted(set(keys).intersection(config))
    if not invalid:
        return
    raise ValueError(f"Unsupported {context} keys: {invalid}. {message}")


def normalize_inner_solver_common_config(inner_solver_common):
    """Keep inner-solver controls from overwriting outer ALM controls."""

    if not inner_solver_common:
        return inner_solver_common
    config = copy.deepcopy(inner_solver_common)
    _reject_config_keys(
        config,
        keys=("learning_rate", "lr_decay", "stepsize_rule"),
        context="inner_solver_common",
        message="Use inner_learning_rate, inner_lr_decay, and inner_stepsize_rule.",
    )
    return config


def normalize_outer_common_config(outer_common, *, context="outer_common"):
    """Normalize shared ALM outer-loop controls before algorithm-level merges."""

    if not outer_common:
        return outer_common
    config = copy.deepcopy(outer_common)
    _reject_config_keys(
        config,
        keys=(
            "lr_decay",
            "stepsize_rule",
            "outer_learning_rate",
        ),
        context=context,
        message=(
            "Use learning_rate, outer_lr_decay, outer_stepsize_rule, and min_lr for the ALM outer loop. "
            "Use algorithm_config with those same canonical keys for per-algorithm overrides."
        ),
    )
    return config


ALM_ITERATIVE_ALGORITHMS = ("Penalty", "Prox-Penalty", "ALM", "Prox-ALM", "Hom-ALM", "Prox-Hom-ALM")
ALM_LINEARIZED_ALGORITHMS = ("Linearized-ALM",)
ALM_CVXPY_ALGORITHMS = ("Penalty-EQ", "Prox-Penalty-EQ", "ALM-EQ", "Prox-ALM-EQ")
ALM_FAMILY_ALGORITHMS = (*ALM_ITERATIVE_ALGORITHMS, *ALM_LINEARIZED_ALGORITHMS, *ALM_CVXPY_ALGORITHMS)
ALM_CVXPY_CONFIG_KEYS = {
    "max_running_time",
    "outer_iterations",
    "convergence_threshold",
    "dual_learning_rate",
    "penalty_coef",
    "penalty_growth",
    "proximal_coef",
    "max_penalty",
    "max_dual",
    "use_lagrangian",
    "use_penalty",
    "use_proximal",
    "return_best_violation",
    "check_outer_objective_change",
    "outer_objective_change_threshold",
    "min_outer_iterations",
    "solver_options",
    "subproblem_time_limit_sec",
    "solver_verbose",
}

# These controls are meaningful only for the exact-subproblem equality
# baselines.  ``outer_common`` may contain the union of method-family controls,
# but direct iterative overrides must not accept and then discard them.
ALM_CVXPY_ONLY_CONFIG_KEYS = {
    "check_outer_objective_change",
    "outer_objective_change_threshold",
    "min_outer_iterations",
    "solver_options",
    "subproblem_time_limit_sec",
    "solver_verbose",
}

# ``Linearized-ALM`` has one proximal primal update by construction.  These
# keys configure the existing multi-step ALM inner solver and would otherwise
# look accepted while having no effect.
LINEARIZED_ALM_INNER_CONFIG_KEYS = {
    "inner_iterations",
    "inner_learning_rate",
    "inner_lr_decay",
    "inner_min_lr",
    "inner_stepsize_rule",
    "inner_solver",
    "inner_stopping_rule",
    "inner_iterations_min",
    "inner_iterations_max",
    "inner_tol_factor",
    "inner_tol_min",
    "inner_proximal_update_iterations",
    "inner_proximal_coef",
    "inner_proximal_space",
    "inner_restart",
}
LINEARIZED_ALM_UNSUPPORTED_CONFIG_KEYS = {
    *LINEARIZED_ALM_INNER_CONFIG_KEYS,
    "acceleration_method",
    "acceleration_space",
    "momentum",
    "opt",
    "proximal_coef",
    "proximal_space",
    "lagrangian_gradient",
    "check_first_order_lagrangian_gap",
    "first_order_lagrangian_gap_threshold",
}
LINEARIZED_ALM_OUTER_CONFIG_KEYS = {
    "outer_iterations",
    "max_running_time",
    "convergence_threshold",
    "dual_learning_rate",
    "penalty_coef",
    "penalty_growth",
    "max_penalty",
    "max_dual",
    "use_lagrangian",
    "use_penalty",
    "use_proximal",
    "return_best_violation",
}


def _outer_common_for_alm_algorithm(algorithm_name, outer_common):
    """Route shared outer controls to the ALM variants that support them.

    ``outer_common`` deliberately covers the union of method-family controls.
    Gradient-inner-loop controls such as
    ``first_order_lagrangian_gap_threshold`` remain available to iterative
    methods but must not leak into the CVXPY-backed ``*-EQ`` or one-step
    ``Linearized-ALM`` variants.  Direct per-algorithm overrides are validated
    separately by :func:`normalize_alm_algorithm_config`; only shared controls
    that are inapplicable to a method are filtered here.
    """

    if algorithm_name in ALM_LINEARIZED_ALGORITHMS:
        return {
            key: copy.deepcopy(value)
            for key, value in outer_common.items()
            if key in LINEARIZED_ALM_OUTER_CONFIG_KEYS
        }
    if algorithm_name in ALM_ITERATIVE_ALGORITHMS:
        return {
            key: copy.deepcopy(value)
            for key, value in outer_common.items()
            if key not in ALM_CVXPY_ONLY_CONFIG_KEYS
        }
    if algorithm_name in ALM_CVXPY_ALGORITHMS:
        return {
            key: copy.deepcopy(value)
            for key, value in outer_common.items()
            if key in ALM_CVXPY_CONFIG_KEYS
        }
    return copy.deepcopy(outer_common)


def _normalize_alm_public_algorithm_config(config, *, context):
    normalized = copy.deepcopy(config)
    _reject_config_keys(
        normalized,
        keys=("outer_learning_rate", "lr_decay", "stepsize_rule"),
        context=context,
        message="Use learning_rate, outer_lr_decay, and outer_stepsize_rule for ALM outer-loop overrides.",
    )
    return normalized


def normalize_alm_algorithm_config(algorithm_name, config, *, outer_config_normalized=False):
    """Normalize ALM-family per-algorithm config before merging."""

    if not config:
        return config
    normalized_outer = copy.deepcopy(config) if outer_config_normalized else None
    if algorithm_name in ALM_ITERATIVE_ALGORITHMS:
        normalized = normalized_outer or _normalize_alm_public_algorithm_config(
            config,
            context=f"{algorithm_name} config",
        )
        if not outer_config_normalized:
            unsupported = sorted(set(normalized).intersection(ALM_CVXPY_ONLY_CONFIG_KEYS))
            if unsupported:
                raise ValueError(
                    f"Unsupported {algorithm_name} config keys: {unsupported}. "
                    "These controls apply only to the CVXPY-backed *-EQ baselines."
                )
        return normalized
    if algorithm_name in ALM_LINEARIZED_ALGORITHMS:
        normalized = normalized_outer or _normalize_alm_public_algorithm_config(
            config,
            context=f"{algorithm_name} config",
        )
        if not outer_config_normalized:
            unsupported = sorted(
                set(normalized).intersection(ALM_CVXPY_ONLY_CONFIG_KEYS | LINEARIZED_ALM_UNSUPPORTED_CONFIG_KEYS)
            )
            if unsupported:
                raise ValueError(
                    f"Unsupported {algorithm_name} config keys: {unsupported}. "
                    "Linearized-ALM takes exactly one proximal primal step and does not use the "
                    "CVXPY-only or inner-solver controls."
                )
        return normalized
    if algorithm_name in ALM_CVXPY_ALGORITHMS:
        normalized = normalized_outer or _normalize_alm_public_algorithm_config(
            config,
            context=f"{algorithm_name} config",
        )
        unknown_keys = sorted(set(normalized) - ALM_CVXPY_CONFIG_KEYS)
        if unknown_keys:
            raise ValueError(f"Unsupported {algorithm_name} config keys: {unknown_keys}")
        return {
            key: value
            for key, value in normalized.items()
            if key in ALM_CVXPY_CONFIG_KEYS
        }
    return config


def merge_alm_outer_common(params, outer_common):
    """Apply shared outer-loop controls to every active ALM-family config."""

    if not outer_common:
        return params
    normalized_outer = normalize_outer_common_config(outer_common)
    for name in ALM_FAMILY_ALGORITHMS:
        if name in params and isinstance(params[name], dict):
            supported_outer = _outer_common_for_alm_algorithm(name, normalized_outer)
            params[name] = merged(
                params[name],
                normalize_alm_algorithm_config(name, supported_outer, outer_config_normalized=True),
            )
    return params


def merge_alm_inner_solver_common(params, inner_solver_common):
    """Apply gradient-inner-loop controls only to iterative ALM variants."""

    if not inner_solver_common:
        return params
    normalized_inner = normalize_inner_solver_common_config(inner_solver_common)
    for name in ALM_ITERATIVE_ALGORITHMS:
        if name in params and isinstance(params[name], dict):
            params[name] = merged(params[name], normalized_inner)
    return params


def apply_alm_common_configs(params, *, outer_common=None, inner_solver_common=None):
    """Apply shared ALM outer and inner config in the canonical order."""

    params = merge_alm_outer_common(params, outer_common)
    return merge_alm_inner_solver_common(params, inner_solver_common)


def normalize_alm_common_config_groups(*, outer_common=None, inner_solver_common=None):
    """Normalize ALM outer/inner shared config groups at one call site."""

    return (
        normalize_outer_common_config(outer_common),
        normalize_inner_solver_common_config(inner_solver_common),
    )


def reject_iteration_budget_keys(config, *, context):
    invalid = sorted({"outer_iterations", "max_iterations"}.intersection(dict(config or {})))
    if invalid:
        raise ValueError(
            f"{context} must not set {invalid}. "
            "Use common max_iterations as the shared outer-loop budget."
        )


def reject_algorithm_iteration_budget_keys(config_group, *, context):
    for name, config in dict(config_group or {}).items():
        if name not in ALM_FAMILY_ALGORITHMS or not isinstance(config, dict):
            continue
        invalid = sorted({"outer_iterations", "max_iterations"}.intersection(config))
        if invalid:
            raise ValueError(
                f"{context} for {name} must not set {invalid}. "
                "Use common max_iterations as the shared outer-loop budget."
            )


def align_outer_iterations_with_max_iterations(
    outer_common=None,
    *,
    max_iterations=None,
    context="outer_common",
):
    """Use max_iterations as the canonical outer-loop budget for ALM methods."""

    reject_iteration_budget_keys(outer_common, context=context)
    config = copy.deepcopy(outer_common) if outer_common else {}
    if max_iterations is None:
        return config
    max_iter = int(max_iterations)
    config["outer_iterations"] = max_iter
    return config


def enforce_alm_outer_iteration_budget(params, *, max_iterations, context="algorithm_config"):
    """Reject ALM-family configs whose outer loop budget diverges from max_iterations."""

    max_iter = int(max_iterations)
    for name in ALM_FAMILY_ALGORITHMS:
        config = params.get(name)
        if not isinstance(config, dict):
            continue
        if "max_iterations" in config:
            raise ValueError(
                f"{context} for {name} must not set max_iterations. "
                "Use common max_iterations as the shared outer-loop budget."
            )
        if "outer_iterations" not in config:
            continue
        if "outer_iterations" in config and int(config["outer_iterations"]) != max_iter:
            raise ValueError(
                f"Conflicting {context} parameters for {name}: "
                f"max_iterations={max_iter!r} and outer_iterations={config['outer_iterations']!r}. "
                "Use common max_iterations as the shared outer-loop budget."
            )
    return params


def apply_config_groups(
    params,
    common_config=None,
    problem_config=None,
    algorithm_config=None,
):
    """Apply common/problem/algorithm config groups once at the final merge boundary."""

    common_config = normalize_single_common_config(
        common_config=common_config,
    )
    problem_config = normalize_single_problem_config(
        problem_config=problem_config,
    )
    algorithm_config = normalize_algorithm_config_group(
        algorithm_config=algorithm_config,
    )
    if "common" in params:
        params["common"] = merged(params["common"], common_config)
    if common_config:
        for key, value in list(params.items()):
            if isinstance(value, dict) and "opt_type" in value:
                # Common controls can be shared across methods, but exact
                # equality baselines accept only their explicit solver contract.
                shared = common_config
                if key in ALM_CVXPY_ALGORITHMS:
                    shared = {
                        name: setting
                        for name, setting in common_config.items()
                        if name in ALM_CVXPY_CONFIG_KEYS
                    }
                elif key in ALM_LINEARIZED_ALGORITHMS:
                    shared = {
                        name: setting
                        for name, setting in common_config.items()
                        if name not in LINEARIZED_ALM_UNSUPPORTED_CONFIG_KEYS
                    }
                params[key] = merged(value, normalize_alm_algorithm_config(key, shared))
    if "prob" in params:
        params["prob"] = merged(params["prob"], problem_config)
    if algorithm_config:
        unknown_algorithms = sorted(name for name in algorithm_config if name not in params)
        if unknown_algorithms:
            raise ValueError(f"Unknown algorithm_config entries: {unknown_algorithms}")
        for name, config in algorithm_config.items():
            if name in params and isinstance(params[name], dict):
                # PGD/FW expose nested projection/oracle subproblem controls.
                # Preserve the canonical subproblem defaults when applying a
                # public iteration override instead of replacing that nested
                # configuration wholesale.
                params[name] = deep_merged(params[name], normalize_alm_algorithm_config(name, config))
    return params


def normalize_single_common_config(
    *,
    common=None,
    common_config=None,
):
    payload = merged(common, common_config)
    _reject_config_keys(
        payload,
        keys=("outer_learning_rate", "outer_lr_decay", "outer_stepsize_rule"),
        context="common_config",
        message=(
            "common_config owns first-order schedules only. "
            "Set ALM outer controls in outer_common and inner controls in inner_solver_common."
        ),
    )
    return payload


def normalize_single_problem_config(
    *,
    problem_config=None,
):
    return merged(None, problem_config)


def normalize_single_algorithm_config(
    *,
    algorithm_config=None,
):
    normalized = deep_merged(None, algorithm_config)
    for name, config in list(normalized.items()):
        if not isinstance(config, dict):
            continue
        reject_iteration_budget_keys(config, context=f"algorithm_config for {name}")
        normalized[name] = normalize_first_order_subproblem_config(name, config)
    return normalized


def _sync_subproblem_iterations(config, *, public_max_key, old_outer_key, inner_key, subproblem_key, context):
    normalized = copy.deepcopy(config)
    _reject_config_keys(
        normalized,
        keys=(old_outer_key,),
        context=context,
        message=f"Use {public_max_key}; it is mapped to the subproblem outer loop.",
    )
    subproblem = copy.deepcopy(normalized.get(subproblem_key) or {})
    if public_max_key in normalized:
        value = int(normalized.pop(public_max_key))
        normalized[old_outer_key] = value
        subproblem["outer_iterations"] = value
    if inner_key in normalized:
        subproblem["inner_iterations"] = int(normalized[inner_key])
    if subproblem:
        normalized[subproblem_key] = merged(normalized.get(subproblem_key), subproblem)
    return normalized


def normalize_first_order_subproblem_config(algorithm_name, config):
    """Normalize public PGD/FW subproblem iteration knobs into solver configs."""

    if not config:
        return config
    if algorithm_name == "PGD":
        return _sync_subproblem_iterations(
            config,
            public_max_key="projection_max_iterations",
            old_outer_key="projection_outer_iterations",
            inner_key="projection_inner_iterations",
            subproblem_key="projection_subproblem",
            context="PGD config",
        )
    if algorithm_name == "FW":
        return _sync_subproblem_iterations(
            config,
            public_max_key="linearization_max_iterations",
            old_outer_key="linearization_outer_iterations",
            inner_key="linearization_inner_iterations",
            subproblem_key="linearization_subproblem",
            context="FW config",
        )
    return config


def normalize_algorithm_config_group(
    *,
    algorithm_config=None,
):
    """Merge per-algorithm config groups."""

    return normalize_single_algorithm_config(
        algorithm_config=algorithm_config,
    )


def normalize_solver_run_config(
    *,
    solver="ipopt",
    options=None,
    solver_config=None,
):
    normalized = {
        "solver": str(solver),
        "options": dict(options or {}),
    }
    if solver_config:
        translated = dict(solver_config)
        unknown = sorted(set(translated) - {"solver", "options"})
        if unknown:
            if set(unknown).intersection({"solve_type", "x_init"}):
                raise ValueError(
                    "solver_config may set only solver and options; solve_type and x_init "
                    "are owned by the calling solver method."
                )
            raise ValueError(
                f"Unsupported solver_config keys: {unknown}. Use solver and options."
            )
        normalized = merged(normalized, translated)
    normalized["solver"] = str(normalized.get("solver", solver))
    normalized["options"] = dict(normalized.get("options") or {})
    return normalized


def normalize_jcc_problem_config(
    *,
    n_scenarios,
    epsilon,
    demand_std,
    seed,
    problem_config=None,
):
    loader_keys = {
        "pglib_case_name",
        "pglib_data_dir",
        "download_if_missing",
    }
    top_level_keys = {
        "n_scenarios",
        "epsilon",
        "demand_std",
        "seed",
    }
    problem_cfg = {
        "n_scenarios": int(n_scenarios),
        "epsilon": float(epsilon),
        "demand_std": float(demand_std),
        "seed": int(seed),
        # Keep PGLib input controls in the canonical JCC config.  They affect
        # the actual optimization instance and must reach the problem loader.
        "pglib_case_name": None,
        "pglib_data_dir": None,
        "download_if_missing": True,
    }
    if problem_config:
        overrides = dict(problem_config)
        duplicated = sorted(set(overrides).intersection(top_level_keys))
        if duplicated:
            raise ValueError(
                "JCC problem parameters have one owner: set "
                f"{duplicated} at the experiment top level, not in problem_config."
            )
        unknown = sorted(set(overrides) - loader_keys)
        if unknown:
            raise ValueError(f"Unsupported JCC problem_config keys: {unknown}")
        problem_cfg.update(overrides)
    problem_cfg["n_scenarios"] = int(problem_cfg["n_scenarios"])
    problem_cfg["seed"] = int(problem_cfg["seed"])
    problem_cfg["epsilon"] = float(problem_cfg["epsilon"])
    problem_cfg["demand_std"] = float(problem_cfg["demand_std"])
    case_name = problem_cfg.get("pglib_case_name")
    data_dir = problem_cfg.get("pglib_data_dir")
    problem_cfg["pglib_case_name"] = None if case_name is None else str(case_name)
    problem_cfg["pglib_data_dir"] = None if data_dir is None else str(data_dir)
    problem_cfg["download_if_missing"] = bool(problem_cfg["download_if_missing"])
    return problem_cfg


def normalize_jcc_solver_configs(
    *,
    solver_configs=None,
):
    canonical = {
        "mixed_integer": {"solver": "GUROBI", "M": 1000.0, "verbose": False},
        "cvar": {"solver": "MOSEK", "verbose": False},
        "scenario": {"solver": "MOSEK", "verbose": False},
    }
    if solver_configs:
        for name, cfg in dict(solver_configs).items():
            if name not in canonical:
                raise ValueError(f"Unsupported JCC solver config group: {name}")
            canonical[name] = merged(canonical[name], cfg)
    return canonical


def require_explicit_config(config, name):
    if config is None:
        raise ValueError(f"{name} must be provided explicitly by the experiment script.")
    return config


__all__ = [
    "ALM_CVXPY_ALGORITHMS",
    "ALM_FAMILY_ALGORITHMS",
    "ALM_ITERATIVE_ALGORITHMS",
    "ALM_LINEARIZED_ALGORITHMS",
    "align_outer_iterations_with_max_iterations",
    "apply_alm_common_configs",
    "apply_config_groups",
    "deep_merged",
    "enforce_alm_outer_iteration_budget",
    "merge_alm_inner_solver_common",
    "merge_alm_outer_common",
    "merged",
    "normalize_algorithm_config_group",
    "normalize_alm_algorithm_config",
    "normalize_alm_common_config_groups",
    "normalize_inner_solver_common_config",
    "normalize_jcc_problem_config",
    "normalize_jcc_solver_configs",
    "normalize_first_order_subproblem_config",
    "normalize_outer_common_config",
    "normalize_single_algorithm_config",
    "normalize_single_common_config",
    "normalize_single_problem_config",
    "normalize_solver_run_config",
    "require_explicit_config",
    "reject_algorithm_iteration_budget_keys",
    "reject_iteration_budget_keys",
    "resolve_hom_mapping_config_groups",
    "resolve_method_owned_mapping_config_groups",
]

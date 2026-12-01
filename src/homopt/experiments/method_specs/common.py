"""Algorithm method-parameter factories for experiment benchmarks."""

from __future__ import annotations

import copy

from homopt.optim.defaults import build_first_order_subproblem_defaults

from homopt.experiments.common.config import merged, reject_iteration_budget_keys
from homopt.problems.jcc.surrogates import normalize_jcc_lagrangian_surrogate_config


def penalty_family_shared_defaults(
    *,
    dual_learning_rate=1e-1,
    penalty_coef=10.0,
    penalty_growth=1.1,
    proximal_coef=0.1,
    max_penalty=1e2,
    max_dual=1e2,
    use_lagrangian=True,
    use_penalty=True,
    use_proximal=False,
):
    return {
        "dual_learning_rate": dual_learning_rate,
        "penalty_coef": penalty_coef,
        "penalty_growth": penalty_growth,
        "proximal_coef": proximal_coef,
        "max_penalty": max_penalty,
        "max_dual": max_dual,
        "use_lagrangian": use_lagrangian,
        "use_penalty": use_penalty,
        "use_proximal": use_proximal,
    }


def default_penalty_method_config():
    return {
        "learning_rate": 1e-3,
        "outer_iterations": 50,
        "inner_iterations": 10,
        "max_running_time": 300,
        "convergence_threshold": 1e-6,
        "outer_stepsize_rule": "adaptive",
        "inner_stepsize_rule": "constant",
        "inner_solver": "gd",
        "inner_stopping_rule": "fixed",
        "inner_proximal_update_iterations": 1,
        "inner_proximal_coef": 0.0,
        "inner_proximal_space": "x",
        "acceleration_method": "none",
        "acceleration_space": "x",
        "outer_lr_decay": 0.999,
        "inner_lr_decay": 0.999,
        "min_lr": 1e-6,
        "inner_min_lr": 1e-6,
        "momentum": 0.0,
        "proximal_space": "x",
        **penalty_family_shared_defaults(),
        "opt": "gd",
    }


def normalize_penalty_method_config(
    *,
    penalty_method_args=None,
    penalty_method_config=None,
):
    penalty_method_args = copy.deepcopy(penalty_method_args) if penalty_method_args else penalty_method_args
    penalty_method_config = copy.deepcopy(penalty_method_config) if penalty_method_config else penalty_method_config
    cfg = merged(default_penalty_method_config(), penalty_method_args)
    cfg = merged(cfg, penalty_method_config)
    return cfg


CONVEX_ALM_INNER_ITERATIONS = 50

EQ_CVXPY_BASELINE_SPECS = {
    "Penalty-EQ": {
        "use_lagrangian": False,
        "use_penalty": True,
        "use_proximal": False,
    },
    "Prox-Penalty-EQ": {
        "use_lagrangian": False,
        "use_penalty": True,
        "use_proximal": True,
    },
    "ALM-EQ": {
        "use_lagrangian": True,
        "use_penalty": True,
        "use_proximal": False,
    },
    "Prox-ALM-EQ": {
        "use_lagrangian": True,
        "use_penalty": True,
        "use_proximal": True,
    },
}

EQ_CVXPY_BASELINE_KEYS = (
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
)


def build_first_order_subproblem_params(
    common,
    *,
    outer_iterations,
    inner_iterations,
    config=None,
):
    """Canonical Lagrangian subproblem config for PGD projection and FW LOO."""

    return normalize_penalty_method_config(
        penalty_method_args=build_first_order_subproblem_defaults(
            common,
            outer_iterations=outer_iterations,
            inner_iterations=inner_iterations,
        ),
        penalty_method_config=config,
    )


def base_common_params(seed, max_iterations, max_running_time, learning_rate, stepsize_rule, lr_decay, min_lr):
    return {
        "seed": seed,
        "convergence_threshold": 1e-6,
        "max_iterations": max_iterations,
        "max_running_time": max_running_time,
        "opt": "gd",
        "learning_rate": learning_rate,
        "stepsize_rule": stepsize_rule,
        "momentum": 0.0,
        "initial_point_mode": "gauge_center",
        "acceleration_method": "none",
        "acceleration_space": "z",
        "lr_decay": lr_decay,
        "min_lr": min_lr,
    }


def build_first_order_method_params(
    common,
    *,
    projection_outer_iterations,
    projection_inner_iterations,
    linearization_outer_iterations=None,
    linearization_inner_iterations=None,
    projection_subproblem=None,
    linearization_subproblem=None,
    include_fw=True,
    include_rd=True,
    hom_map_gradient="explicit",
    hom_momentum=None,
    algorithms=None,
):
    """Build only the requested first-order method configurations.

    ``algorithms=None`` retains the family-factory behavior used by existing
    callers.  Convex comparisons pass their selected algorithm list so an
    ALM-only experiment does not construct unused projection/oracle configs.
    """

    selected = None if algorithms is None else frozenset(algorithms)

    def wants(name):
        return selected is None or name in selected

    x_space_common = {**common, "acceleration_space": "x"}
    params = {}
    if wants("PGD"):
        pgd_projection_subproblem = build_first_order_subproblem_params(
            common,
            outer_iterations=projection_outer_iterations,
            inner_iterations=projection_inner_iterations,
            config=projection_subproblem,
        )
        params["PGD"] = {
            **x_space_common,
            "opt_type": "PGD",
            "projection_outer_iterations": projection_outer_iterations,
            "projection_inner_iterations": projection_inner_iterations,
            "projection_subproblem": pgd_projection_subproblem,
        }
    if wants("Hom-PGD"):
        params["Hom-PGD"] = {
            **common,
            "opt_type": "Hom-PGD",
            "hom_map_gradient": hom_map_gradient,
            "use_proximal": False,
            "proximal_update_iterations": 1,
            "proximal_coef": 0.0,
            "proximal_space": "z",
        }
    if wants("Hom-PGD") and hom_momentum is not None:
        params["Hom-PGD"]["momentum"] = hom_momentum
    if include_fw and wants("FW"):
        effective_linearization_outer_iterations = (
            linearization_outer_iterations
            if linearization_outer_iterations is not None
            else projection_outer_iterations
        )
        effective_linearization_inner_iterations = (
            linearization_inner_iterations
            if linearization_inner_iterations is not None
            else projection_inner_iterations
        )
        fw_linearization_subproblem = build_first_order_subproblem_params(
            common,
            outer_iterations=effective_linearization_outer_iterations,
            inner_iterations=effective_linearization_inner_iterations,
            config=linearization_subproblem,
        )
        params["FW"] = {
            **x_space_common,
            "opt_type": "FW",
            "linearization_outer_iterations": effective_linearization_outer_iterations,
            "linearization_inner_iterations": effective_linearization_inner_iterations,
            "linearization_subproblem": fw_linearization_subproblem,
        }
    if include_rd and wants("RD"):
        params["RD"] = {
            **x_space_common,
            "opt_type": "RD",
        }
    return params


def filter_params(common, keys):
    return {key: common[key] for key in keys if key in common}


def optional_params(**kwargs):
    return {key: value for key, value in kwargs.items() if value is not None}


def build_convex_penalty_method_kwargs(
    common,
    *,
    outer_iterations,
    inner_iterations=CONVEX_ALM_INNER_ITERATIONS,
    dual_learning_rate=1e-1,
    proximal_space="x",
    use_lagrangian=True,
    use_penalty=True,
    use_proximal=False,
):
    """Canonical penalty/ALM defaults for fixed convex comparison experiments."""

    return {
        "outer_iterations": outer_iterations,
        "inner_iterations": inner_iterations,
        "proximal_space": proximal_space,
        "outer_stepsize_rule": common.get("outer_stepsize_rule", "adaptive"),
        "min_lr": common["min_lr"],
        "inner_min_lr": common.get("inner_min_lr", 1e-6),
        "inner_stepsize_rule": "constant",
        "inner_solver": "gd",
        "inner_proximal_update_iterations": 1,
        "inner_proximal_coef": 0.0,
        "inner_proximal_space": proximal_space,
        "inner_restart": False,
        "acceleration_space": proximal_space,
        **penalty_family_shared_defaults(
            dual_learning_rate=dual_learning_rate,
            use_lagrangian=use_lagrangian,
            use_penalty=use_penalty,
            use_proximal=use_proximal,
        ),
    }


def build_penalty_method_params(
    common,
    *,
    outer_iterations=None,
    inner_iterations=None,
    dual_learning_rate=None,
    penalty_coef=None,
    penalty_growth=None,
    proximal_coef=None,
    proximal_space=None,
    inner_learning_rate=None,
    outer_lr_decay=None,
    inner_lr_decay=None,
    min_lr=None,
    inner_min_lr=None,
    outer_stepsize_rule=None,
    inner_stepsize_rule=None,
    inner_solver=None,
    inner_proximal_update_iterations=None,
    inner_proximal_coef=None,
    inner_proximal_space=None,
    inner_restart=None,
    acceleration_method=None,
    acceleration_space=None,
    lagrangian_gradient="explicit",
    max_penalty=None,
    max_dual=None,
    use_lagrangian=True,
    use_penalty=True,
    use_proximal=False,
):
    params = normalize_penalty_method_config(
        penalty_method_args={
            **filter_params(
                common,
                (
                    "learning_rate",
                    "inner_learning_rate",
                    "max_running_time",
                    "outer_lr_decay",
                    "inner_lr_decay",
                    "min_lr",
                    "inner_min_lr",
                    "convergence_threshold",
                    "outer_stepsize_rule",
                    "opt",
                    "momentum",
                    "verbose_interval",
                    "inner_restart",
                    "acceleration_method",
                    "acceleration_space",
                ),
            ),
            "outer_lr_decay": common.get("outer_lr_decay", 0.999),
            "inner_lr_decay": common.get("inner_lr_decay", 0.999),
            "min_lr": common["min_lr"],
            "inner_min_lr": common.get("inner_min_lr", 1e-6),
            "use_lagrangian": use_lagrangian,
            "use_penalty": use_penalty,
            "use_proximal": use_proximal,
        },
        penalty_method_config={
            **optional_params(
                outer_iterations=outer_iterations,
                inner_iterations=inner_iterations,
                dual_learning_rate=dual_learning_rate,
                penalty_coef=penalty_coef,
                penalty_growth=penalty_growth,
                proximal_coef=proximal_coef,
                proximal_space=proximal_space,
                inner_learning_rate=inner_learning_rate,
                outer_lr_decay=outer_lr_decay,
                inner_lr_decay=inner_lr_decay,
                min_lr=min_lr,
                inner_min_lr=inner_min_lr,
                outer_stepsize_rule=outer_stepsize_rule,
                inner_stepsize_rule=inner_stepsize_rule,
                inner_solver=inner_solver,
                inner_proximal_update_iterations=inner_proximal_update_iterations,
                inner_proximal_coef=inner_proximal_coef,
                inner_restart=inner_restart,
                acceleration_method=acceleration_method,
                max_penalty=max_penalty,
                max_dual=max_dual,
            ),
            **{"inner_proximal_space": inner_proximal_space if inner_proximal_space is not None else "x"},
            **{"acceleration_space": acceleration_space if acceleration_space is not None else "x"},
            "lagrangian_gradient": lagrangian_gradient,
        },
    )
    params["opt_type"] = "ALM"
    return params


def build_linearized_alm_method_params(
    common,
    *,
    outer_iterations,
    dual_learning_rate=1e-1,
    penalty_coef=10.0,
    penalty_growth=1.1,
    max_penalty=1e2,
    max_dual=1e2,
):
    """Build the project-specific one-prox-step ALM configuration.

    ``Linearized-ALM`` deliberately shares the existing x-space augmented
    Lagrangian and dual/penalty controls.  Unlike :func:`build_penalty_method_params`,
    it has no inner solver: every outer iteration takes exactly one problem-owned
    proximal primal step.
    """

    penalty_controls = penalty_family_shared_defaults(
        dual_learning_rate=dual_learning_rate,
        penalty_coef=penalty_coef,
        penalty_growth=penalty_growth,
        max_penalty=max_penalty,
        max_dual=max_dual,
        use_lagrangian=True,
        use_penalty=True,
        use_proximal=False,
    )
    # ``proximal_coef`` belongs to the existing outer quadratic regularizer;
    # it is unrelated to this method's required problem-owned proximal map.
    penalty_controls.pop("proximal_coef")
    return {
        **filter_params(
            common,
            (
                "learning_rate",
                "max_running_time",
                "outer_lr_decay",
                "min_lr",
                "convergence_threshold",
                "outer_stepsize_rule",
                "verbose_interval",
            ),
        ),
        "outer_iterations": int(outer_iterations),
        **penalty_controls,
        "return_best_violation": False,
        "opt_type": "Linearized-ALM",
    }


def build_eq_alm_method_params(
    common,
    *,
    opt_type="ALM-EQ",
    outer_iterations=None,
    dual_learning_rate=None,
    penalty_coef=None,
    penalty_growth=None,
    proximal_coef=None,
    max_penalty=None,
    max_dual=None,
    use_lagrangian=True,
    use_penalty=True,
    use_proximal=False,
):
    params = normalize_penalty_method_config(
        penalty_method_args={
            **filter_params(
                common,
                (
                    "max_running_time",
                    "convergence_threshold",
                ),
            ),
            "inner_iterations": 1,
            "proximal_space": "x",
            "use_lagrangian": use_lagrangian,
            "use_penalty": use_penalty,
            "use_proximal": use_proximal,
        },
        penalty_method_config={
            **optional_params(
                outer_iterations=outer_iterations,
                dual_learning_rate=dual_learning_rate,
                penalty_coef=penalty_coef,
                penalty_growth=penalty_growth,
                proximal_coef=proximal_coef,
                max_penalty=max_penalty,
                max_dual=max_dual,
            ),
        },
    )
    return {
        **{key: params[key] for key in EQ_CVXPY_BASELINE_KEYS},
        "opt_type": opt_type,
    }


def build_eq_cvxpy_baseline_params(common, *, outer_iterations, algorithms=None):
    """Build selected exact-subproblem equality baselines, or the full family."""

    selected = None if algorithms is None else frozenset(algorithms)
    return {
        name: build_eq_alm_method_params(
            common,
            opt_type=name,
            outer_iterations=outer_iterations,
            **penalty_family_shared_defaults(**flags),
        )
        for name, flags in EQ_CVXPY_BASELINE_SPECS.items()
        if selected is None or name in selected
    }


def build_hom_penalty_method_params(
    common,
    *,
    outer_iterations=None,
    inner_iterations=None,
    dual_learning_rate=None,
    penalty_coef=None,
    penalty_growth=None,
    proximal_coef=None,
    proximal_space=None,
    inner_learning_rate=None,
    outer_lr_decay=None,
    inner_lr_decay=None,
    min_lr=None,
    inner_min_lr=None,
    outer_stepsize_rule=None,
    inner_stepsize_rule=None,
    inner_solver=None,
    inner_proximal_update_iterations=None,
    inner_proximal_coef=None,
    inner_proximal_space=None,
    inner_restart=None,
    acceleration_method=None,
    acceleration_space=None,
    hom_map_gradient="explicit",
    max_penalty=None,
    max_dual=None,
    use_lagrangian=True,
    use_penalty=True,
    use_proximal=False,
):
    params = build_penalty_method_params(
        common,
        outer_iterations=outer_iterations,
        inner_iterations=inner_iterations,
        dual_learning_rate=dual_learning_rate,
        penalty_coef=penalty_coef,
        penalty_growth=penalty_growth,
        proximal_coef=proximal_coef,
        proximal_space=proximal_space if proximal_space is not None else "z",
        inner_learning_rate=inner_learning_rate,
        outer_lr_decay=outer_lr_decay,
        inner_lr_decay=inner_lr_decay,
        min_lr=min_lr,
        inner_min_lr=inner_min_lr,
        outer_stepsize_rule=outer_stepsize_rule,
        inner_stepsize_rule=inner_stepsize_rule,
        inner_solver=inner_solver,
        inner_proximal_update_iterations=inner_proximal_update_iterations,
        inner_proximal_coef=inner_proximal_coef,
        inner_proximal_space=inner_proximal_space if inner_proximal_space is not None else "z",
        inner_restart=inner_restart,
        acceleration_method=acceleration_method,
        acceleration_space=acceleration_space if acceleration_space is not None else "z",
        max_penalty=max_penalty,
        max_dual=max_dual,
        use_lagrangian=use_lagrangian,
        use_penalty=use_penalty,
        use_proximal=use_proximal,
    )
    params["hom_map_gradient"] = hom_map_gradient
    params["opt_type"] = "Hom-ALM"
    return params


_ITERATIVE_ALM_VARIANTS = (
    ("Penalty", "x", {"use_lagrangian": False, "use_penalty": True, "use_proximal": False}),
    ("Prox-Penalty", "x", {"use_lagrangian": False, "use_penalty": True, "use_proximal": True}),
    ("ALM", "x", {}),
    ("Prox-ALM", "x", {"use_proximal": True}),
    ("Hom-ALM", "hom", {}),
    ("Prox-Hom-ALM", "hom", {"use_proximal": True}),
)


def build_iterative_alm_family_params(
    common,
    *,
    x_space_kwargs,
    hom_space_kwargs,
    shared_overrides=None,
    algorithms=None,
):
    """Materialize selected iterative ALM variants from explicit family defaults.

    Benchmarks own the numerical and geometric defaults in ``*_space_kwargs``;
    this table owns only the algorithmic flags that distinguish the variants.
    ``algorithms=None`` retains the full-family behavior for existing callers.
    """

    x_defaults = dict(x_space_kwargs)
    hom_defaults = dict(hom_space_kwargs)
    shared = copy.deepcopy(dict(shared_overrides or {}))
    selected = None if algorithms is None else frozenset(algorithms)
    params = {}
    for name, space, flags in _ITERATIVE_ALM_VARIANTS:
        if selected is not None and name not in selected:
            continue
        method_kwargs = {**(x_defaults if space == "x" else hom_defaults), **flags}
        if space == "x":
            method_params = build_penalty_method_params(common, **method_kwargs)
        else:
            method_params = build_hom_penalty_method_params(common, **method_kwargs)
        params[name] = {**method_params, **copy.deepcopy(shared)}
    return params


def normalize_jcc_lagrangian_config(
    *,
    max_iterations=None,
    lagrangian_baseline_config=None,
):
    if lagrangian_baseline_config is None:
        raise ValueError("JCC lagrangian_baseline_config is required when Lagrangian baselines are enabled.")
    reject_iteration_budget_keys(lagrangian_baseline_config, context="JCC lagrangian_baseline_config")
    invalid = sorted({"outer_learning_rate", "lr_decay", "stepsize_rule"}.intersection(lagrangian_baseline_config))
    if invalid:
        raise ValueError(
            f"Unsupported JCC lagrangian_baseline_config keys: {invalid}. "
            "Use learning_rate, outer_lr_decay, and outer_stepsize_rule."
        )
    required = {
        "learning_rate",
        "inner_learning_rate",
        "inner_iterations",
        "max_running_time",
        "convergence_threshold",
        "outer_stepsize_rule",
        "inner_stepsize_rule",
        "inner_solver",
        "outer_lr_decay",
        "inner_lr_decay",
        "min_lr",
        "inner_min_lr",
        "momentum",
        "proximal_space",
        "lagrangian_gradient",
        "dual_learning_rate",
        "penalty_coef",
        "penalty_growth",
        "proximal_coef",
        "max_penalty",
        "max_dual",
        "opt",
        "verbose",
        "verbose_interval",
    }
    optional = {
        "lagrangian_surrogate",
        "smooth_surrogate_temperature",
        "smooth_surrogate_abs_smoothing",
        "inner_stopping_rule",
        "inner_iterations_min",
        "inner_iterations_max",
        "inner_tol_factor",
        "inner_tol_min",
        "inner_restart",
        "inner_proximal_update_iterations",
        "inner_proximal_coef",
        "inner_proximal_space",
        "acceleration_method",
        "acceleration_space",
        "check_first_order_lagrangian_gap",
        "first_order_lagrangian_gap_threshold",
        "return_best_violation",
        "track_decisions",
    }
    unknown = sorted(set(lagrangian_baseline_config) - required - optional)
    if unknown:
        raise ValueError(f"Unsupported JCC lagrangian_baseline_config keys: {unknown}")
    missing = sorted(required - set(lagrangian_baseline_config))
    if missing:
        raise ValueError(f"Missing JCC lagrangian_baseline_config keys: {missing}")
    public_config = copy.deepcopy(lagrangian_baseline_config)
    surrogate_params = normalize_jcc_lagrangian_surrogate_config(public_config)
    for key in surrogate_params:
        public_config.pop(key, None)
    shared_controls = penalty_family_shared_defaults()
    lag_args = normalize_penalty_method_config(
        penalty_method_args={
            **shared_controls,
        },
        penalty_method_config=public_config,
    )
    if max_iterations is not None:
        lag_args["outer_iterations"] = int(max_iterations)
    lag_args.update(surrogate_params)
    return lag_args


__all__ = [
    "EQ_CVXPY_BASELINE_SPECS",
    "base_common_params",
    "build_convex_penalty_method_kwargs",
    "build_eq_alm_method_params",
    "build_eq_cvxpy_baseline_params",
    "build_first_order_method_params",
    "build_first_order_subproblem_params",
    "build_hom_penalty_method_params",
    "build_iterative_alm_family_params",
    "build_linearized_alm_method_params",
    "build_penalty_method_params",
    "default_penalty_method_config",
    "normalize_jcc_lagrangian_config",
    "normalize_penalty_method_config",
    "penalty_family_shared_defaults",
]

"""Optimizer algorithm registry and dispatch implementation."""

from __future__ import annotations

from homopt.problems.binding import require_fixed_problem
from homopt.optim.core import execute_fixed_optimizer
from homopt.optim.first_order import FrankWolfeOptimizer, HomPGDOptimizer, PGDOptimizer, RadialDualOptimizer
from homopt.optim.alm import EqualityConstrainedALMOptimizer, HomALMOptimizer, LagrangianOptimizer, LinearizedALMOptimizer


_EQ_CVXPY_ALGORITHMS = ('Penalty-EQ', 'Prox-Penalty-EQ', 'ALM-EQ', 'Prox-ALM-EQ')
MAP_DEPENDENT_ALGORITHMS = frozenset({"Hom-PGD", "RD", "Hom-ALM", "Prox-Hom-ALM"})


def requires_hom_map(name):
    """Return whether an algorithm consumes a GaugeMap during optimization."""

    return name in MAP_DEPENDENT_ALGORITHMS


def _configure_hom_map_bisection_tolerance(hom_map, mapping_config):
    """Apply an optional method-owned bisection tolerance to ``hom_map``.

    ``mapping_config`` is the sole configuration source.  Some map classes do
    not use general-convex bisection; in that case their method-owned mapping
    record need not carry ``general_bisection_epsilon`` and this function is a
    no-op.  A zero epsilon disables epsilon-based stopping and leaves only the
    map's safety cap active.
    """

    setter = getattr(hom_map, "set_general_bisection_epsilon", None)
    if not callable(setter) or "general_bisection_epsilon" not in mapping_config:
        return
    configured_epsilon = mapping_config["general_bisection_epsilon"]
    if configured_epsilon is None:
        setter(None)
        return
    configured_epsilon = float(configured_epsilon)
    setter(None if configured_epsilon == 0.0 else configured_epsilon)


def _algorithm_specs():
    def _params_for_algorithm(params, name, *, force_proximal=False):
        if name not in params:
            raise KeyError(f"Missing optimizer parameters for algorithm: {name}")
        algorithm_params = dict(params[name])
        algorithm_params["opt_type"] = name
        if force_proximal:
            if "use_proximal" in algorithm_params and not bool(algorithm_params["use_proximal"]):
                raise ValueError(f"{name} requires use_proximal=True.")
            algorithm_params["use_proximal"] = True
            if "proximal_coef" not in algorithm_params:
                raise KeyError(f"Missing proximal_coef for proximal algorithm: {name}")
        return algorithm_params

    specs = {
        'PGD': lambda problem, params, hom_map: PGDOptimizer(problem, params['PGD']),
        'Penalty': lambda problem, params, hom_map: LagrangianOptimizer(
            problem,
            _params_for_algorithm(params, "Penalty"),
        ),
        'Prox-Penalty': lambda problem, params, hom_map: LagrangianOptimizer(
            problem,
            _params_for_algorithm(params, "Prox-Penalty", force_proximal=True),
        ),
        'ALM': lambda problem, params, hom_map: LagrangianOptimizer(problem, params['ALM']),
        'Prox-ALM': lambda problem, params, hom_map: LagrangianOptimizer(
            problem,
            _params_for_algorithm(params, "Prox-ALM", force_proximal=True),
        ),
        'Linearized-ALM': lambda problem, params, hom_map: LinearizedALMOptimizer(
            problem,
            _params_for_algorithm(params, "Linearized-ALM"),
        ),
        'Hom-PGD': lambda problem, params, hom_map: HomPGDOptimizer(problem, params['Hom-PGD'], hom_map=hom_map),
        'Hom-ALM': lambda problem, params, hom_map: HomALMOptimizer(problem, params['Hom-ALM'], hom_map=hom_map),
        'Prox-Hom-ALM': lambda problem, params, hom_map: HomALMOptimizer(
            problem,
            _params_for_algorithm(params, "Prox-Hom-ALM", force_proximal=True),
            hom_map=hom_map,
        ),
        'FW': lambda problem, params, hom_map: FrankWolfeOptimizer(problem, params['FW']),
        'RD': lambda problem, params, hom_map: RadialDualOptimizer(problem, params['RD'], hom_map=hom_map),
    }
    specs.update({
        name: (
            lambda problem, params, hom_map, algorithm=name: EqualityConstrainedALMOptimizer(
                problem,
                _params_for_algorithm(params, algorithm, force_proximal=algorithm.startswith("Prox-")),
            )
        )
        for name in _EQ_CVXPY_ALGORITHMS
    })
    return specs


def _collect_hom_map_metrics(hom_map):
    if hom_map is None or not hasattr(hom_map, "last_forward_mode"):
        return {}
    bisection_totals = getattr(hom_map, "general_bisection_totals", {})
    return {
        "hom_map_forward_mode": hom_map.last_forward_mode,
        "hom_map_forward_mode_counts": dict(getattr(hom_map, "forward_mode_counts", {})),
        "hom_map_smooth": bool(getattr(hom_map, "smooth", False)),
        "hom_map_smooth_scope": getattr(hom_map, "smooth_scope", None),
        "hom_map_smooth_tie_tol": float(getattr(hom_map, "smooth_tie_tol", 0.0)),
        "hom_map_smooth_temperature": float(getattr(hom_map, "smooth_temperature", 0.0)),
        "hom_map_general_bisection_epsilon": getattr(hom_map, "general_bisection_epsilon", None),
        "hom_map_general_bisection_max_iterations": getattr(
            hom_map,
            "general_bisection_max_iterations",
            None,
        ),
        "hom_map_general_bisection_calls": bisection_totals.get("calls"),
        "hom_map_general_bisection_membership_queries": bisection_totals.get("membership_queries"),
        "hom_map_general_bisection_iterations": bisection_totals.get("iterations"),
        "hom_map_general_bisection_time": bisection_totals.get("elapsed_time"),
    }


def run_algorithm(name, problem, params, hom_map=None, init_point=None):
    """Helper function to run a specific algorithm and collect results"""
    specs = _algorithm_specs()
    if name not in specs:
        raise ValueError(f"Unknown algorithm: {name}")
    problem = require_fixed_problem(problem, consumer="run_algorithm")
    uses_hom_map = requires_hom_map(name)
    if uses_hom_map and hom_map is None:
        raise ValueError(f"{name} requires hom_map.")
    if not uses_hom_map:
        # X-space methods must not inherit map telemetry merely because their
        # caller constructed a map for another method in the comparison.
        hom_map = None
    if uses_hom_map:
        mapping_configs = params.get("mapping_config")
        if not isinstance(mapping_configs, dict):
            raise ValueError(
                f"{name} requires a method-owned mapping_config entry; "
                f"expected mapping_config[{name!r}]."
            )
        mapping_config = mapping_configs.get(name)
        if not isinstance(mapping_config, dict):
            raise ValueError(
                f"{name} requires a method-owned mapping_config entry; "
                f"expected mapping_config[{name!r}]."
            )
        _configure_hom_map_bisection_tolerance(
            hom_map,
            mapping_config,
        )
    seed = params['common']['seed']
    builder = specs[name]
    optimizer = builder(problem, params, hom_map)
    if uses_hom_map and hasattr(hom_map, "reset_forward_stats"):
        hom_map.reset_forward_stats()
    extra_metrics = {}
    if name in {"Hom-ALM", "Prox-Hom-ALM"}:
        extra_metrics["violation_scope"] = "equality"
    verbose = bool(params["common"].get("verbose", False))
    if verbose:
        print(f"Running {name}", flush=True)
    execution = execute_fixed_optimizer(
        optimizer,
        initial_point=init_point,
        verbose=verbose,
        seed=seed,
        extra_metrics=extra_metrics,
        post_run_metrics=(lambda: _collect_hom_map_metrics(hom_map)) if uses_hom_map else None,
    )
    return execution.record



__all__ = [
    "EqualityConstrainedALMOptimizer",
    "FrankWolfeOptimizer",
    "HomALMOptimizer",
    "HomPGDOptimizer",
    "LagrangianOptimizer",
    "LinearizedALMOptimizer",
    "PGDOptimizer",
    "RadialDualOptimizer",
    "MAP_DEPENDENT_ALGORITHMS",
    "_algorithm_specs",
    "requires_hom_map",
    "run_algorithm",
]

"""Stiefel benchmark comparison runner."""

from __future__ import annotations

import copy
import warnings
from dataclasses import dataclass

from homopt.records.artifacts import (
    artifact_ref,
    build_benchmark_payload,
    build_visualize_only_benchmark_payload,
    load_incremental_comparison_manifest,
    load_visualize_only_comparison_artifacts,
    read_method_mapping_configs,
    ordered_algorithm_subset,
    save_incremental_comparison_artifacts,
    validate_incremental_comparison_artifacts,
)
from homopt.experiments.common.reports import (
    constraint_violation_summary,
    convex_solution_diagnostics,
    make_single_instance_solver_row,
    objective_summary,
    summarize_single_problem_run_record,
)
from homopt.records.comparison import (
    build_comparison_views,
    make_single_instance_summary_row,
    summarize_comparison_rows_by_method,
)
from homopt.experiments.common.config import (
    align_outer_iterations_with_max_iterations,
    enforce_alm_outer_iteration_budget,
    normalize_algorithm_config_group,
    normalize_alm_common_config_groups,
    normalize_single_common_config,
    resolve_hom_mapping_config_groups,
)
from homopt.experiments.common.labels import STIEFEL_METHOD_LABELS
from homopt.experiments.common.naming import labeled_artifact_prefix, scale_label
from homopt.optim import (
    StiefelALMEQPGDOptimizer,
    StiefelRetractionALMOptimizer,
    StiefelRetractionOptimizer,
    execute_fixed_optimizer,
    run_algorithm,
)
from homopt.solvers import StiefelPyomoIPOPTSolver
from homopt.utils import stable_fingerprint
from homopt.viz import save_comparison_visualizations

from .setup import (
    build_stiefel_hom_map,
    build_stiefel_initial_point,
    build_stiefel_problem,
    load_stiefel_reference_cache,
    save_stiefel_reference_cache,
    stiefel_reference_cache_key,
    stiefel_reference_cache_path,
    stiefel_reference_solver_params,
)


STIEFEL_PLOT_ALGORITHM_ORDER = [
    "Penalty",
    "Prox-Penalty",
    "ALM",
    "Prox-ALM",
    "ALM-EQ-PGD",
    "StiefelRetractionPenalty",
    "StiefelRetractionALM",
    "Hom-ALM",
    "Prox-Hom-ALM",
]
STIEFEL_PLOT_LABELS = STIEFEL_METHOD_LABELS
STIEFEL_OPTIMIZER_ALGORITHMS = {
    "Penalty",
    "Prox-Penalty",
    "ALM",
    "Prox-ALM",
    "Hom-ALM",
    "Prox-Hom-ALM",
}
STIEFEL_HOM_OPTIMIZER_ALGORITHMS = {"Hom-ALM", "Prox-Hom-ALM"}
_STIEFEL_MAPPING_CONFIG_SCHEMA = "stiefel_method_owned_mapping_v5"


def _stiefel_mapping_defaults():
    """Return the historical GaugeMap behavior as explicit method settings."""

    return {
        "x_origin": "zero",
        "hom_p_norm": 2,
        "smooth": False,
        "hom_map_smooth_scope": "all",
        "hom_map_smooth_tie_tol": 1e-7,
        "hom_map_smooth_temperature": 1e-4,
        # Stiefel previously used GaugeMap's fixed 60-iteration boundary
        # search with no epsilon stopping criterion.  Keep that behavior while
        # recording it explicitly for every Hom-method record.
        "general_bisection_epsilon": None,
        "general_bisection_max_iterations": 60,
    }


def _deepcopy_dict(value):
    return copy.deepcopy(value or {})


@dataclass(frozen=True)
class _ResolvedStiefelConfig:
    common: dict
    outer: dict
    inner: dict
    algorithms: dict


def _resolve_stiefel_mapping_config(params, algorithms):
    """Resolve the canonical GaugeMap configuration owned by each Hom method."""

    if "mapping" in params:
        raise ValueError("'mapping' is retired; use method-keyed mapping_config instead.")

    for name, config in dict(params.get("algorithm_config") or {}).items():
        if isinstance(config, dict) and "x_origin" in config:
            raise ValueError(
                f"algorithm_config for {name} contains map-only key 'x_origin'. "
                "Move it to mapping_config."
            )
    if "x_origin" in dict(params.get("common_config") or {}):
        raise ValueError("common_config contains map-only key 'x_origin'. Move it to mapping_config.")

    return resolve_hom_mapping_config_groups(
        algorithms=algorithms,
        common_config=params.get("common_config"),
        algorithm_config=params.get("algorithm_config"),
        mapping_config=params.get("mapping_config"),
        defaults=_stiefel_mapping_defaults(),
        extra_mapping_config_keys={"x_origin"},
    )


def _with_resolved_stiefel_mapping_config(params, algorithms):
    """Return a copy whose optimizer groups exclude map-only controls."""

    resolution = _resolve_stiefel_mapping_config(params, algorithms)
    effective_params = copy.deepcopy(params)
    effective_params["common_config"] = resolution["common_config"]
    effective_params["algorithm_config"] = resolution["algorithm_config"]
    effective_params["mapping_config"] = resolution["mapping_config"]
    return effective_params, resolution


def _resolve_stiefel_config(params):
    common = normalize_single_common_config(common_config=params["common_config"])
    outer_common = align_outer_iterations_with_max_iterations(
        params["outer_common"],
        max_iterations=params["max_iterations"],
    )
    outer, inner = normalize_alm_common_config_groups(
        outer_common=outer_common,
        inner_solver_common=params.get("inner_solver_common"),
    )
    algorithms = normalize_algorithm_config_group(
        algorithm_config=params.get("algorithm_config"),
    )
    return _ResolvedStiefelConfig(
        common=common,
        outer=outer,
        inner=inner,
        algorithms=algorithms,
    )


def _visualization_prefix(params):
    return labeled_artifact_prefix("stiefel", params, explicit_prefix=params.get("visualization_prefix"))


def _plot_stiefel_records(
    problem,
    records,
    algorithms,
    output_dir,
    params,
    resolved_config=None,
    *,
    reference_objective=None,
):
    if not params.get("visualize", False) or output_dir is None:
        return {}
    resolved_config = resolved_config or _resolve_stiefel_config(params)
    preferred_order = params.get("plot_algorithm_order")
    if preferred_order is None:
        preferred_order = STIEFEL_PLOT_ALGORITHM_ORDER
    plot_algorithms = ordered_algorithm_subset(
        [algorithm for algorithm in algorithms if algorithm in records],
        preferred_order,
    )
    return save_comparison_visualizations(
        problem=problem,
        records=records,
        algorithms=plot_algorithms,
        output_dir=output_dir,
        prefix=_visualization_prefix(params),
        reference_objective=reference_objective,
        reference_label="IPOPT",
        method_labels={**STIEFEL_PLOT_LABELS, **(params.get("method_labels") or {})},
        runtime_metric="outer_per_iter_time",
        violation_y_min=float(resolved_config.outer["convergence_threshold"]),
        show_convergence_legend=bool(params.get("show_convergence_legend", True)),
    )


def _build_alm_params(params, resolved_config=None):
    resolved_config = resolved_config or _resolve_stiefel_config(params)
    outer = resolved_config.outer
    inner = resolved_config.inner
    base = {
        "max_running_time": outer["max_running_time"],
        "outer_iterations": outer["outer_iterations"],
        "convergence_threshold": outer["convergence_threshold"],
        "learning_rate": outer["learning_rate"],
        "outer_stepsize_rule": outer["outer_stepsize_rule"],
        "outer_lr_decay": outer["outer_lr_decay"],
        "min_lr": outer["min_lr"],
        "inner_lr_decay": inner["inner_lr_decay"],
        "inner_min_lr": inner["inner_min_lr"],
        "dual_learning_rate": outer["dual_learning_rate"],
        "penalty_coef": outer["penalty_coef"],
        "penalty_growth": outer["penalty_growth"],
        "proximal_coef": outer["proximal_coef"],
        "max_penalty": outer["max_penalty"],
        "max_dual": outer["max_dual"],
        "return_best_violation": outer["return_best_violation"],
        "verbose_interval": params.get("verbose_interval", 50),
        "use_lagrangian": True,
        "use_penalty": True,
    }
    base.update(inner)

    algorithm_config = resolved_config.algorithms
    penalty = _deepcopy_dict(base)
    penalty.update(algorithm_config.get("Penalty", {}))
    prox_penalty = _deepcopy_dict(base)
    prox_penalty.update(algorithm_config.get("Penalty", {}))
    prox_penalty.update(algorithm_config.get("Prox-Penalty", {}))
    alm = _deepcopy_dict(base)
    alm.update(algorithm_config.get("ALM", {}))
    prox_alm = _deepcopy_dict(base)
    prox_alm.update(algorithm_config.get("ALM", {}))
    prox_alm.update(algorithm_config.get("Prox-ALM", {}))
    hom_alm = _deepcopy_dict(base)
    hom_alm.update(algorithm_config.get("Hom-ALM", {}))
    prox_hom_alm = _deepcopy_dict(base)
    prox_hom_alm.update(algorithm_config.get("Hom-ALM", {}))
    prox_hom_alm.update(algorithm_config.get("Prox-Hom-ALM", {}))
    penalty["opt_type"] = "Penalty"
    penalty["use_lagrangian"] = False
    penalty["use_penalty"] = True
    prox_penalty["opt_type"] = "Prox-Penalty"
    prox_penalty["use_lagrangian"] = False
    prox_penalty["use_penalty"] = True
    prox_penalty["use_proximal"] = True
    alm["opt_type"] = "ALM"
    prox_alm["opt_type"] = "Prox-ALM"
    prox_alm["use_proximal"] = True
    hom_alm["opt_type"] = "Hom-ALM"
    prox_hom_alm["opt_type"] = "Prox-Hom-ALM"
    prox_hom_alm["use_proximal"] = True
    alm_params = {
        "common": {
            "seed": int(params["seed"]),
            "verbose": bool(params.get("verbose", False)),
        },
        "Penalty": penalty,
        "Prox-Penalty": prox_penalty,
        "ALM": alm,
        "Prox-ALM": prox_alm,
        "Hom-ALM": hom_alm,
        "Prox-Hom-ALM": prox_hom_alm,
    }
    enforce_alm_outer_iteration_budget(
        alm_params,
        max_iterations=params["max_iterations"],
        context="stiefel algorithm_config",
    )
    return alm_params


def _effective_stiefel_inner_iterations(resolved_config):
    inner = resolved_config.inner
    rule = str(inner["inner_stopping_rule"]).lower()
    if rule == "adaptive":
        return int(inner["inner_iterations_max"])
    return int(inner["inner_iterations"])


def _effective_stiefel_solver_params(params, resolved_config, algorithm):
    """Materialize the exact configuration consumed by a Stiefel solver."""

    if algorithm not in STIEFEL_NESTED_OPTIMIZERS:
        raise ValueError(f"{algorithm!r} is not a Stiefel nested solver.")
    outer = resolved_config.outer
    inner = resolved_config.inner
    solver_params = {
        "outer_iterations": int(outer["outer_iterations"]),
        "inner_iterations": _effective_stiefel_inner_iterations(resolved_config),
        "max_running_time": outer["max_running_time"],
        "convergence_threshold": outer["convergence_threshold"],
        "learning_rate": outer["learning_rate"],
        "stepsize_rule": inner["inner_stepsize_rule"],
        "lr_decay": inner["inner_lr_decay"],
        "min_lr": inner["inner_min_lr"],
        "penalty_coef": outer["penalty_coef"],
        "penalty_growth": outer["penalty_growth"],
        "max_penalty": outer["max_penalty"],
        "return_best_violation": outer["return_best_violation"],
        "verbose": bool(params.get("verbose", False)),
        "verbose_interval": params.get("verbose_interval", 50),
    }
    if algorithm != "StiefelRetractionPenalty":
        solver_params.update(dual_learning_rate=outer["dual_learning_rate"], max_dual=outer["max_dual"])
    solver_params.update(_deepcopy_dict(resolved_config.algorithms.get(algorithm, {})))
    solver_params.setdefault("seed", int(params["seed"]))
    _enforce_stiefel_solver_outer_budget(solver_params, params, algorithm)
    return solver_params


def _reference_summary(problem, result):
    solution = result.get("solution")
    split = constraint_violation_summary(problem, solution)
    objective = objective_summary(problem, solution).get("final_objective", result.get("objective"))
    full_violation = split.get("final_full_violation", result.get("violation"))
    return {
        "final_objective": objective,
        "final_violation": full_violation,
        "final_full_violation": full_violation,
        "final_equality_violation": split.get("final_equality_violation"),
        "final_inequality_violation": split.get("final_inequality_violation"),
        "total_wall_time": result.get("runtime_total", 0.0),
        "status": result.get("status"),
    }


def _summarize_stiefel_iterations(problem, record, reference_objective):
    """Use outer timing for counts and summaries while retaining scalar traces."""

    extras = record.get("extras") or {}
    outer_time = record.get("outer_iter_time", extras.get("outer_iter_time"))
    report_record = dict(record)
    if outer_time is not None:
        report_record.update(iter_time=outer_time, outer_iter_time=outer_time)
    for name in ("inner_iter_time", "final_first_order_lagrangian_gap", "first_order_lagrangian_gap_traj"):
        if name not in report_record and name in extras:
            report_record[name] = extras[name]
    summary = summarize_single_problem_run_record(
        problem, report_record, reference_objective=reference_objective, include_total_iter_time=True
    )
    if record.get("status") is not None:
        summary["status"] = record["status"]
    if outer_time is not None:
        summary["iteration_unit"] = "outer"
    return summary


def _enforce_stiefel_solver_outer_budget(solver_params, params, algorithm):
    if "outer_iterations" not in solver_params:
        return solver_params
    max_iter = int(params["max_iterations"])
    if int(solver_params["outer_iterations"]) != max_iter:
        raise ValueError(
            f"Conflicting stiefel algorithm_config parameters for {algorithm}: "
            f"max_iterations={max_iter!r} and outer_iterations={solver_params['outer_iterations']!r}. "
            "Use max_iterations as the shared outer-loop budget."
        )
    return solver_params


def _run_stiefel_ipopt(problem, params, init_point):
    solver = StiefelPyomoIPOPTSolver(problem)
    return solver.solve_result(x_init=init_point, **stiefel_reference_solver_params(params))


STIEFEL_NESTED_OPTIMIZERS = {
    "StiefelRetractionPenalty": StiefelRetractionOptimizer,
    "StiefelRetractionALM": StiefelRetractionALMOptimizer,
    "ALM-EQ-PGD": StiefelALMEQPGDOptimizer,
}


def _active_stiefel_algorithm_config(params, optimizer_params, algorithm):
    """Record the full route that produced one active Stiefel method result."""

    config = {"optimizer": copy.deepcopy(optimizer_params[algorithm])}
    if algorithm in STIEFEL_HOM_OPTIMIZER_ALGORITHMS:
        config["mapping"] = copy.deepcopy(params["mapping_config"][algorithm])
    return config


def _stiefel_run_identity(
    params,
    resolved_config,
    *,
    problem_fingerprint,
    include_reference_solver,
    reference_need_opt,
):
    """Return the shared state required for fair incremental Stiefel records."""

    return {
        "config_schema": _STIEFEL_MAPPING_CONFIG_SCHEMA,
        "returned_point_policy": "final_unless_return_best_violation_v1",
        "benchmark": "stiefel_algorithm_comparison",
        "seed": params["seed"],
        "problem_config": params["problem_config"],
        "problem_fingerprint": problem_fingerprint,
        "initialization": params.get("initialization"),
        "common_config": resolved_config.common,
        "outer_common": resolved_config.outer,
        "inner_solver_common": resolved_config.inner,
        "runtime": {"device": str(params.get("device")), "dtype": str(params.get("dtype"))},
        "reference": {
            "include_reference_solver": include_reference_solver,
            "need_opt": reference_need_opt,
            "allow_missing": params.get("allow_missing_reference", False),
            "solver_config": resolved_config.algorithms.get("StiefelIPOPT", {}),
        },
    }


def _validate_distinct_stiefel_algorithms(algorithms):
    if len(algorithms) != len(set(algorithms)):
        raise ValueError("Stiefel comparison algorithms must be unique.")


def _prepare_stiefel_reference_result(
    problem,
    params,
    init_point,
    output_dir,
    *,
    problem_fingerprint,
):
    cache_reference = bool(params.get("reference_cache", True))
    cache_path = stiefel_reference_cache_path(output_dir, cache_reference)
    cache_key = stiefel_reference_cache_key(
        params, problem_fingerprint=problem_fingerprint
    ) if cache_path is not None else None
    cached_payload, cache_load_time = load_stiefel_reference_cache(cache_path, cache_key)
    if cached_payload is not None:
        cached_result = cached_payload.get("result", {})
        if cached_result.get("solution") is not None:
            result = copy.deepcopy(cached_result)
            return result, {
                "reference_cache_enabled": cache_reference,
                "reference_cache_hit": True,
                "reference_cache_path": cache_path,
                "reference_cache_key": cache_key,
                "reference_cache_load_time": cache_load_time,
                "reference_cached_solver_time": result.get("runtime_total"),
                "reference_cached_opt_solver_time": result.get("runtime_total"),
            }
        warnings.warn(
            f"Cached Stiefel IPOPT reference at {cache_path} has no solution; recomputing IPOPT.",
            RuntimeWarning,
        )

    result = _run_stiefel_ipopt(problem, params, init_point)
    if result.get("solution") is not None:
        save_stiefel_reference_cache(cache_path, cache_key, {"result": result})
    return result, {
        "reference_cache_enabled": cache_reference,
        "reference_cache_hit": False,
        "reference_cache_path": cache_path,
        "reference_cache_key": cache_key,
        "reference_cache_load_time": cache_load_time,
        "reference_cached_solver_time": None,
        "reference_cached_opt_solver_time": None,
    }


def _reference_solver_row(name, summary):
    return make_single_instance_solver_row(
        method=name,
        objective=summary["final_objective"],
        violation=summary["final_violation"],
        runtime_total=summary["total_wall_time"],
        total_wall_time=summary["total_wall_time"],
        status=summary.get("status"),
        full_violation=summary.get("final_full_violation"),
        equality_violation=summary.get("final_equality_violation"),
        inequality_violation=summary.get("final_inequality_violation"),
    )

def stiefel_algorithm_comparison(
    *,
    algorithms=None,
    output_dir=None,
    **params,
):
    requested_algorithms = list(algorithms or params["algorithms"])
    _validate_distinct_stiefel_algorithms(requested_algorithms)
    reference_solver_name = "StiefelIPOPT"
    reference_requested = reference_solver_name in requested_algorithms
    algorithms = [algorithm for algorithm in requested_algorithms if algorithm != reference_solver_name]
    include_reference_solver = params.get("include_reference_solver")
    reference_need_opt = params.get("reference_need_opt")
    if include_reference_solver is None:
        include_reference_solver = reference_requested
    if include_reference_solver is True:
        reference_need_opt = True
    if reference_need_opt is None:
        reference_need_opt = bool(reference_requested or include_reference_solver)
    params, _ = _with_resolved_stiefel_mapping_config(params, algorithms)
    resolved_config = _resolve_stiefel_config(params)
    problem, _, runtime_dtype = build_stiefel_problem(params)
    problem_fingerprint = stable_fingerprint(problem.instance_identity_payload())
    run_identity = _stiefel_run_identity(
        params,
        resolved_config,
        problem_fingerprint=problem_fingerprint,
        include_reference_solver=include_reference_solver,
        reference_need_opt=reference_need_opt,
    )
    if bool(params.get("visualize_only", False)):
        requested_record_algorithms = algorithms or None
        visual_state = load_visualize_only_comparison_artifacts(
            output_dir,
            algorithms=requested_record_algorithms,
            expected_run_identity=run_identity,
        )
        records = visual_state["records"]
        summaries = visual_state["summaries"]
        previous_result = visual_state["previous_result"]
        previous_algorithms = visual_state["stored_algorithms"]
        reference_objective = visual_state["metrics"].get("reference_objective")
        artifacts = visual_state["artifacts"]
        artifacts.update(
            _plot_stiefel_records(
                problem,
                records,
                previous_algorithms,
                output_dir,
                params,
                resolved_config,
                reference_objective=reference_objective,
            )
        )
        return build_visualize_only_benchmark_payload(
            previous_result=previous_result,
            summaries=summaries,
            artifacts=artifacts,
            requested_algorithms=requested_algorithms,
            algorithms=previous_algorithms,
        )
    validate_incremental_comparison_artifacts(output_dir, run_identity=run_identity)
    optimizer_params = _build_alm_params(params, resolved_config)
    optimizer_params["mapping_config"] = copy.deepcopy(params["mapping_config"])
    init_point = build_stiefel_initial_point(problem, params, runtime_dtype)

    reference_result = None
    reference_summary = None
    reference_objective = None
    reference_solver_time = None
    reference_solver_violation = None
    reference_solution_diagnostics = {"available": False}
    reference_cache_metadata = {
        "reference_cache_enabled": bool(params.get("reference_cache", True)),
        "reference_cache_hit": False,
        "reference_cache_path": None,
        "reference_cache_key": None,
        "reference_cache_load_time": 0.0,
        "reference_cached_solver_time": None,
    }
    if reference_need_opt:
        if params.get("verbose", False):
            print("Preparing StiefelIPOPT reference")
        reference_result, reference_cache_metadata = _prepare_stiefel_reference_result(
            problem,
            params,
            init_point,
            output_dir,
            problem_fingerprint=problem_fingerprint,
        )
        if reference_result.get("solution") is None and not bool(params.get("allow_missing_reference", False)):
            status = reference_result.get("status", "unknown")
            message = reference_result.get("message") or reference_result.get("error") or "no solution returned"
            raise RuntimeError(
                "StiefelIPOPT reference solve failed while reference_need_opt=True. "
                f"status={status!r}, message={message!r}. "
                "Set allow_missing_reference=True only for runs where a missing reference is intentional."
            )
        if params.get("verbose", False):
            if reference_cache_metadata.get("reference_cache_hit", False):
                print("Loaded StiefelIPOPT reference from cache")
            else:
                print("Computed StiefelIPOPT reference")
        reference_summary = _reference_summary(problem, reference_result)
        reference_objective = reference_summary.get("final_objective")
        reference_solver_time = reference_summary.get("total_wall_time")
        reference_solver_violation = reference_summary.get("final_full_violation")
        reference_solution_diagnostics = convex_solution_diagnostics(problem, reference_result.get("solution"))

    records = {}
    summaries = {}
    rows = []
    for algorithm in algorithms:
        if algorithm in STIEFEL_OPTIMIZER_ALGORITHMS:
            hom_map = None
            if algorithm in STIEFEL_HOM_OPTIMIZER_ALGORITHMS:
                hom_map = build_stiefel_hom_map(
                    problem,
                    params["mapping_config"][algorithm],
                    runtime_dtype,
                )
            record = run_algorithm(
                algorithm,
                problem,
                optimizer_params,
                hom_map,
                init_point,
            )
        elif algorithm in STIEFEL_NESTED_OPTIMIZERS:
            solver_params = _effective_stiefel_solver_params(params, resolved_config, algorithm)
            optimizer_params[algorithm] = solver_params
            record = execute_fixed_optimizer(
                STIEFEL_NESTED_OPTIMIZERS[algorithm](problem, params=solver_params),
                initial_point=init_point,
                verbose=bool(solver_params.get("verbose", False)),
                seed=int(params["seed"]),
            ).record
        else:
            raise ValueError(f"Unknown Stiefel comparison algorithm: {algorithm}")
        records[algorithm] = record
        summaries[algorithm] = _summarize_stiefel_iterations(problem, record, reference_objective)

    if records:
        artifacts, _, records, summaries = save_incremental_comparison_artifacts(
            output_dir,
            records=records,
            summaries=summaries,
            algorithm_order=algorithms,
            run_identity=run_identity,
            algorithm_configs={
                algorithm: _active_stiefel_algorithm_config(
                    params,
                    optimizer_params,
                    algorithm,
                )
                for algorithm in records
            },
            manifest_metadata={
                "config_schema": _STIEFEL_MAPPING_CONFIG_SCHEMA,
                "problem_family": "stiefel",
                "scale_label": scale_label(params),
                "reference_label": "IPOPT",
                "reference_objective": reference_objective,
            },
        )
        stored_algorithms = list(records.keys())
        if output_dir is None:
            active_mapping_configs = {
                algorithm: dict(params["mapping_config"][algorithm])
                for algorithm in stored_algorithms
                if algorithm in STIEFEL_HOM_OPTIMIZER_ALGORITHMS
            }
        else:
            active_manifest = load_incremental_comparison_manifest(
                output_dir,
                expected_run_identity=run_identity,
            )
            active_mapping_configs = read_method_mapping_configs(
                active_manifest,
                stored_algorithms,
                mapping_algorithms=STIEFEL_HOM_OPTIMIZER_ALGORITHMS,
            )
        artifacts.update(
            _plot_stiefel_records(
                problem,
                records,
                stored_algorithms,
                output_dir,
                params,
                resolved_config,
                reference_objective=reference_objective,
            )
        )
    else:
        artifacts = {}
        stored_algorithms = []
        active_mapping_configs = {}
    reference_cache_path = reference_cache_metadata.get("reference_cache_path")
    if reference_cache_path is not None:
        artifacts["reference_cache"] = artifact_ref(output_dir, reference_cache_path)
    if include_reference_solver and reference_summary is not None and reference_summary.get("final_objective") is not None:
        rows.append(_reference_solver_row(reference_solver_name, reference_summary))
    for algorithm in stored_algorithms:
        summary = summaries[algorithm]
        if algorithm in STIEFEL_NESTED_OPTIMIZERS and summary.get("iteration_unit") != "outer":
            # Retained records from earlier runs still contain the outer trace.
            summary.update(_summarize_stiefel_iterations(problem, records[algorithm], reference_objective))
        rows.append(
            make_single_instance_summary_row(
                route="iterative",
                method=algorithm,
                summary=summary,
                runtime_key="total_iter_time",
                **{key: summary[key] for key in ("status", "iteration_unit") if key in summary},
            )
        )
    comparison_summary_rows = summarize_comparison_rows_by_method(rows)
    comparison_views = build_comparison_views(rows, summary_rows=comparison_summary_rows)

    return build_benchmark_payload(
        objective=comparison_views["objective"],
        feasible=comparison_views["feasible"],
        artifacts=artifacts,
        problem_family="stiefel",
        scale_label=scale_label(params),
        algorithms=stored_algorithms,
        requested_algorithms=requested_algorithms,
        problem_config=copy.deepcopy(params["problem_config"]),
        problem_fingerprint=problem_fingerprint,
        reference_objective=reference_objective,
        reference_solver_time=reference_solver_time,
        reference_solver_violation=reference_solver_violation,
        reference_need_opt=reference_need_opt,
        reference_cache_enabled=reference_cache_metadata.get("reference_cache_enabled", False),
        reference_cache_hit=reference_cache_metadata.get("reference_cache_hit", False),
        reference_cache_path=artifact_ref(output_dir, reference_cache_path),
        reference_cache_load_time=reference_cache_metadata.get("reference_cache_load_time", 0.0),
        reference_cached_solver_time=reference_cache_metadata.get("reference_cached_solver_time"),
        reference_cached_opt_solver_time=reference_cache_metadata.get("reference_cached_opt_solver_time"),
        reference_solver_status=None if reference_summary is None else reference_summary.get("status"),
        reference_solver_equality_violation=None
        if reference_summary is None
        else reference_summary.get("final_equality_violation"),
        reference_solver_inequality_violation=None
        if reference_summary is None
        else reference_summary.get("final_inequality_violation"),
        reference_solution_diagnostics=reference_solution_diagnostics,
        mapping_configs=active_mapping_configs,
        results=summaries,
        instance_rows=comparison_views["instance_rows"],
        method_summary_rows=comparison_views["method_summary_rows"],
        comparison_rows=comparison_views["comparison_rows"],
        comparison_summary=comparison_views["comparison_summary"],
        comparison_summary_rows=comparison_views["comparison_summary_rows"],
        best_method=comparison_views["best_method"],
        seed=int(params["seed"]),
    )

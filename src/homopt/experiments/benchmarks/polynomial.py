"""High-dimensional SOS-polynomial gauge benchmarks."""

from __future__ import annotations

import numpy as np

from homopt.records.comparison import (
    build_comparison_views,
    summarize_comparison_rows_by_method,
)
from homopt.experiments.common.config import (
    align_outer_iterations_with_max_iterations,
    apply_alm_common_configs,
    apply_config_groups,
    merged,
    normalize_alm_common_config_groups,
    normalize_single_common_config,
    reject_algorithm_iteration_budget_keys,
    resolve_hom_mapping_config_groups,
)
from homopt.experiments.method_specs import (
    base_common_params,
    build_convex_penalty_method_kwargs,
    build_iterative_alm_family_params,
)
from homopt.experiments.common.reports import (
    constraint_violation_summary,
    make_single_instance_solver_row,
    summarize_single_problem_run_record,
)
from homopt.experiments.common.runtime import resolve_runtime
from homopt.experiments.common.single_problem import _ineq_algorithm_params
from homopt.mappings.gauge import GaugeMap
from homopt.optim import run_algorithm
from homopt.problems.convex import ConvexSOSPolynomialGaugeEqProblem, ConvexSOSPolynomialGaugeProblem
from homopt.records.artifacts import (
    build_benchmark_payload,
    load_incremental_comparison_manifest,
    save_incremental_comparison_artifacts,
    validate_incremental_comparison_artifacts,
)
from homopt.solvers import SOSPolynomialIPOPTSolver, solve_exact_result
from homopt.utils import cast_tensors_to_dtype, set_global_seed


_SUPPORTED_ALGORITHMS = ("Hom-PGD",)
_SOS_POLYNOMIAL_ALM_ALGORITHMS = (
    "Penalty",
    "Prox-Penalty",
    "ALM",
    "Prox-ALM",
    "Hom-ALM",
    "Prox-Hom-ALM",
)
_SOS_POLYNOMIAL_HOM_ALM_ALGORITHMS = frozenset({"Hom-ALM", "Prox-Hom-ALM"})
_DEFAULT_REPORT_FEASIBILITY_TOL = 1e-5
_SOS_POLYNOMIAL_MAPPING_CONFIG_SCHEMA = "sos_polynomial_method_owned_mapping_v4"
_DEFAULT_SOS_ALM_OUTER_COMMON = {
    "learning_rate": 2e-2,
    "outer_stepsize_rule": "constant",
    "outer_lr_decay": 1.0,
    "min_lr": 1e-8,
}
_DEFAULT_SOS_ALM_INNER_COMMON = {
    "inner_lr_decay": 1.0,
    "inner_min_lr": 1e-8,
}


def _sos_mapping_defaults(*, convergence_threshold):
    """Return complete, method-owned GaugeMap defaults for SOS benchmarks."""

    return {
        "hom_p_norm": 2,
        "smooth": False,
        "hom_map_smooth_scope": "all",
        "hom_map_smooth_tie_tol": 1e-7,
        "hom_map_smooth_temperature": 1e-4,
        "general_bisection_epsilon": convergence_threshold,
        "general_bisection_max_iterations": 80,
    }


def _active_algorithm_config(params, algorithm):
    """Return the complete optimizer and map provenance for one record."""

    active = {"optimizer": dict(params[algorithm])}
    mapping = (params.get("mapping_config") or {}).get(algorithm)
    if mapping is not None:
        active["mapping"] = dict(mapping)
    return active


def _active_configs_from_manifest(manifest, algorithms):
    entries = dict((manifest or {}).get("algorithm_configs") or {})
    return {
        algorithm: dict(entries[algorithm].get("effective_config") or {})
        for algorithm in algorithms
        if algorithm in entries
    }


def _active_mapping_configs_from_manifest(manifest, algorithms):
    active_configs = _active_configs_from_manifest(manifest, algorithms)
    return {
        algorithm: dict(config["mapping"])
        for algorithm, config in active_configs.items()
        if isinstance(config.get("mapping"), dict)
    }


def _resolve_sos_mapping_configs(
    *,
    algorithms,
    common_config,
    algorithm_config,
    mapping_config,
):
    """Resolve canonical, method-owned maps for SOS benchmarks."""

    normalized_common = normalize_single_common_config(common_config=common_config)
    resolution = resolve_hom_mapping_config_groups(
        algorithms=algorithms,
        common_config=normalized_common,
        algorithm_config=algorithm_config,
        mapping_config=mapping_config,
        defaults=_sos_mapping_defaults(
            convergence_threshold=normalized_common.get("convergence_threshold", 1e-6),
        ),
    )
    for resolved_mapping in resolution["mapping_config"].values():
        if resolved_mapping.get("general_bisection_max_iterations") is None:
            resolved_mapping["general_bisection_max_iterations"] = 80
    return resolution


def _resolve_algorithms(algorithms):
    effective = list(_SUPPORTED_ALGORITHMS if algorithms is None else algorithms)
    if not effective:
        raise ValueError("sos_polynomial_hompgd_benchmark requires Hom-PGD.")
    unsupported = sorted(set(effective) - set(_SUPPORTED_ALGORITHMS))
    if unsupported:
        raise ValueError(
            "SOS polynomial inequality instances currently support only Hom-PGD; "
            f"unsupported algorithms: {unsupported}."
        )
    if effective != ["Hom-PGD"]:
        raise ValueError("Hom-PGD must be requested exactly once for this single-method benchmark.")
    return effective


def _build_hom_map(
    problem,
    *,
    mapping_config,
    runtime_device,
    runtime_dtype,
):
    hom_p_norm = mapping_config["hom_p_norm"]
    if float(hom_p_norm) != 2.0:
        raise ValueError("ConvexSOSPolynomialGaugeProblem currently requires hom_p_norm=2.")
    mapping = GaugeMap(
        problem,
        p_norm=hom_p_norm,
        x_origin=problem.x_center,
        smooth=bool(mapping_config["smooth"]),
        smooth_scope=mapping_config["hom_map_smooth_scope"],
        smooth_tie_tol=mapping_config["hom_map_smooth_tie_tol"],
        smooth_temperature=mapping_config["hom_map_smooth_temperature"],
        general_bisection_epsilon=mapping_config["general_bisection_epsilon"],
        general_bisection_max_iterations=mapping_config["general_bisection_max_iterations"],
        general_bisection_initial_radius=problem.general_bisection_initial_radius,
        general_bisection_max_radius=problem.general_bisection_max_radius,
        general_bisection_expand_steps=problem.general_bisection_expand_steps,
    )
    mapping.to_device(runtime_device)
    return cast_tensors_to_dtype(mapping, runtime_dtype)


def _reference_result(
    problem,
    *,
    reference_solver,
    reference_solver_options,
    reference_solver_tee,
    reference_feasibility_tol,
):
    result = solve_exact_result(
        SOSPolynomialIPOPTSolver(problem),
        solver=reference_solver,
        solver_options=reference_solver_options,
        tee=reference_solver_tee,
        feasibility_tol=reference_feasibility_tol,
    )
    if (
        result.get("status") != "optimal"
        or result.get("solution") is None
        or result.get("objective") is None
        or not bool(result.get("feasible"))
    ):
        raise RuntimeError(
            "SOS-polynomial IPOPT reference failed; this benchmark does not silently downgrade "
            f"the requested reference solver. status={result.get('status')!r}, "
            f"violation={result.get('violation')!r}."
        )
    return result


def _run_sos_polynomial_benchmark(
    *,
    benchmark_name,
    algorithms,
    problem,
    params,
    hom_maps,
    initial_point,
    initial_point_mode,
    n_var,
    n_sos_constraints,
    seed,
    reference_need_opt,
    reference_solver,
    reference_solver_options,
    reference_solver_tee,
    reference_label,
    reference_feasibility_tol,
    output_dir,
):
    """Run, reference, and persist SOS-polynomial methods on one instance.

    The inequality-only and mixed-equality routes intentionally keep separate
    public entrypoints, but share this record/reference contract so their
    artifacts can be compared without schema drift.
    """

    report_feasibility_tol = float(params["common"].get("convergence_threshold", _DEFAULT_REPORT_FEASIBILITY_TOL))
    if report_feasibility_tol <= 0:
        report_feasibility_tol = _DEFAULT_REPORT_FEASIBILITY_TOL

    run_identity = {
        "config_schema": _SOS_POLYNOMIAL_MAPPING_CONFIG_SCHEMA,
        "benchmark": benchmark_name,
        "problem": problem.prob_para,
        "common_config": params["common"],
        "runtime": {"device": str(problem.device), "dtype": str(problem.dtype)},
        "reference": {
            "need_opt": bool(reference_need_opt),
            "solver": str(reference_solver),
            "label": str(reference_label or "IPOPT"),
            "solver_options": dict(reference_solver_options or {}),
            "feasibility_tol": reference_feasibility_tol,
        },
    }
    validate_incremental_comparison_artifacts(output_dir, run_identity=run_identity)

    reference = None
    reference_payload = {}
    reference_objective = None
    if reference_need_opt:
        reference = _reference_result(
            problem,
            reference_solver=reference_solver,
            reference_solver_options=reference_solver_options,
            reference_solver_tee=reference_solver_tee,
            reference_feasibility_tol=reference_feasibility_tol,
        )
        reference_split = constraint_violation_summary(problem, reference["solution"])
        reference_full_violation = reference_split.get("final_full_violation", reference.get("violation"))
        reference_objective = float(reference["objective"])
        reference_payload = {
            "reference_label": str(reference_label or "IPOPT"),
            "reference_objective": reference_objective,
            "reference_solution": np.asarray(reference["solution"], dtype=float).reshape(-1).tolist(),
            "reference_solver_time": reference.get("runtime_total"),
            "reference_solver_violation": reference_full_violation,
            "reference_solver_equality_violation": reference_split.get("final_equality_violation"),
            "reference_solver_inequality_violation": reference_split.get("final_inequality_violation"),
            "reference_solver_status": reference.get("status"),
            "reference_solver_requested": str(reference_solver),
            "reference_solver_used": reference.get("extras", {}).get("solver", str(reference_solver)),
            "reference_solver_options": reference.get("extras", {}).get("solver_options", {}),
            "reference_solver_provenance": "SOSPolynomialIPOPTSolver",
        }

    hom_maps = dict(hom_maps or {})
    records = {}
    summaries = {}
    for algorithm in algorithms:
        record = run_algorithm(
            algorithm,
            problem,
            params,
            hom_map=hom_maps.get(algorithm),
            init_point=initial_point,
        )
        record["algorithm_config"] = _active_algorithm_config(params, algorithm)
        records[algorithm] = record
        summaries[algorithm] = summarize_single_problem_run_record(
            problem,
            record,
            reference_objective=reference_objective,
            include_total_iter_time=True,
        )
    primary_algorithm = algorithms[0]
    artifacts, iterative_views, active_records, active_summaries = save_incremental_comparison_artifacts(
        output_dir,
        records=records,
        summaries=summaries,
        algorithm_order=algorithms,
        run_identity=run_identity,
        algorithm_configs={
            algorithm: _active_algorithm_config(params, algorithm)
            for algorithm in algorithms
        },
        manifest_metadata={
            "config_schema": _SOS_POLYNOMIAL_MAPPING_CONFIG_SCHEMA,
            "problem_family": problem.name,
            "n_var": int(n_var),
            "reference_label": reference_payload.get("reference_label"),
            "reference_objective": reference_objective,
            "reference_solver_status": reference_payload.get("reference_solver_status"),
        },
    )
    active_algorithms = list(active_records)
    if output_dir is None:
        active_algorithm_configs = {
            algorithm: _active_algorithm_config(params, algorithm)
            for algorithm in active_algorithms
        }
        active_mapping_configs = {
            algorithm: dict(params["mapping_config"][algorithm])
            for algorithm in active_algorithms
            if algorithm in params.get("mapping_config", {})
        }
    else:
        manifest = load_incremental_comparison_manifest(
            output_dir,
            expected_run_identity=run_identity,
        )
        active_algorithm_configs = _active_configs_from_manifest(manifest, active_algorithms)
        active_mapping_configs = _active_mapping_configs_from_manifest(manifest, active_algorithms)
    primary_summary = active_summaries[primary_algorithm]
    comparison_views = iterative_views
    if reference is not None:
        solver_row = make_single_instance_solver_row(
            method=reference_payload["reference_label"],
            objective=reference_objective,
            violation=reference_payload["reference_solver_violation"],
            runtime_total=reference_payload["reference_solver_time"],
            feasibility_tol=report_feasibility_tol,
            status=reference_payload["reference_solver_status"],
            full_violation=reference_payload["reference_solver_violation"],
            equality_violation=reference_payload["reference_solver_equality_violation"],
            inequality_violation=reference_payload["reference_solver_inequality_violation"],
            solver=reference_payload["reference_solver_used"],
        )
        comparison_rows = [solver_row, *iterative_views["comparison_rows"]]
        comparison_views = build_comparison_views(
            comparison_rows,
            summary_rows=summarize_comparison_rows_by_method(comparison_rows),
        )

    return build_benchmark_payload(
        objective=comparison_views["objective"],
        feasible=comparison_views["feasible"],
        artifacts=artifacts,
        algorithm=primary_algorithm,
        algorithms=active_algorithms,
        results=active_summaries,
        algorithm_configs=active_algorithm_configs,
        problem_family=problem.name,
        problem_config=problem.prob_para,
        n_var=int(n_var),
        n_sos_constraints=int(n_sos_constraints),
        seed=int(seed),
        initialization={"mode": initial_point_mode, "point": initial_point_mode},
        mapping_configs=active_mapping_configs,
        feasibility_tolerance=report_feasibility_tol,
        final_objective=primary_summary["final_objective"],
        final_violation=primary_summary["final_violation"],
        final_full_violation=primary_summary.get("final_full_violation"),
        final_inequality_violation=primary_summary.get("final_inequality_violation"),
        final_equality_violation=primary_summary.get("final_equality_violation"),
        iterations=int(primary_summary["iterations"]),
        reference_need_opt=bool(reference_need_opt),
        **reference_payload,
        instance_rows=comparison_views["instance_rows"],
        method_summary_rows=comparison_views["method_summary_rows"],
        comparison_rows=comparison_views["comparison_rows"],
        comparison_summary=comparison_views["comparison_summary"],
        comparison_summary_rows=comparison_views["comparison_summary_rows"],
        best_method=comparison_views["best_method"],
    )


def sos_polynomial_hompgd_benchmark(
    algorithms=None,
    common_config=None,
    algorithm_config=None,
    mapping_config=None,
    seed=2026,
    n_var=8,
    n_sos_constraints=1,
    constraint_center_radius=0.25,
    strict_slater_margin=1.0,
    max_iterations=300,
    max_running_time=60.0,
    learning_rate=3e-2,
    stepsize_rule="constant",
    lr_decay=1.0,
    min_lr=1e-8,
    reference_need_opt=True,
    reference_solver="ipopt",
    reference_solver_options=None,
    reference_solver_tee=False,
    reference_label="IPOPT",
    reference_feasibility_tol=1e-6,
    output_dir=None,
    device="cpu",
    dtype="float64",
):
    """Run Hom-PGD on a deterministic intersection of SOS-convex polynomial sets.

    The instance is intentionally Hom-PGD-only: it exercises the general
    gauge bisection and its implicit boundary VJP, while it does not expose
    an x-space projection or LMO required by the ordinary PGD/FW routes.
    When ``reference_need_opt`` is true, IPOPT is required and failure is
    reported rather than replaced by another solver.
    """

    algorithms = _resolve_algorithms(algorithms)
    n_var = int(n_var)
    if n_var < 2:
        raise ValueError("n_var must be at least 2 for the SOS polynomial benchmark.")
    n_sos_constraints = int(n_sos_constraints)
    if n_sos_constraints <= 0:
        raise ValueError("n_sos_constraints must be positive.")
    reference_feasibility_tol = float(reference_feasibility_tol)
    if reference_feasibility_tol < 0:
        raise ValueError("reference_feasibility_tol must be nonnegative.")

    set_global_seed(seed)
    runtime_device, runtime_dtype = resolve_runtime(device, dtype, default_device="cpu")
    reject_algorithm_iteration_budget_keys(algorithm_config, context="algorithm_config")
    mapping_resolution = _resolve_sos_mapping_configs(
        algorithms=algorithms,
        common_config=common_config,
        algorithm_config=algorithm_config,
        mapping_config=mapping_config,
    )
    params = _ineq_algorithm_params(
        seed=seed,
        max_iterations=max_iterations,
        max_running_time=max_running_time,
        learning_rate=learning_rate,
        stepsize_rule=stepsize_rule,
        lr_decay=lr_decay,
        min_lr=min_lr,
        common_config=mapping_resolution["common_config"],
    )
    params = apply_config_groups(
        params,
        algorithm_config=mapping_resolution["algorithm_config"],
    )
    params["mapping_config"] = mapping_resolution["mapping_config"]
    initial_point_mode = str(params["common"].get("initial_point_mode", "gauge_center")).lower()
    if initial_point_mode not in {"gauge_center", "zero"}:
        raise ValueError(
            "SOS polynomial Hom-PGD uses the documented strict-Slater gauge center; "
            f"unsupported initial_point_mode: {initial_point_mode!r}."
        )

    problem = ConvexSOSPolynomialGaugeProblem(
        nvar=n_var,
        seed=seed,
        n_sos_constraints=n_sos_constraints,
        constraint_center_radius=constraint_center_radius,
        strict_slater_margin=strict_slater_margin,
        dtype=runtime_dtype,
        device=runtime_device,
    )
    hom_maps = {"Hom-PGD": _build_hom_map(
        problem,
        mapping_config=params["mapping_config"]["Hom-PGD"],
        runtime_device=runtime_device,
        runtime_dtype=runtime_dtype,
    )}
    return _run_sos_polynomial_benchmark(
        benchmark_name="sos_polynomial_hompgd_benchmark",
        algorithms=algorithms,
        problem=problem,
        params=params,
        hom_maps=hom_maps,
        initial_point=problem.x_center.unsqueeze(0),
        initial_point_mode=initial_point_mode,
        n_var=n_var,
        n_sos_constraints=n_sos_constraints,
        seed=seed,
        reference_need_opt=reference_need_opt,
        reference_solver=reference_solver,
        reference_solver_options=reference_solver_options,
        reference_solver_tee=reference_solver_tee,
        reference_label=reference_label,
        reference_feasibility_tol=reference_feasibility_tol,
        output_dir=output_dir,
    )


def _resolve_sos_polynomial_alm_algorithms(algorithms):
    effective = list(_SOS_POLYNOMIAL_ALM_ALGORITHMS if algorithms is None else algorithms)
    if not effective:
        raise ValueError("sos_polynomial_homalm_benchmark requires at least one ALM-family algorithm.")
    unsupported = sorted(set(effective) - set(_SOS_POLYNOMIAL_ALM_ALGORITHMS))
    if unsupported:
        raise ValueError(
            "SOS polynomial equality instances support only the registered ALM-family methods; "
            f"unsupported algorithms: {unsupported}."
        )
    if len(set(effective)) != len(effective):
        raise ValueError("SOS polynomial equality benchmark algorithms must be unique.")
    return effective


def _sos_polynomial_alm_params(
    *,
    seed,
    max_iterations,
    max_running_time,
    learning_rate,
    stepsize_rule,
    lr_decay,
    min_lr,
    inner_iterations,
    common_config,
    outer_common,
    inner_solver_common,
    algorithm_config,
):
    """Build all x-space and homomorphic ALM-family configurations.

    The method builders are shared with ConvexEq.  This benchmark owns only
    the SOS problem geometry and the common fixed-inner schedule.
    """

    effective_common_config = normalize_single_common_config(common_config=common_config)
    common = merged(
        base_common_params(
            seed,
            max_iterations,
            max_running_time,
            learning_rate,
            stepsize_rule,
            lr_decay,
            min_lr,
        ),
        effective_common_config,
    )
    effective_max_iterations = int(common["max_iterations"])
    requested_outer_common = align_outer_iterations_with_max_iterations(
        outer_common,
        max_iterations=effective_max_iterations,
    )
    normalized_outer_common, normalized_inner_solver_common = normalize_alm_common_config_groups(
        outer_common=requested_outer_common,
        inner_solver_common=inner_solver_common,
    )
    effective_outer_common = merged(_DEFAULT_SOS_ALM_OUTER_COMMON, normalized_outer_common)
    effective_inner_solver_common = merged(_DEFAULT_SOS_ALM_INNER_COMMON, normalized_inner_solver_common)
    alm_common = merged(merged(common, effective_outer_common), effective_inner_solver_common)
    x_space_kwargs = build_convex_penalty_method_kwargs(
        alm_common,
        outer_iterations=effective_max_iterations,
        inner_iterations=int(inner_iterations),
        dual_learning_rate=1.0,
        proximal_space="x",
    )
    x_space_kwargs.update(
        penalty_coef=5.0,
        penalty_growth=2.0,
        max_penalty=500.0,
        max_dual=1000.0,
    )
    hom_space_kwargs = build_convex_penalty_method_kwargs(
        alm_common,
        outer_iterations=effective_max_iterations,
        inner_iterations=int(inner_iterations),
        dual_learning_rate=1.0,
        proximal_space="z",
    )
    hom_space_kwargs.update(
        penalty_coef=5.0,
        penalty_growth=2.0,
        max_penalty=500.0,
        max_dual=1000.0,
    )
    shared_inner = {
        "inner_learning_rate": alm_common["learning_rate"],
        "inner_stopping_rule": "fixed",
        "check_first_order_lagrangian_gap": False,
        "return_best_violation": False,
    }
    params = {
        "common": common,
        **build_iterative_alm_family_params(
            alm_common,
            x_space_kwargs=x_space_kwargs,
            hom_space_kwargs={**hom_space_kwargs, "hom_map_gradient": "explicit"},
            shared_overrides=shared_inner,
        ),
    }
    params = apply_alm_common_configs(
        params,
        outer_common=effective_outer_common,
        inner_solver_common=effective_inner_solver_common,
    )
    params = apply_config_groups(params, algorithm_config=algorithm_config)
    return params


def sos_polynomial_homalm_benchmark(
    algorithms=None,
    common_config=None,
    outer_common=None,
    inner_solver_common=None,
    algorithm_config=None,
    mapping_config=None,
    seed=2026,
    n_var=8,
    n_sos_constraints=1,
    constraint_center_radius=0.25,
    strict_slater_margin=1.0,
    max_iterations=20,
    inner_iterations=100,
    max_running_time=60.0,
    learning_rate=2e-2,
    stepsize_rule="constant",
    lr_decay=1.0,
    min_lr=1e-8,
    reference_need_opt=True,
    reference_solver="ipopt",
    reference_solver_options=None,
    reference_solver_tee=False,
    reference_label="IPOPT",
    reference_feasibility_tol=1e-6,
    output_dir=None,
    device="cpu",
    dtype="float64",
):
    """Compare ALM-family methods on SOS inequalities plus a linear equality.

    The x-space methods dualize both constraint types. Hom-ALM variants map
    the nonlinear inequality and reserve their dual state for the equality.
    IPOPT remains a required reference when ``reference_need_opt`` is true.
    """

    algorithms = _resolve_sos_polynomial_alm_algorithms(algorithms)
    n_var = int(n_var)
    if n_var < 2:
        raise ValueError("n_var must be at least 2 for the SOS polynomial benchmark.")
    n_sos_constraints = int(n_sos_constraints)
    if n_sos_constraints <= 0:
        raise ValueError("n_sos_constraints must be positive.")
    reference_feasibility_tol = float(reference_feasibility_tol)
    if reference_feasibility_tol < 0:
        raise ValueError("reference_feasibility_tol must be nonnegative.")

    set_global_seed(seed)
    runtime_device, runtime_dtype = resolve_runtime(device, dtype, default_device="cpu")
    reject_algorithm_iteration_budget_keys(algorithm_config, context="algorithm_config")
    mapping_resolution = _resolve_sos_mapping_configs(
        algorithms=algorithms,
        common_config=common_config,
        algorithm_config=algorithm_config,
        mapping_config=mapping_config,
    )
    params = _sos_polynomial_alm_params(
        seed=seed,
        max_iterations=max_iterations,
        max_running_time=max_running_time,
        learning_rate=learning_rate,
        stepsize_rule=stepsize_rule,
        lr_decay=lr_decay,
        min_lr=min_lr,
        inner_iterations=inner_iterations,
        common_config=mapping_resolution["common_config"],
        outer_common=outer_common,
        inner_solver_common=inner_solver_common,
        algorithm_config=mapping_resolution["algorithm_config"],
    )
    params["mapping_config"] = mapping_resolution["mapping_config"]
    initial_point_mode = str(params["common"].get("initial_point_mode", "gauge_center")).lower()
    if initial_point_mode not in {"gauge_center", "zero"}:
        raise ValueError(
            "SOS polynomial ALM-family methods share the gauge center so "
            "equality dual updates are exercised; unsupported initial_point_mode: "
            f"{initial_point_mode!r}."
        )

    problem = ConvexSOSPolynomialGaugeEqProblem(
        nvar=n_var,
        seed=seed,
        n_sos_constraints=n_sos_constraints,
        constraint_center_radius=constraint_center_radius,
        strict_slater_margin=strict_slater_margin,
        dtype=runtime_dtype,
        device=runtime_device,
    )
    hom_maps = {
        algorithm: _build_hom_map(
            problem,
            mapping_config=params["mapping_config"][algorithm],
            runtime_device=runtime_device,
            runtime_dtype=runtime_dtype,
        )
        for algorithm in algorithms
        if algorithm in _SOS_POLYNOMIAL_HOM_ALM_ALGORITHMS
    }
    return _run_sos_polynomial_benchmark(
        benchmark_name="sos_polynomial_homalm_benchmark",
        algorithms=algorithms,
        problem=problem,
        params=params,
        hom_maps=hom_maps,
        initial_point=problem.x_center.unsqueeze(0),
        initial_point_mode=initial_point_mode,
        n_var=n_var,
        n_sos_constraints=n_sos_constraints,
        seed=seed,
        reference_need_opt=reference_need_opt,
        reference_solver=reference_solver,
        reference_solver_options=reference_solver_options,
        reference_solver_tee=reference_solver_tee,
        reference_label=reference_label,
        reference_feasibility_tol=reference_feasibility_tol,
        output_dir=output_dir,
    )


__all__ = ["sos_polynomial_homalm_benchmark", "sos_polynomial_hompgd_benchmark"]

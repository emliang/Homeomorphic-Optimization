"""Reporting and figure replay for completed convex comparisons."""

from __future__ import annotations

from time import perf_counter

import numpy as np

from homopt.records.artifacts import (
    artifact_ref,
    build_benchmark_payload,
    build_visualize_only_benchmark_payload,
    load_visualize_only_comparison_artifacts,
    ordered_algorithm_subset,
)
from homopt.records.comparison import (
    build_comparison_views,
    summarize_comparison_rows_by_method,
)
from homopt.experiments.common.reports import (
    convex_solution_diagnostics,
    constraint_violation_summary,
    make_single_instance_solver_row,
)
from homopt.viz import save_comparison_visualizations


def plot_convex_comparison(
    *,
    problem,
    records,
    output_dir,
    enabled,
    prefix,
    plot_algorithm_order,
    reference_objective,
    reference_label,
    method_labels,
    violation_y_min,
    show_convergence_legend,
):
    """Render already computed records, without running optimization."""

    if not enabled or output_dir is None:
        return {}, 0.0
    start = perf_counter()
    artifacts = save_comparison_visualizations(
        problem=problem,
        records=records,
        algorithms=ordered_algorithm_subset(list(records), plot_algorithm_order),
        output_dir=output_dir,
        prefix=prefix,
        reference_objective=reference_objective,
        reference_label=reference_label,
        method_labels=method_labels,
        violation_y_min=violation_y_min,
        show_convergence_legend=show_convergence_legend,
    )
    return artifacts, perf_counter() - start


def replay_convex_comparison(
    *,
    problem,
    output_dir,
    requested_algorithm_filter,
    requested_algorithms,
    plot_algorithm_order,
    run_identity,
    visualize,
    prefix,
    reference_label,
    method_labels,
    violation_y_min,
    show_convergence_legend,
):
    """Load one committed comparison and optionally regenerate its figures."""

    state = load_visualize_only_comparison_artifacts(
        output_dir,
        algorithms=requested_algorithm_filter,
        plot_algorithm_order=plot_algorithm_order,
        expected_run_identity=run_identity,
    )
    metrics = state["metrics"]
    plots, _ = plot_convex_comparison(
        problem=problem,
        records=state["records"],
        output_dir=output_dir,
        enabled=visualize,
        prefix=prefix,
        plot_algorithm_order=state["plot_algorithms"],
        reference_objective=metrics.get("reference_objective"),
        reference_label=metrics.get("reference_label") or reference_label or "ConvexSolver",
        method_labels=method_labels,
        violation_y_min=violation_y_min,
        show_convergence_legend=show_convergence_legend,
    )
    return build_visualize_only_benchmark_payload(
        previous_result=state["previous_result"],
        summaries=state["summaries"],
        artifacts={**state["artifacts"], **plots},
        requested_algorithms=requested_algorithms,
        algorithms=state["stored_algorithms"],
    )


def build_convex_comparison_payload(
    *,
    problem,
    reference,
    records,
    summaries,
    comparison_views,
    artifacts,
    requested_algorithms,
    plot_algorithm_order,
    method_labels,
    reference_label,
    include_reference_solver,
    reference_need_opt,
    reference_cache,
    scale_label,
    problem_type,
    output_dir,
    reference_context_time,
    visualization_time,
    active_mapping_configs,
    origin_method,
    seed,
):
    """Assemble reference diagnostics, timing, and views from completed method records."""

    active_algorithms = list(records)
    obj_opt = reference["objective_opt"]
    solver_time = reference["solver_time"]
    solver_violation = reference["solver_violation"]
    ip_solver_time = reference["ip_solver_time"]
    effective_reference_label = reference.get("reference_label") or reference_label or "ConvexSolver"
    resolved_reference_cache_path = reference.get("reference_cache_path")
    if include_reference_solver is None:
        include_reference_solver = problem_type == "socp_eq" and reference_need_opt
    reference_solver_split = constraint_violation_summary(problem, reference["x_opt"])
    reference_solution_diagnostics = convex_solution_diagnostics(problem, reference["x_opt"])
    reference_solver_full_violation = reference_solver_split.get("final_full_violation", solver_violation)
    if include_reference_solver and obj_opt is not None:
        solver_row = make_single_instance_solver_row(
            method="ConvexSolver",
            objective=obj_opt,
            violation=reference_solver_full_violation,
            runtime_total=solver_time,
            total_wall_time=solver_time,
            status=reference.get("reference_solver_status"),
            full_violation=reference_solver_full_violation,
            equality_violation=reference_solver_split.get("final_equality_violation"),
            inequality_violation=reference_solver_split.get("final_inequality_violation"),
        )
        comparison_rows = [solver_row, *comparison_views["comparison_rows"]]
        comparison_summary_rows = summarize_comparison_rows_by_method(comparison_rows)
        comparison_views = build_comparison_views(comparison_rows, summary_rows=comparison_summary_rows)

    return build_benchmark_payload(
        objective=comparison_views["objective"],
        feasible=comparison_views["feasible"],
        artifacts=artifacts,
        algorithms=active_algorithms,
        requested_algorithms=requested_algorithms,
        plot_algorithm_order=plot_algorithm_order,
        method_labels=dict(method_labels or {}),
        reference_label=effective_reference_label,
        reference_label_requested=reference.get("reference_label_requested", reference_label),
        reference_solver_requested=reference.get("reference_solver_requested"),
        reference_solver_used=reference.get("reference_solver_used"),
        reference_solver_attempts=reference.get("reference_solver_attempts"),
        reference_solver_fallback_used=reference.get("reference_solver_fallback_used"),
        reference_solver_status=reference.get("reference_solver_status"),
        reference_solver_feasibility_tol=reference.get("reference_solver_feasibility_tol"),
        reference_solver_provenance=reference.get("reference_solver_provenance"),
        reference_origin_solver_provenance=reference.get("reference_origin_solver_provenance"),
        scale_label=scale_label,
        problem_type=problem_type,
        reference_objective=obj_opt,
        reference_solver_time=solver_time,
        reference_solver_violation=reference_solver_full_violation,
        reference_need_opt=reference_need_opt,
        reference_solver_equality_violation=reference_solver_split.get("final_equality_violation"),
        reference_solver_inequality_violation=reference_solver_split.get("final_inequality_violation"),
        reference_solution_diagnostics=reference_solution_diagnostics,
        reference_ip_time=ip_solver_time,
        reference_context_time=reference_context_time,
        reference_opt_solver_time=solver_time,
        reference_origin_solver_time=ip_solver_time,
        reference_origin_time=ip_solver_time,
        reference_origin_method=origin_method,
        reference_cache_enabled=reference_cache,
        reference_cache_hit=reference.get("reference_cache_hit", False),
        reference_cache_path=artifact_ref(output_dir, resolved_reference_cache_path),
        reference_cache_load_time=reference.get("reference_cache_load_time", 0.0),
        reference_cached_opt_solver_time=reference.get("cached_solver_time"),
        reference_cached_origin_solver_time=reference.get("cached_ip_solver_time"),
        visualization_time=visualization_time,
        timing_breakdown={
            "algorithm_iteration_time_by_method": {
                name: summaries[name].get("total_iter_time")
                for name in active_algorithms
                if name in summaries
            },
            "algorithm_wall_time_by_method": {
                name: summaries[name].get("total_wall_time")
                for name in active_algorithms
                if name in summaries
            },
            "algorithm_initial_transform_time_by_method": {
                name: summaries[name].get("initial_transform_time")
                for name in active_algorithms
                if name in summaries and summaries[name].get("initial_transform_time") is not None
            },
            "algorithm_final_transform_time_by_method": {
                name: summaries[name].get("final_transform_time")
                for name in active_algorithms
                if name in summaries and summaries[name].get("final_transform_time") is not None
            },
            "cvxpy_reference_opt_time": solver_time,
            "cvxpy_reference_origin_time": ip_solver_time
            if origin_method in {"ip", "central_ip", "geometric_central_ip", "analytical_ip"}
            else None,
            "reference_origin_method": origin_method,
            "reference_origin_time": ip_solver_time,
            "reference_cache_load_time": reference.get("reference_cache_load_time", 0.0),
            "reference_context_time": reference_context_time,
            "visualization_time": visualization_time,
        },
        reference_origin=np.asarray(reference["x_origin"]).reshape(-1).tolist() if reference["x_origin"] is not None else None,
        hom_origin_constraints=reference["hom_origin_constraints"],
        reference_origin_equality_violation=reference["x_origin_eq_violation"],
        mapping_configs=active_mapping_configs,
        results=summaries,
        instance_rows=comparison_views["instance_rows"],
        method_summary_rows=comparison_views["method_summary_rows"],
        comparison_rows=comparison_views["comparison_rows"],
        comparison_summary=comparison_views["comparison_summary"],
        comparison_summary_rows=comparison_views["comparison_summary_rows"],
        best_method=comparison_views["best_method"],
        seed=seed,
    )

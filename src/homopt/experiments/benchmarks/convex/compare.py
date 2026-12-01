"""Convex comparison orchestration: prepare, execute, persist, and report."""

from __future__ import annotations

from time import perf_counter
from homopt.records.artifacts import (
    artifact_ref,
    load_incremental_comparison_manifest,
    read_method_mapping_configs,
    save_incremental_comparison_artifacts,
    validate_incremental_comparison_artifacts,
)
from homopt.experiments.common.config import (
    merged,
    normalize_single_common_config,
    normalize_single_problem_config,
    reject_algorithm_iteration_budget_keys,
    resolve_hom_mapping_config_groups,
)
from homopt.experiments.method_specs import base_common_params
from homopt.experiments.common.naming import labeled_artifact_prefix
from homopt.experiments.common.convex_reference import (
    build_convex_problem,
    build_convex_problem_config,
    normalize_convex_problem_type,
    prepare_convex_reference_context,
)
from homopt.experiments.common.reports import summarize_single_problem_run_record
from homopt.experiments.common.runtime import resolve_runtime
from homopt.optim import run_algorithm
from homopt.optim.registry import MAP_DEPENDENT_ALGORITHMS, requires_hom_map
from homopt.utils import set_global_seed

from .setup import (
    _CONVEX_MAPPING_CONFIG_SCHEMA,
    _active_algorithm_config,
    _build_method_hom_map,
    _convex_mapping_defaults,
    _default_convex_algorithms,
    _materialize_selected_convex_algorithm_params,
    _reject_inert_first_order_common_config,
    _resolve_single_problem_initial_point,
    _shared_identity_common_config,
)
from .reports import (
    build_convex_comparison_payload,
    plot_convex_comparison,
    replay_convex_comparison,
)


def convex_algorithm_comparison(
    algorithms=None,
    outer_common=None,
    inner_solver_common=None,
    common_config=None,
    problem_config=None,
    algorithm_config=None,
    mapping_config=None,
    problem_type="socp",
    seed=2025,
    expr_id=0,
    n_var=10,
    n_linear_cons=1,
    n_soc_cons=1,
    n_qua_cons=0,
    n_lin_eq=0,
    x_lower=-5.0,
    x_upper=5.0,
    margin_scale=0.1,
    anchor_interior_ratio=0.8,
    objective_quadratic_type="diagonal",
    constraint_quadratic_type="diagonal",
    quad_diag_lower=1e-2,
    quad_diag_upper=1.0,
    low_rank_quad_ridge=1e-2,
    obj="quad",
    max_iterations=200,
    max_running_time=30,
    learning_rate=1e-2,
    stepsize_rule="adaptive",
    lr_decay=0.999,
    min_lr=1e-6,
    initial_point_mode="gauge_center",
    acceleration_method="none",
    acceleration_space="z",
    momentum=0.0,
    verbose=False,
    verbose_interval=50,
    include_reference_solver=None,
    reference_need_opt=True,
    reference_cache=True,
    reference_cache_path=None,
    reference_solver="auto",
    reference_solver_options=None,
    reference_solver_time_limit_sec=None,
    reference_solver_verbose=False,
    hom_origin_constraints="full",
    hom_origin_ip_mode="ip",
    hom_origin_ip_eps=1e-3,
    hom_origin=None,
    output_dir=None,
    device=None,
    dtype=None,
    visualize=False,
    visualize_only=False,
    visualization_prefix=None,
    plot_algorithm_order=None,
    method_labels=None,
    reference_label=None,
    show_convergence_legend=True,
    scale_label=None,
):
    """Package-owned convex comparison runner for SOCP and SOCP-EQ instances."""

    del expr_id
    requested_algorithm_filter = None if algorithms is None else list(algorithms)
    problem_type = normalize_convex_problem_type(problem_type)
    if algorithms is None:
        algorithms = _default_convex_algorithms(problem_type)
    algorithms = list(algorithms)
    requested_algorithms = list(algorithms)
    normalized_common_config = normalize_single_common_config(
        common_config=common_config,
    )
    _reject_inert_first_order_common_config(
        normalized_common_config,
        algorithms=algorithms,
    )
    set_global_seed(seed)
    runtime_device, runtime_dtype = resolve_runtime(device, dtype, default_device="cpu")
    reject_algorithm_iteration_budget_keys(algorithm_config, context="algorithm_config")
    effective_problem_config = normalize_single_problem_config(
        problem_config=problem_config,
    )
    is_eq = problem_type == "socp_eq"
    has_override_equality = bool(
        effective_problem_config
        and effective_problem_config.get("A_eq") is not None
        and effective_problem_config.get("b_eq") is not None
    )
    if is_eq and int(n_lin_eq or 0) <= 0 and not has_override_equality:
        n_lin_eq = 1
    config = build_convex_problem_config(
        seed=seed,
        n_var=n_var,
        n_linear_cons=n_linear_cons,
        n_soc_cons=n_soc_cons,
        n_qua_cons=n_qua_cons,
        n_lin_eq=n_lin_eq,
        obj=obj,
        x_lower=x_lower,
        x_upper=x_upper,
        margin_scale=margin_scale,
        anchor_interior_ratio=anchor_interior_ratio,
        objective_quadratic_type=objective_quadratic_type,
        constraint_quadratic_type=constraint_quadratic_type,
        quad_diag_lower=quad_diag_lower,
        quad_diag_upper=quad_diag_upper,
        low_rank_quad_ridge=low_rank_quad_ridge,
        explicit_config=effective_problem_config,
    )
    problem = build_convex_problem(
        config=config,
        runtime_device=runtime_device,
        runtime_dtype=runtime_dtype,
        problem_type=problem_type,
    )

    base_common = base_common_params(
        seed,
        max_iterations,
        max_running_time,
        learning_rate,
        stepsize_rule,
        lr_decay,
        min_lr,
    )
    preliminary_common = merged(base_common, normalized_common_config)
    mapping_resolution = resolve_hom_mapping_config_groups(
        algorithms=algorithms,
        common_config=normalized_common_config,
        algorithm_config=algorithm_config,
        mapping_config=mapping_config,
        defaults=_convex_mapping_defaults(
            convergence_threshold=preliminary_common["convergence_threshold"],
        ),
    )
    effective_algorithm_config = mapping_resolution["algorithm_config"]
    common = merged(
        {
            **base_common,
            "initial_point_mode": initial_point_mode,
            "acceleration_method": acceleration_method,
            "acceleration_space": acceleration_space,
            "momentum": momentum,
            "verbose": verbose,
            "verbose_interval": verbose_interval,
        },
        mapping_resolution["common_config"],
    )
    effective_initial_point_mode = common.get("initial_point_mode", initial_point_mode)
    effective_visualize = bool(common.get("visualize", visualize))
    params = _materialize_selected_convex_algorithm_params(
        algorithms=algorithms,
        common=common,
        prob={
            "obj": obj,
            "seed": seed,
            "n_var": n_var,
            "n_linear_cons": n_linear_cons,
            "n_qua_cons": n_qua_cons,
            "n_soc_cons": n_soc_cons,
            "n_lin_eq": n_lin_eq,
            "x_lower": x_lower,
            "x_upper": x_upper,
            "margin_scale": margin_scale,
            "anchor_interior_ratio": anchor_interior_ratio,
            "objective_quadratic_type": objective_quadratic_type,
            "constraint_quadratic_type": constraint_quadratic_type,
            "quad_diag_lower": quad_diag_lower,
            "quad_diag_upper": quad_diag_upper,
            "low_rank_quad_ridge": low_rank_quad_ridge,
        },
        mapping_config=mapping_resolution["mapping_config"],
        problem_config=effective_problem_config,
        algorithm_config=effective_algorithm_config,
        outer_common=outer_common,
        inner_solver_common=inner_solver_common,
        is_eq=is_eq,
    )
    effective_visualization_prefix = labeled_artifact_prefix(
        problem_type,
        {"scale_label": scale_label},
        explicit_prefix=visualization_prefix,
    )

    if include_reference_solver is True:
        reference_need_opt = True
    run_identity = {
        "config_schema": _CONVEX_MAPPING_CONFIG_SCHEMA,
        "benchmark": "convex_algorithm_comparison",
        "problem_type": problem_type,
        "problem_config": config,
        "common_config": _shared_identity_common_config(params["common"]),
        "runtime": {"device": str(runtime_device), "dtype": str(runtime_dtype)},
        "initialization": {
            "mode": effective_initial_point_mode,
            "hom_origin": hom_origin,
            "hom_origin_constraints": hom_origin_constraints,
            "hom_origin_ip_mode": hom_origin_ip_mode,
            "hom_origin_ip_eps": hom_origin_ip_eps,
        },
        "reference": {
            "include_reference_solver": include_reference_solver,
            "need_opt": reference_need_opt,
            "solver": reference_solver,
            "solver_options": reference_solver_options,
            "solver_time_limit_sec": reference_solver_time_limit_sec,
            "solver_verbose": reference_solver_verbose,
        },
    }

    if visualize_only:
        return replay_convex_comparison(
            problem=problem,
            output_dir=output_dir,
            requested_algorithm_filter=requested_algorithm_filter,
            requested_algorithms=algorithms,
            plot_algorithm_order=plot_algorithm_order,
            run_identity=run_identity,
            visualize=effective_visualize,
            prefix=effective_visualization_prefix,
            reference_label=reference_label,
            method_labels=method_labels,
            violation_y_min=float(common["convergence_threshold"]),
            show_convergence_legend=show_convergence_legend,
        )

    validate_incremental_comparison_artifacts(output_dir, run_identity=run_identity)
    if verbose and reference_need_opt:
        print("Preparing ConvexSolver reference")
    reference_context_start = perf_counter()
    reference = prepare_convex_reference_context(
        problem,
        need_opt=reference_need_opt,
        ip_mode=hom_origin_ip_mode,
        ip_eps=hom_origin_ip_eps,
        hom_origin_constraints=hom_origin_constraints,
        hom_origin=hom_origin,
        reference_solver=reference_solver,
        reference_solver_options=reference_solver_options,
        reference_solver_time_limit_sec=reference_solver_time_limit_sec,
        reference_solver_verbose=reference_solver_verbose,
        reference_label=reference_label,
        output_dir=output_dir,
        cache_reference=reference_cache,
        reference_cache_path=reference_cache_path,
    )
    reference_context_time = perf_counter() - reference_context_start
    if verbose and reference_need_opt:
        if reference.get("reference_cache_hit", False):
            print("Loaded ConvexSolver reference from cache")
        else:
            print("Computed ConvexSolver reference")
    obj_opt = reference["objective_opt"]
    ip_solver_time = reference["ip_solver_time"]
    origin_method = reference.get("origin_method", str(hom_origin_ip_mode))
    effective_reference_label = (
        reference.get("reference_label") or reference_label or "ConvexSolver"
    )
    init_point = _resolve_single_problem_initial_point(
        problem,
        reference,
        effective_initial_point_mode,
        seed=seed,
    )

    records = {}
    summaries = {}
    for algorithm in algorithms:
        hom_map = None
        if requires_hom_map(algorithm):
            hom_map = _build_method_hom_map(
                problem,
                reference,
                params["mapping_config"][algorithm],
                runtime_device=runtime_device,
                runtime_dtype=runtime_dtype,
            )
        record = run_algorithm(
            algorithm,
            problem,
            params,
            hom_map=hom_map,
            init_point=init_point,
        )
        if str(algorithm).startswith("Hom-") or str(algorithm).startswith("Prox-Hom-"):
            record["initial_ip_time"] = ip_solver_time
        records[algorithm] = record
        summaries[algorithm] = summarize_single_problem_run_record(
            problem,
            record,
            reference_objective=obj_opt,
            include_total_iter_time=True,
        )

    artifacts, comparison_views, records, summaries = save_incremental_comparison_artifacts(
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
            "config_schema": _CONVEX_MAPPING_CONFIG_SCHEMA,
            "problem_type": problem_type,
            "scale_label": scale_label,
            "reference_label": effective_reference_label,
            "reference_label_requested": reference_label,
            "reference_solver_requested": reference.get("reference_solver_requested"),
            "reference_solver_used": reference.get("reference_solver_used"),
            "reference_solver_provenance": reference.get("reference_solver_provenance"),
            "reference_objective": obj_opt,
        },
    )
    active_algorithms = list(records)
    if output_dir is None:
        active_mapping_configs = {
            algorithm: dict(params["mapping_config"][algorithm])
            for algorithm in active_algorithms
            if requires_hom_map(algorithm)
        }
    else:
        active_manifest = load_incremental_comparison_manifest(
            output_dir,
            expected_run_identity=run_identity,
        )
        active_mapping_configs = read_method_mapping_configs(
            active_manifest,
            active_algorithms,
            mapping_algorithms=MAP_DEPENDENT_ALGORITHMS,
        )
    resolved_reference_cache_path = reference.get("reference_cache_path")
    if resolved_reference_cache_path is not None:
        artifacts["reference_cache"] = artifact_ref(output_dir, resolved_reference_cache_path)
    plot_artifacts, visualization_time = plot_convex_comparison(
        problem=problem,
        records=records,
        output_dir=output_dir,
        enabled=effective_visualize,
        prefix=effective_visualization_prefix,
        plot_algorithm_order=plot_algorithm_order,
        reference_objective=obj_opt,
        reference_label=effective_reference_label,
        method_labels=method_labels,
        violation_y_min=float(common["convergence_threshold"]),
        show_convergence_legend=show_convergence_legend,
    )
    artifacts.update(plot_artifacts)
    return build_convex_comparison_payload(
        problem=problem,
        reference=reference,
        records=records,
        summaries=summaries,
        comparison_views=comparison_views,
        artifacts=artifacts,
        requested_algorithms=requested_algorithms,
        plot_algorithm_order=plot_algorithm_order,
        method_labels=method_labels,
        reference_label=reference_label,
        include_reference_solver=include_reference_solver,
        reference_need_opt=reference_need_opt,
        reference_cache=reference_cache,
        scale_label=scale_label,
        problem_type=problem_type,
        output_dir=output_dir,
        reference_context_time=reference_context_time,
        visualization_time=visualization_time,
        active_mapping_configs=active_mapping_configs,
        origin_method=origin_method,
        seed=seed,
    )

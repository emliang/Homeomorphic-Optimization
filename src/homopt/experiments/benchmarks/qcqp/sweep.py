"""QCQP INN experiment and sensitivity sweep benchmarks."""

from __future__ import annotations

from pathlib import Path

from homopt.records.artifacts import artifact_mapping, artifact_ref, artifact_root, build_benchmark_payload, save_json, save_table_artifacts
from homopt.records.comparison import comparison_metric_source
from homopt.experiments.common.config import deep_merged, require_explicit_config
from .reports import load_qcqp_inn_record, summarize_qcqp_sweep_rows
from .setup import normalize_qcqp_sweep_cases, normalize_qcqp_train_config
from .training import (
    _build_qcqp_inn_case_context,
    _prepare_qcqp_inn_training_context,
    _resolve_qcqp_num_test_instance,
    _sample_qcqp_inn_test_instances,
)
from .inn_pgd import (
    _print_qcqp_instance_metrics,
    _save_qcqp_ipopt_comparison_summary,
    qcqp_inn_comparison,
)
from homopt.viz.inn_training import save_qcqp_sensitivity_convergence_visualizations


_QCQP_COMPARISON_OPTION_KEYS = (
    "retrain",
    "visualize",
    "visualize_instance_idx",
    "visualize_mdh_mapping",
    "convergence_reference_objective",
    "convergence_reference_objectives",
    "show_convergence_legend",
    "violation_y_min",
    "plot_case_convergence",
    "plot_objective_gap",
    "plot_gap_plus_violation",
    "plot_runtime_summary",
    "lagrangian_baselines",
    "lagrangian_baseline_config",
    "compare_ipopt_baseline",
    "ipopt_solver_name",
    "ipopt_options",
)


def _qcqp_comparison_options(params):
    """Select only method/report controls consumed after case materialization."""

    return {
        key: params[key]
        for key in _QCQP_COMPARISON_OPTION_KEYS
        if key in params
    }


def inn_training_benchmark(
    seed=2025,
    n_samples=16,
    batch_size=4,
    total_iteration=4,
    max_iterations=None,
    problem_config=None,
    model_config=None,
    optimizer_config=None,
    train_config=None,
    evaluation_config=None,
    visualize=False,
    visualize_mdh_mapping=False,
    output_dir=None,
    device=None,
    dtype=None,
):
    """Package-native INN training smoke with artifact output."""

    model_config = require_explicit_config(model_config, "model_config")
    optimizer_config = require_explicit_config(optimizer_config, "optimizer_config")
    train_args = normalize_qcqp_train_config(
        n_samples=n_samples,
        batch_size=batch_size,
        total_iteration=total_iteration,
        train_config=train_config,
    )
    scientific_problem_config = dict(problem_config or {})
    n_var = int(scientific_problem_config.pop("n_var", 2))
    n_qua_cons = int(scientific_problem_config.pop("n_qua_cons", 1))
    n_linear_cons = int(scientific_problem_config.pop("n_linear_cons", 0))
    if "seed" in scientific_problem_config:
        raise ValueError("inn_training_benchmark seed must be set at the top level, not in problem_config.")
    params = {
        "seed": seed,
        "n_var": n_var,
        "n_qua_cons": n_qua_cons,
        "n_linear_cons": n_linear_cons,
        "num_test_instance": 1,
        "max_iterations": 5 if max_iterations is None else int(max_iterations),
        "problem_config": scientific_problem_config,
        "model_config": model_config,
        "optimizer_config": optimizer_config,
        "train_config": train_args,
        "evaluation_config": evaluation_config,
        "retrain": True,
        "visualize": visualize,
        "visualize_mdh_mapping": visualize_mdh_mapping,
        "lagrangian_baselines": [],
        "compare_ipopt_baseline": False,
        "output_dir": output_dir,
        "device": device,
        "dtype": dtype,
    }
    return qcqp_inn_experiment(**params)


def _apply_qcqp_sensitivity_override(case_params, sweep_name, sweep_value):
    # A sensitivity case must start from the untouched base configuration.  A
    # shallow copy would share ``model_config`` / ``optimizer_config`` with
    # later cases and make one sweep dimension leak into the next.
    params = deep_merged({}, case_params)
    model_sweeps = {
        "num_layer": int,
        "h_dim": int,
        "w_penalty": float,
        "w_distortion": float,
        "w_lipschitz": float,
        "lr": float,
    }
    optimizer_sweeps = {
        "projection_convergence_tol": float,
        "projection_feasibility_tol": float,
        "initial_latent_mode": str,
        "initial_latent_radius": float,
        "learning_rate": float,
        "momentum": float,
        "opt": str,
        "stepsize_rule": str,
    }
    if sweep_name in model_sweeps:
        params.setdefault("model_config", {})
        params["model_config"][sweep_name] = model_sweeps[sweep_name](sweep_value)
    elif sweep_name in optimizer_sweeps:
        params.setdefault("optimizer_config", {})
        params["optimizer_config"][sweep_name] = optimizer_sweeps[sweep_name](sweep_value)
    else:
        raise ValueError(f"Unsupported sensitivity sweep: {sweep_name}")
    return params


def _qcqp_sensitivity_case_tag(sweep_name, sweep_value):
    value = str(sweep_value).replace("/", "_")
    return f"{sweep_name}_{value}"


def _save_qcqp_sweep_summary(output_dir, rows):
    _, json_path, csv_path, _ = save_table_artifacts(
        output_dir,
        base_name="high_dim_sweep_summary",
        rows=rows,
        fieldnames=[
            "n_var",
            "n_qua_cons",
            "max_iterations",
            "objective",
            "feasible",
            "final_violation",
            "iterations",
            "output_dir",
        ],
    )
    return json_path, csv_path


def qcqp_inn_experiment(
    run_high_dim_sweep=False,
    high_dim_sweep_cases=None,
    high_dim_max_iter_factor=10,
    compare_ipopt_baseline=False,
    output_dir=None,
    **qcqp_params,
):
    """Run either a single QCQP INN case or a high-dimensional sweep."""

    if "config" in qcqp_params:
        raise ValueError(
            "QCQP INN no longer accepts 'config'; use problem_config, model_config, "
            "optimizer_config, and train_config."
        )
    ipopt_solver_name = str(qcqp_params.pop("ipopt_solver_name", "ipopt"))
    ipopt_options = dict(qcqp_params.pop("ipopt_options", {}) or {})
    qcqp_params = _resolve_qcqp_num_test_instance(qcqp_params)

    if not bool(run_high_dim_sweep):
        case_context = _build_qcqp_inn_case_context(output_dir, qcqp_params)
        instance_batch = _sample_qcqp_inn_test_instances(case_context)
        payload = qcqp_inn_comparison(
            output_dir=output_dir,
            case_context=case_context,
            instance_batch=instance_batch,
            compare_ipopt_baseline=bool(compare_ipopt_baseline),
            ipopt_solver_name=ipopt_solver_name,
            ipopt_options=ipopt_options,
            **_qcqp_comparison_options(qcqp_params),
        )
        if output_dir is not None:
            _print_qcqp_instance_metrics(
                output_dir,
                int(qcqp_params.get("num_test_instance", 1)),
                feasibility_tol=float(qcqp_params["evaluation_config"]["feasibility_tol"]),
            )
        return payload

    factor = int(high_dim_max_iter_factor)
    sweep_cases = normalize_qcqp_sweep_cases(high_dim_sweep_cases)
    case_plan = []
    for n_var, n_qua_cons in sweep_cases:
        case_max_iterations = n_var * factor
        case_name = f"nvar_{n_var}_nqua_{n_qua_cons}"
        case_out = Path(output_dir) / case_name if output_dir is not None else None
        case_params = {
            **qcqp_params,
            "n_var": n_var,
            "n_qua_cons": n_qua_cons,
            "max_iterations": case_max_iterations,
        }
        case_context = _build_qcqp_inn_case_context(case_out, case_params)
        case_plan.append((case_name, case_out, case_params, case_max_iterations, case_context))

    print("[qcqp-compare] high-dim sweep train phase")
    for case_name, case_out, case_params, _, case_context in case_plan:
        print(f"[qcqp-compare] train case={case_name} output={case_out}")
        _prepare_qcqp_inn_training_context(case_context)

    rows = []
    compare_rows = []
    print("[qcqp-compare] high-dim sweep test phase")
    for case_name, case_out, case_params, case_max_iterations, case_context in case_plan:
        test_params = {**case_params, "retrain": False}
        instance_batch = _sample_qcqp_inn_test_instances(case_context)
        print(f"[qcqp-compare] case={case_name} max_iterations={case_max_iterations} output={case_out}")
        payload = qcqp_inn_comparison(
            output_dir=case_out,
            case_context=case_context,
            instance_batch=instance_batch,
            compare_ipopt_baseline=bool(compare_ipopt_baseline),
            ipopt_solver_name=ipopt_solver_name,
            ipopt_options=ipopt_options,
            **_qcqp_comparison_options(test_params),
        )
        if case_out is not None:
            _print_qcqp_instance_metrics(
                case_out,
                int(test_params.get("num_test_instance", 1)),
                feasibility_tol=float(test_params["evaluation_config"]["feasibility_tol"]),
            )
        if bool(compare_ipopt_baseline):
            case_compare_rows = list(
                comparison_metric_source(payload).get("ipopt_comparison_rows") or []
            )
            compare_rows.extend(case_compare_rows)
            for compare_row in case_compare_rows:
                print(
                    "[qcqp-compare] INN-PGD vs IPOPT | "
                    f"paired_feasible={compare_row['paired_feasible_count']}/{compare_row['n_samples']} "
                    f"inn_obj_mean={compare_row['inn_pgd_obj_mean']} "
                    f"inn_batch_time_per_instance={compare_row['inn_pgd_runtime_est_mean']}s "
                    f"| ipopt_obj_mean={compare_row['ipopt_obj_mean']} "
                    f"ipopt_mean_solve_time={compare_row['ipopt_runtime_mean']}s "
                    f"ipopt_success={compare_row['ipopt_success_rate']:.2f} "
                    f"inn_feas={compare_row['inn_pgd_feasibility_rate']:.2f}"
                )
        metrics = comparison_metric_source(payload)
        row = {
            "n_var": int(test_params["n_var"]),
            "n_qua_cons": int(test_params["n_qua_cons"]),
            "max_iterations": case_max_iterations,
            "objective": payload.get("objective"),
            "feasible": payload.get("feasible"),
            "final_violation": metrics.get("final_violation"),
            "iterations": metrics.get("iterations"),
            "output_dir": None if case_out is None else str(case_out),
        }
        rows.append(row)
        print(
            f"[qcqp-compare] done case={case_name} "
            f"obj={row['objective']} feasible={row['feasible']} "
            f"vio={row['final_violation']}"
        )

    summary_json, summary_csv = _save_qcqp_sweep_summary(output_dir, rows)
    compare_json = compare_csv = None
    if compare_rows:
        compare_json, compare_csv = _save_qcqp_ipopt_comparison_summary(output_dir, compare_rows)
    sweep_summary = summarize_qcqp_sweep_rows(rows)
    artifacts = artifact_mapping(
        output_dir,
        sweep_summary_json=summary_json,
        sweep_summary_csv=summary_csv,
        ipopt_comparison_json=compare_json,
        ipopt_comparison_csv=compare_csv,
    )
    return build_benchmark_payload(
        objective=sweep_summary["objective"],
        feasible=sweep_summary["feasible"],
        artifacts=artifacts,
        cases=rows,
        num_cases=sweep_summary["num_cases"],
        num_feasible_cases=sweep_summary["num_feasible_cases"],
        failed_case_count=sweep_summary["failed_case_count"],
    )


def qcqp_inn_sensitivity_sweep(
    sensitivity_sweeps,
    output_dir=None,
    **base_params,
):
    """Run QCQP INN comparison over a small set of parameter sweeps."""

    if "config" in base_params:
        raise ValueError(
            "QCQP INN no longer accepts 'config'; use problem_config, model_config, "
            "optimizer_config, and train_config."
        )
    artifact_dir = artifact_root(output_dir)
    base_params = _resolve_qcqp_num_test_instance(base_params)
    sweep_results = {}
    artifacts = {}
    for sweep_name, values in dict(sensitivity_sweeps).items():
        sweep_results[sweep_name] = []
        sweep_cases = []
        case_plan = []
        for value in values:
            case_params = _apply_qcqp_sensitivity_override(base_params, sweep_name, value)
            tag = _qcqp_sensitivity_case_tag(sweep_name, value)
            case_output_dir = Path(output_dir) / sweep_name / tag if output_dir is not None else None
            case_context = _build_qcqp_inn_case_context(case_output_dir, case_params)
            case_plan.append((value, tag, case_output_dir, case_params, case_context))
        print(f"[qcqp-sensitivity] train phase sweep={sweep_name}")
        training_contexts = {}
        for _, tag, _, _, case_context in case_plan:
            training_contexts.setdefault(str(case_context["save_dir"]), (tag, case_context))
        for tag, case_context in training_contexts.values():
            print(
                f"[qcqp-sensitivity] train cache={tag} "
                f"save_dir={case_context['save_dir']}"
            )
            _prepare_qcqp_inn_training_context(case_context)
        print(f"[qcqp-sensitivity] test phase sweep={sweep_name}")
        for value, tag, case_output_dir, case_params, case_context in case_plan:
            test_params = {**case_params, "retrain": False}
            instance_batch = _sample_qcqp_inn_test_instances(case_context)
            result = qcqp_inn_comparison(
                output_dir=case_output_dir,
                case_context=case_context,
                instance_batch=instance_batch,
                **_qcqp_comparison_options(test_params),
            )
            result_metrics = comparison_metric_source(result)
            sweep_cases.append(
                {
                    "label": f"{sweep_name}={value}",
                    "value": value,
                    "tag": tag,
                    "record": None if case_output_dir is None else load_qcqp_inn_record(case_output_dir),
                }
            )
            sweep_results[sweep_name].append(
                {
                    "tag": tag,
                    "value": value,
                    "objective": result.get("objective"),
                    "final_violation": result_metrics.get("final_violation"),
                    "feasible": result.get("feasible"),
                    "iterations": result_metrics.get("iterations"),
                    "output_dir": None if case_output_dir is None else str(case_output_dir),
                }
            )
        if bool(base_params.get("visualize", False)) and artifact_dir is not None and int(base_params.get("n_var", 0)) == 2:
            artifacts.update(
                save_qcqp_sensitivity_convergence_visualizations(
                    output_dir,
                    artifact_dir,
                    sweep_name=sweep_name,
                    cases=sweep_cases,
                    n_samples=int(base_params.get("num_test_instance", 1)),
                    visualize_instance_idx=base_params.get("visualize_instance_idx", 0),
                    show_convergence_legend=base_params.get("show_convergence_legend", True),
                    violation_y_min=base_params.get("violation_y_min", 1e-8),
                    plot_objective_gap=base_params.get("plot_objective_gap", True),
                    plot_gap_plus_violation=base_params.get("plot_gap_plus_violation", True),
                    plot_runtime_summary=base_params.get("plot_runtime_summary", True),
                )
            )

    if artifact_dir is not None:
        summary_path = save_json(artifact_dir / "qcqp_sensitivity_summary.json", sweep_results)
        artifacts["summary"] = artifact_ref(output_dir, summary_path)

    flat_cases = [case for cases in sweep_results.values() for case in cases]
    feasible_count = sum(bool(case.get("feasible")) for case in flat_cases)
    return build_benchmark_payload(
        objective=None,
        feasible=bool(flat_cases) and feasible_count == len(flat_cases),
        artifacts=artifacts,
        sweeps=sweep_results,
        num_cases=len(flat_cases),
        num_feasible_cases=feasible_count,
        failed_case_count=len(flat_cases) - feasible_count,
    )


__all__ = ["inn_training_benchmark", "qcqp_inn_experiment", "qcqp_inn_sensitivity_sweep"]

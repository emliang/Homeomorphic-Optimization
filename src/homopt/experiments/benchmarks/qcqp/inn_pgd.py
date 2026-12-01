"""QCQP INN single-case comparison benchmark."""

from __future__ import annotations

import numpy as np
import torch

from homopt.records.artifacts import (
    artifact_mapping,
    artifact_ref,
    build_benchmark_payload,
    load_incremental_comparison_artifacts,
    load_incremental_comparison_manifest,
    save_incremental_comparison_artifacts,
    save_json,
    save_table_artifacts,
)
from .reports import (
    QCQP_INN_METHOD_NAME,
    evaluate_qcqp_instance_decision,
    evaluate_qcqp_instance_decisions,
    extract_qcqp_inn_instance_metrics_from_record,
    load_qcqp_inn_instance_metrics,
    summarize_qcqp_inn_record,
)
from homopt.records.comparison import timing_extras_from_iter_time
from homopt.experiments.common.inn_baselines import (
    INN_LAGRANGIAN_BASELINE_ORDER,
    build_inn_lagrangian_method_params,
    normalize_inn_lagrangian_baselines,
    run_inn_lagrangian_baseline,
)
from .training import (
    _load_or_train_qcqp_inn_case,
    _merge_instance_visualization_artifacts,
    _visualize_instance_indices,
)
from homopt.experiments.common.runtime import final_or_nan, trajectory_dim
from homopt.experiments.common.reports import summarize_single_problem_run_record
from homopt.experiments.common.splits import verify_disjoint_instance_split
from homopt.optim import INNPGDOptimizer, execute_parametric_optimizer
from homopt.problems import bind_problem_instance
from homopt.solvers import QCQPSolver, solve_exact_result
from homopt.utils import stable_fingerprint
from homopt.viz.inn_training import save_inn_training_visualizations, save_qcqp_2d_comparison_visualizations


_QCQP_INN_CONFIG_SCHEMA = "qcqp_method_owned_config_v4"
_QCQP_IPOPT_METHOD_NAME = "IPOPT"


def _qcqp_inn_run_identity(
    *,
    seed,
    problem_args,
    runtime_device,
    runtime_dtype,
    instance_batch,
):
    """Return the immutable state shared by every active QCQP method record."""

    return {
        "benchmark": "qcqp_inn_comparison",
        "config_schema": _QCQP_INN_CONFIG_SCHEMA,
        "seed": int(seed),
        "problem_config": problem_args,
        "runtime": {"device": str(runtime_device), "dtype": str(runtime_dtype)},
        "test_instances": {
            "inputs": instance_batch.inputs,
            "objectives": instance_batch.objectives,
        },
    }


def _qcqp_inn_warm_start_config(*, model_args, train_args, optimizer_args):
    """Describe the learned-map state used to initialize iterative baselines."""

    return {
        "model_config": dict(model_args),
        "training_config": dict(train_args),
        "initialization": {
            "initial_latent_mode": str(optimizer_args.get("initial_latent_mode", "center")),
            "initial_latent_radius": float(optimizer_args.get("initial_latent_radius", 1.0)),
        },
    }


def _require_compatible_retained_lagrangian_records(
    output_dir,
    *,
    run_identity,
    selected_lagrangian_baselines,
    warm_start_config,
    retrain,
):
    """Prevent retained baselines from silently using an obsolete INN warm start.

    QCQP ALM/Penalty baselines start from the current INN prediction.  They are
    therefore not independent of the learned-map configuration.  A partial
    rerun may retain them only when it reuses the verified same checkpoint;
    otherwise every dependent baseline must be rerun in the same request.
    """

    if output_dir is None:
        return
    try:
        manifest = load_incremental_comparison_manifest(
            output_dir,
            expected_run_identity=run_identity,
        )
    except FileNotFoundError:
        return

    selected = set(selected_lagrangian_baselines)
    retained = [
        method
        for method in INN_LAGRANGIAN_BASELINE_ORDER
        if method in dict(manifest.get("records") or {}) and method not in selected
    ]
    if not retained:
        return

    current_fingerprint = stable_fingerprint(warm_start_config)
    configurations = dict(manifest.get("algorithm_configs") or {})
    incompatible = []
    for method in retained:
        effective = dict(configurations.get(method, {}).get("effective_config") or {})
        initialization = dict(effective.get("initialization") or {})
        if initialization.get("inn_warm_start_fingerprint") != current_fingerprint:
            incompatible.append(method)

    if bool(retrain):
        incompatible = retained
    if incompatible:
        reason = (
            "retrain=True may replace the learned INN warm start"
            if bool(retrain)
            else "the INN model/train/initialization configuration changed"
        )
        raise ValueError(
            "Cannot retain QCQP iterative baseline records "
            f"{sorted(incompatible)!r}: {reason}. "
            "Include every listed method in lagrangian_baselines so it is rerun, "
            "or use a fresh output directory."
        )


def _active_qcqp_iterative_rows(summaries):
    """Materialize active iterative-baseline rows from manifest summaries."""

    fields = (
        "n_samples",
        "objective_mean",
        "violation_mean",
        "violation_max",
        "feasibility_rate",
        "runtime_mean",
        "runtime_total",
        "iterations_mean",
        "feasibility_tol",
    )
    rows = []
    for method, summary in dict(summaries or {}).items():
        if method not in INN_LAGRANGIAN_BASELINE_ORDER:
            continue
        row = {"method": method}
        row.update({key: summary.get(key) for key in fields})
        rows.append(row)
    return rows


def _save_qcqp_ipopt_comparison_summary(output_dir, rows):
    _, json_path, csv_path, _ = save_table_artifacts(
        output_dir,
        base_name="qcqp_inn_pgd_ipopt_comparison",
        rows=rows,
        fieldnames=[
            "n_var",
            "n_qua_cons",
            "n_samples",
            "feasibility_tol",
            "paired_feasible_count",
            "inn_pgd_method",
            "inn_pgd_obj_mean",
            "inn_pgd_runtime_est_mean",
            "inn_pgd_feasibility_rate",
            "ipopt_method",
            "ipopt_obj_mean",
            "ipopt_runtime_mean",
            "ipopt_runtime_total",
            "ipopt_success_rate",
        ],
    )
    return json_path, csv_path


def _save_qcqp_ipopt_instance_rows(output_dir, rows):
    fields = [
        "index",
        "status",
        "objective",
        "runtime",
        "feasible",
        "max_violation",
        "solver_reported_feasible",
        "solver_reported_max_violation",
        "solver_status",
    ]
    report_rows = [
        {field: row.get(field) for field in fields}
        for row in rows
    ]
    _, json_path, csv_path, _ = save_table_artifacts(
        output_dir,
        base_name="qcqp_inn_pgd_ipopt_instances",
        rows=report_rows,
        fieldnames=fields,
        json_key="ipopt_instance_json",
        csv_key="ipopt_instance_csv",
    )
    return json_path, csv_path


def _save_qcqp_iterative_baseline_summary(output_dir, rows):
    _, json_path, csv_path, _ = save_table_artifacts(
        output_dir,
        base_name="qcqp_iterative_baseline_comparison",
        rows=rows,
        fieldnames=[
            "method",
            "n_samples",
            "feasibility_tol",
            "objective_mean",
            "violation_mean",
            "violation_max",
            "feasibility_rate",
            "runtime_mean",
            "runtime_total",
            "iterations_mean",
        ],
        json_key="iterative_baseline_json",
        csv_key="iterative_baseline_csv",
    )
    return json_path, csv_path


def _print_qcqp_instance_metrics(output_dir, n_samples, *, feasibility_tol):
    rows = load_qcqp_inn_instance_metrics(
        output_dir,
        n_samples,
        feasibility_tol=feasibility_tol,
    )
    if not rows:
        return
    est_runtime = rows[0]["runtime_est"]
    total_runtime = est_runtime * n_samples if n_samples > 0 and np.isfinite(est_runtime) else float("nan")
    print(f"[qcqp-compare] instance metrics (n_samples={n_samples}, total_runtime={total_runtime:.3f}s)")
    for row in rows:
        objective = row["objective"]
        objective_text = "unavailable" if objective is None else f"{objective:.6f}"
        print(
            f"  inst={row['index']:02d} | objective={objective_text} "
            f"| violation={row['violation']:.3e} | feasible={row['feasible']} "
            f"| runtime_est={row['runtime_est']:.3f}s"
        )


def _run_qcqp_ipopt_baseline(problem, instance_batch, case_params):
    solver_name = str(case_params.get("ipopt_solver_name", "ipopt"))
    solver_options = dict(case_params.get("ipopt_options", {}))
    feasibility_tol = float(case_params["evaluation_config"]["feasibility_tol"])
    rows = []
    n_samples = len(instance_batch)
    for idx in range(n_samples):
        bound_problem = bind_problem_instance(problem, instance_batch.get_instance(idx))
        solver = QCQPSolver(bound_problem.prob_para)
        result = solve_exact_result(
            solver,
            solve_config={
                "solve_type": "opt",
                "solver": solver_name,
                "options": solver_options,
            },
        )
        extras = result.get("extras", {})
        solution = result.get("solution")
        if solution is None:
            evaluated = {
                "objective": result.get("objective"),
                "violation": float("inf"),
                "feasible": False,
            }
        else:
            evaluated = evaluate_qcqp_instance_decision(
                problem,
                instance_batch.get_instance(idx),
                solution,
                feasibility_tol=feasibility_tol,
                index=idx,
            )
        stored_solution = solution
        if torch.is_tensor(stored_solution):
            stored_solution = stored_solution.detach().cpu().numpy()
        elif stored_solution is not None:
            stored_solution = np.asarray(stored_solution, dtype=float)
        rows.append(
            {
                "index": idx,
                "status": str(result.get("status")),
                "solution": stored_solution,
                "objective": evaluated.get("objective"),
                "runtime": float(result.get("runtime_total", float("nan"))),
                "feasible": bool(evaluated["feasible"]),
                "max_violation": float(evaluated["violation"]),
                "solver_reported_feasible": result.get("feasible"),
                "solver_reported_max_violation": result.get("violation"),
                "solver_status": str(extras.get("solver_status")) if extras.get("solver_status") is not None else None,
            }
        )
    return rows


def _summarize_qcqp_ipopt_comparison(
    case_params,
    *,
    ipopt_rows,
    inn_record,
):
    """Compare final objectives on the common feasible subset of the shared batch."""

    n_samples = int(case_params["num_test_instance"])
    feasibility_tol = float(case_params["evaluation_config"]["feasibility_tol"])
    final_metrics = inn_record.get("final_instance_metrics") or []
    expected_indices = list(range(n_samples))
    if (
        [row.get("index") for row in final_metrics] != expected_indices
        or [row.get("index") for row in ipopt_rows] != expected_indices
    ):
        raise ValueError("QCQP objective comparison requires aligned final metrics for the shared test batch.")
    inn_rows = extract_qcqp_inn_instance_metrics_from_record(
        inn_record,
        n_samples,
        feasibility_tol=feasibility_tol,
    )
    ipopt_success = [r.get("status") == "optimal" and r.get("feasible", False) for r in ipopt_rows]
    paired_objectives = [
        (inn["objective"], ipopt["objective"])
        for inn, ipopt, success in zip(inn_rows, ipopt_rows, ipopt_success)
        if inn["feasible"]
        and success
        and inn["objective"] is not None
        and ipopt.get("objective") is not None
        and np.isfinite(ipopt["objective"])
    ]
    inn_obj_mean, ipopt_obj_mean = (
        np.mean(paired_objectives, axis=0).tolist() if paired_objectives else (None, None)
    )
    inn_rt = [r["runtime_est"] for r in inn_rows if np.isfinite(r.get("runtime_est", np.nan))]
    ip_rt = [r["runtime"] for r in ipopt_rows if np.isfinite(r.get("runtime", np.nan))]
    return {
        "n_var": int(case_params["n_var"]),
        "n_qua_cons": int(case_params["n_qua_cons"]),
        "n_samples": n_samples,
        "feasibility_tol": feasibility_tol,
        "paired_feasible_count": len(paired_objectives),
        "inn_pgd_method": QCQP_INN_METHOD_NAME,
        "inn_pgd_obj_mean": inn_obj_mean,
        "inn_pgd_runtime_est_mean": float(np.mean(inn_rt)) if inn_rt else None,
        "inn_pgd_feasibility_rate": float(np.mean([1.0 if r.get("feasible", False) else 0.0 for r in inn_rows])) if inn_rows else 0.0,
        "ipopt_method": _QCQP_IPOPT_METHOD_NAME,
        "ipopt_obj_mean": ipopt_obj_mean,
        "ipopt_runtime_mean": float(np.mean(ip_rt)) if ip_rt else None,
        "ipopt_runtime_total": float(np.sum(ip_rt)) if ip_rt else None,
        "ipopt_success_rate": float(np.mean(ipopt_success)) if ipopt_success else 0.0,
    }


def _ipopt_reference_objectives(ipopt_rows):
    objectives = []
    for row in ipopt_rows:
        value = row.get("objective") if row.get("status") == "optimal" and row.get("feasible", False) else None
        objectives.append(float("nan") if value is None else float(value))
    return objectives


def _reference_objective_for_instance(reference_objective, reference_objectives, instance_idx):
    if reference_objective is not None:
        return reference_objective
    if reference_objectives is None:
        return None
    if int(instance_idx) >= len(reference_objectives):
        return None
    value = reference_objectives[int(instance_idx)]
    if value is None:
        return None
    value = float(value)
    return value if np.isfinite(value) else None


def _qcqp_baseline_init_point(problem, generator):
    dtype = getattr(problem, "dtype", getattr(generator, "dtype", torch.float32))
    device = getattr(problem, "device", getattr(generator, "device", torch.device("cpu")))
    x0 = getattr(generator, "fixed_x0", None)
    if x0 is None:
        return torch.zeros(1, problem.nvar, device=device, dtype=dtype)
    return torch.as_tensor(x0, device=device, dtype=dtype).view(1, -1)


def _qcqp_inn_initial_latent(problem, input_params, *, mode="center", radius=1.0, seed=None):
    dtype = getattr(problem, "dtype", torch.float32)
    device = getattr(problem, "device", torch.device("cpu"))
    mode = str(mode or "center").strip().lower()
    if mode == "center":
        return torch.zeros(input_params.shape[0], problem.nvar, device=device, dtype=dtype)
    if mode == "sphere_boundary_random":
        generator = torch.Generator(device="cpu")
        if seed is not None:
            generator.manual_seed(int(seed))
        directions = torch.randn(
            input_params.shape[0],
            problem.nvar,
            generator=generator,
            dtype=torch.float64,
            device="cpu",
        )
        directions = directions / directions.norm(dim=1, keepdim=True).clamp_min(1e-12)
        return (float(radius) * directions).to(device=device, dtype=dtype)
    raise ValueError(
        "Unsupported initial_latent_mode: "
        f"{mode}. Use 'center' or 'sphere_boundary_random'."
    )


def _qcqp_inn_initial_decision(problem, model, input_params, initial_latent):
    input_params = input_params.to(device=initial_latent.device, dtype=initial_latent.dtype)
    model.eval()
    with torch.no_grad():
        if hasattr(model, "forward_embedded"):
            condition_emb = model.embed_condition(input_params, initial_latent.shape[0]) if hasattr(model, "embed_condition") else None
            mapped = model.forward_embedded(initial_latent, condition_emb)
        else:
            mapped = model(initial_latent, input_params)
        if isinstance(mapped, tuple):
            mapped = mapped[0]
        scaled = problem.scale(input_params, mapped)
        return problem.complete_partial(input_params, scaled).detach()


def _summarize_qcqp_iterative_records(method, method_records, *, feasibility_tol):
    objectives = [
        float(row["objective"])
        for row in method_records
        if row.get("objective") is not None and np.isfinite(row["objective"])
    ]
    violations = [
        float(row["violation"])
        for row in method_records
        if row.get("violation") is not None
    ]
    runtimes = [
        float(row["runtime"])
        for row in method_records
        if row.get("runtime") is not None and np.isfinite(row["runtime"])
    ]
    iterations = [
        float(row["iterations"])
        for row in method_records
        if row.get("iterations") is not None
    ]
    return {
        "method": str(method),
        "n_samples": len(method_records),
        "objective_mean": float(np.mean(objectives)) if objectives else None,
        "violation_mean": float(np.mean(violations)) if violations else None,
        "violation_max": float(np.max(violations)) if violations else None,
        "feasibility_rate": (
            float(np.mean([1.0 if row.get("feasible", False) else 0.0 for row in method_records]))
            if method_records
            else 0.0
        ),
        "runtime_mean": float(np.mean(runtimes)) if runtimes else None,
        "runtime_total": float(np.sum(runtimes)) if runtimes else None,
        "iterations_mean": float(np.mean(iterations)) if iterations else None,
        "feasibility_tol": float(feasibility_tol),
    }


def _reevaluate_qcqp_iterative_records(
    data,
    instance_batch,
    method,
    method_records,
    *,
    feasibility_tol,
):
    if len(method_records) != len(instance_batch):
        raise ValueError(
            f"Retained QCQP {method} record has {len(method_records)} decisions for "
            f"{len(instance_batch)} evaluation instances. Rerun {method}."
        )
    refreshed = []
    for idx, stored in enumerate(method_records):
        entry = dict(stored)
        if entry.get("index") is None or int(entry["index"]) != idx:
            raise ValueError(
                f"Retained QCQP {method} record is not aligned with the evaluation batch: "
                f"expected index {idx}, got {entry.get('index')!r}. Rerun {method}."
            )
        raw_record = dict(entry.get("record") or {})
        if raw_record.get("x_solved") is None:
            raise ValueError(
                f"Retained QCQP {method} record lacks record.x_solved, so it cannot be "
                "re-evaluated under the active evaluation_config. Rerun this method."
            )
        evaluated = evaluate_qcqp_instance_decision(
            data,
            instance_batch.get_instance(idx),
            raw_record["x_solved"],
            feasibility_tol=feasibility_tol,
            index=idx,
        )
        entry.update(evaluated)
        entry["record"] = raw_record
        refreshed.append(entry)
    return refreshed, _summarize_qcqp_iterative_records(
        method,
        refreshed,
        feasibility_tol=feasibility_tol,
    )


def _reevaluate_qcqp_ipopt_records(
    data,
    instance_batch,
    rows,
    *,
    feasibility_tol,
):
    if len(rows) != len(instance_batch):
        raise ValueError(
            f"Retained QCQP IPOPT record has {len(rows)} decisions for "
            f"{len(instance_batch)} evaluation instances. Rerun IPOPT."
        )
    refreshed = []
    for idx, stored in enumerate(rows):
        entry = dict(stored)
        if entry.get("index") is None or int(entry["index"]) != idx:
            raise ValueError(
                "Retained QCQP IPOPT record is not aligned with the evaluation batch: "
                f"expected index {idx}, got {entry.get('index')!r}. Rerun IPOPT."
            )
        solution = entry.get("solution")
        if solution is None:
            if str(entry.get("status")) == "optimal":
                raise ValueError(
                    "Retained QCQP IPOPT record lacks its optimal solution, so it cannot be "
                    "re-evaluated under the active evaluation_config. Rerun IPOPT."
                )
            entry.update({"index": idx, "max_violation": float("inf"), "feasible": False})
        else:
            evaluated = evaluate_qcqp_instance_decision(
                data,
                instance_batch.get_instance(idx),
                solution,
                feasibility_tol=feasibility_tol,
                index=idx,
            )
            entry.update(
                {
                    "index": idx,
                    "objective": evaluated["objective"],
                    "max_violation": evaluated["violation"],
                    "feasible": evaluated["feasible"],
                }
            )
        refreshed.append(entry)
    return refreshed


def _summarize_qcqp_ipopt_records(rows, *, feasibility_tol):
    successful = [
        row
        for row in rows
        if row.get("status") == "optimal"
        and row.get("feasible", False)
        and row.get("objective") is not None
        and np.isfinite(row["objective"])
    ]
    objectives = [float(row["objective"]) for row in successful]
    violations = [
        float(row.get("max_violation", float("inf")))
        for row in rows
    ]
    runtimes = [
        float(row["runtime"])
        for row in rows
        if row.get("runtime") is not None and np.isfinite(row["runtime"])
    ]
    success_flags = [
        1.0 if row.get("status") == "optimal" and row.get("feasible", False) else 0.0
        for row in rows
    ]
    return {
        "method": _QCQP_IPOPT_METHOD_NAME,
        "n_samples": len(rows),
        "objective_mean": float(np.mean(objectives)) if objectives else None,
        "violation_mean": float(np.mean(violations)) if violations else None,
        "violation_max": float(np.max(violations)) if violations else None,
        "feasibility_rate": (
            float(np.mean([1.0 if row.get("feasible", False) else 0.0 for row in rows]))
            if rows
            else 0.0
        ),
        "success_rate": float(np.mean(success_flags)) if success_flags else 0.0,
        "runtime_mean": float(np.mean(runtimes)) if runtimes else None,
        "runtime_total": float(np.sum(runtimes)) if runtimes else None,
        "iterations_mean": None,
        "feasibility_tol": float(feasibility_tol),
    }


def _reevaluate_active_qcqp_records(
    data,
    instance_batch,
    records,
    summaries,
    *,
    feasibility_tol,
):
    """Recompute every active method under one current reporting tolerance."""

    refreshed_records = {}
    refreshed_summaries = dict(summaries or {})
    for method, stored_record in dict(records or {}).items():
        previous_summary = dict(refreshed_summaries.get(method) or {})
        if method == QCQP_INN_METHOD_NAME:
            record = dict(stored_record)
            if record.get("x_solved") is None:
                raise ValueError(
                    "Retained QCQP INN-PGD record lacks x_solved, so it cannot be "
                    "re-evaluated under the active evaluation_config. Rerun INN-PGD."
                )
            record["final_instance_metrics"] = evaluate_qcqp_instance_decisions(
                data,
                instance_batch,
                record["x_solved"],
                feasibility_tol=feasibility_tol,
            )
            aggregate = summarize_qcqp_inn_record(
                record,
                len(instance_batch),
                feasibility_tol=feasibility_tol,
            )
            previous_summary.update(
                {
                    **aggregate,
                    "final_objective": aggregate.get("objective_mean"),
                    "final_violation": aggregate.get("violation_max"),
                    "evaluation_config": {"feasibility_tol": float(feasibility_tol)},
                }
            )
            refreshed_records[method] = record
        elif method == _QCQP_IPOPT_METHOD_NAME:
            stored_instances = dict(stored_record).get("instances")
            if not isinstance(stored_instances, (list, tuple)):
                raise ValueError(
                    "Retained QCQP IPOPT record lacks the canonical instances list. Rerun IPOPT."
                )
            rows = _reevaluate_qcqp_ipopt_records(
                data,
                instance_batch,
                list(stored_instances),
                feasibility_tol=feasibility_tol,
            )
            aggregate = _summarize_qcqp_ipopt_records(
                rows,
                feasibility_tol=feasibility_tol,
            )
            previous_summary.update(
                {
                    **aggregate,
                    "final_objective": aggregate.get("objective_mean"),
                    "final_violation": aggregate.get("violation_max"),
                    "total_wall_time": aggregate.get("runtime_total"),
                    "total_iter_time": aggregate.get("runtime_total"),
                    "iterations": None,
                    "evaluation_config": {"feasibility_tol": float(feasibility_tol)},
                }
            )
            refreshed_records[method] = {"instances": rows}
        elif method in INN_LAGRANGIAN_BASELINE_ORDER:
            stored_instances = dict(stored_record).get("instances")
            if not isinstance(stored_instances, (list, tuple)):
                raise ValueError(
                    f"Retained QCQP {method} record lacks the canonical instances list. "
                    f"Rerun {method}."
                )
            rows, aggregate = _reevaluate_qcqp_iterative_records(
                data,
                instance_batch,
                method,
                list(stored_instances),
                feasibility_tol=feasibility_tol,
            )
            previous_summary.update(
                {
                    **aggregate,
                    "final_objective": aggregate.get("objective_mean"),
                    "final_violation": aggregate.get("violation_max"),
                    "total_wall_time": aggregate.get("runtime_total"),
                    "total_iter_time": aggregate.get("runtime_total"),
                    "iterations": aggregate.get("iterations_mean"),
                    "evaluation_config": {"feasibility_tol": float(feasibility_tol)},
                }
            )
            refreshed_records[method] = {"instances": rows}
        else:
            raise ValueError(f"Unsupported active QCQP comparison method record: {method}.")
        refreshed_summaries[method] = previous_summary
    return refreshed_records, refreshed_summaries


def _run_qcqp_iterative_baselines(
    data,
    instance_batch,
    baselines,
    *,
    seed,
    max_iterations,
    baseline_config,
    feasibility_tol,
    initial_points=None,
):
    baselines = normalize_inn_lagrangian_baselines(baselines)
    if not baselines:
        return [], {}, {}
    if baseline_config is None:
        raise ValueError(
            "lagrangian_baseline_config is required when QCQP iterative baselines are selected."
        )
    params = build_inn_lagrangian_method_params(seed, baseline_config, max_iterations=max_iterations)
    rows = []
    records = {}
    n_samples = len(instance_batch)
    for method in baselines:
        method_records = []
        for idx in range(n_samples):
            problem = bind_problem_instance(data, instance_batch.get_instance(idx))
            if initial_points is None:
                init_point = _qcqp_baseline_init_point(problem, data)
            else:
                init_point = torch.as_tensor(
                    initial_points[idx : idx + 1],
                    device=getattr(problem, "device", data.device),
                    dtype=getattr(problem, "dtype", data.dtype),
                )
            record = run_inn_lagrangian_baseline(
                problem,
                init_point,
                params[method],
                method=method,
                seed=seed,
            )
            summary = summarize_single_problem_run_record(problem, record, include_total_iter_time=True)
            evaluated = evaluate_qcqp_instance_decision(
                data,
                instance_batch.get_instance(idx),
                record["x_solved"],
                feasibility_tol=feasibility_tol,
                index=idx,
            )
            method_records.append(
                {
                    "index": idx,
                    "objective": evaluated["objective"],
                    "violation": evaluated["violation"],
                    "feasible": evaluated["feasible"],
                    "optimizer_reported_objective": summary.get("final_objective"),
                    "optimizer_reported_violation": summary.get("final_violation"),
                    "runtime": float(summary.get("total_wall_time", summary.get("total_iter_time", float("nan")))),
                    "iterations": int(summary.get("iterations", 0)),
                    "record": record,
                }
            )
        rows.append(
            _summarize_qcqp_iterative_records(
                method,
                method_records,
                feasibility_tol=feasibility_tol,
            )
        )
        records[method] = {"instances": method_records}
    return rows, records, {method: dict(params[method]) for method in baselines}


def qcqp_inn_comparison(
    *,
    case_context,
    instance_batch,
    retrain=False,
    output_dir=None,
    visualize=True,
    visualize_instance_idx=0,
    visualize_mdh_mapping=False,
    convergence_reference_objective=None,
    convergence_reference_objectives=None,
    show_convergence_legend=True,
    violation_y_min=1e-8,
    plot_case_convergence=True,
    plot_objective_gap=True,
    plot_gap_plus_violation=True,
    plot_runtime_summary=True,
    lagrangian_baselines=None,
    lagrangian_baseline_config=None,
    compare_ipopt_baseline=False,
    ipopt_solver_name="ipopt",
    ipopt_options=None,
):
    """Run methods on one fully materialized QCQP case and instance batch."""

    seed = case_context["seed"]
    runtime_device = case_context["runtime_device"]
    runtime_dtype = case_context["runtime_dtype"]
    artifact_dir = case_context["artifact_dir"]
    save_dir = case_context["save_dir"]
    run_artifact_dir = artifact_dir if artifact_dir is not None else save_dir
    problem_args = case_context["problem_args"]
    optimizer_args = case_context["optimizer_args"]
    evaluation_args = case_context["evaluation_args"]
    feasibility_tol = float(evaluation_args["feasibility_tol"])
    data = case_context["data"]
    n_samples = int(case_context["params"]["num_test_instance"])
    max_iterations = int(case_context["params"]["max_iterations"])
    n_var = int(problem_args["n_var"])
    n_qua_cons = int(problem_args["n_qua_cons"])

    if len(instance_batch) != n_samples:
        raise ValueError(f"Expected {n_samples} QCQP test instances, got {len(instance_batch)}.")
    selected_lagrangian_baselines = normalize_inn_lagrangian_baselines(lagrangian_baselines)
    run_identity = _qcqp_inn_run_identity(
        seed=seed,
        problem_args=problem_args,
        runtime_device=runtime_device,
        runtime_dtype=runtime_dtype,
        instance_batch=instance_batch,
    )
    warm_start_config = _qcqp_inn_warm_start_config(
        model_args=case_context["model_args"],
        train_args=case_context["train_args"],
        optimizer_args=optimizer_args,
    )
    _require_compatible_retained_lagrangian_records(
        output_dir,
        run_identity=run_identity,
        selected_lagrangian_baselines=selected_lagrangian_baselines,
        warm_start_config=warm_start_config,
        retrain=retrain,
    )
    existing_records = {}
    existing_summaries = {}
    existing_algorithm_configs = {}
    if output_dir is not None:
        try:
            (
                existing_records,
                existing_summaries,
                _,
                existing_manifest,
            ) = load_incremental_comparison_artifacts(
                output_dir,
                expected_run_identity=run_identity,
            )
        except FileNotFoundError:
            existing_manifest = {}
        existing_algorithm_configs = {
            method: dict(entry.get("effective_config") or {})
            for method, entry in dict(existing_manifest.get("algorithm_configs") or {}).items()
        }
    model, training_record, model_path, record_path = _load_or_train_qcqp_inn_case(case_context, retrain=retrain)
    train_test_split = verify_disjoint_instance_split(
        training_record,
        instance_batch,
        training_seed=int(case_context["train_args"]["training_seed"]),
        evaluation_seed=seed,
        expected_training_family_identity=data.family_identity.to_dict(),
        experiment_name="QCQP INN",
    )
    initial_latent = _qcqp_inn_initial_latent(
        data,
        instance_batch.inputs,
        mode=optimizer_args.get("initial_latent_mode", "center"),
        radius=optimizer_args.get("initial_latent_radius", 1.0),
        seed=seed,
    )
    initial_decision = _qcqp_inn_initial_decision(data, model, instance_batch.inputs, initial_latent)
    optimizer = INNPGDOptimizer(
        problem=data,
        params={**optimizer_args, "max_iterations": max_iterations},
        model=model,
    )
    execution = execute_parametric_optimizer(
        optimizer,
        initial_point=initial_latent,
        instance_batch=instance_batch,
        seed=seed,
    )
    run_result = execution.result
    x_opt = run_result.final_decision
    decision_traj = run_result.decision_trajectory
    latent_traj = run_result.latent_trajectory
    obj_traj = run_result.objective_trajectory
    cons_traj = run_result.violation_trajectory
    per_iter_time = run_result.per_iter_time
    total_wall_time = execution.total_wall_time
    inn_record = dict(execution.record)
    for trajectory_key in ("x_traj", "z_traj"):
        trajectory = inn_record.get(trajectory_key)
        if hasattr(trajectory, "detach"):
            inn_record[trajectory_key] = trajectory.detach().cpu().numpy()
    final_instance_metrics = evaluate_qcqp_instance_decisions(
        data,
        instance_batch,
        x_opt,
        feasibility_tol=feasibility_tol,
    )
    inn_record.update({
        "final_instance_metrics": final_instance_metrics,
        "initial_latent_mode": str(optimizer_args.get("initial_latent_mode", "center")),
        "initial_latent_radius": float(optimizer_args.get("initial_latent_radius", 1.0)),
    })
    aggregate = summarize_qcqp_inn_record(
        inn_record,
        n_samples,
        feasibility_tol=feasibility_tol,
    )
    summary_path = run_artifact_dir / "inn_qcqp_summary.json"
    summary = {
        "final_objective": aggregate["objective_mean"],
        "final_violation": aggregate["violation_max"],
        "iterations": int(len(per_iter_time)),
        "n_var": int(n_var),
        "n_qua_cons": int(n_qua_cons),
        "n_samples": int(n_samples),
        "training_penalty_final": final_or_nan(training_record.get("penalty_list", [])),
        "training_volume_final": final_or_nan(training_record.get("volume_list", [])),
        "latent_dim": trajectory_dim(latent_traj, data.nvar),
        "decision_dim": trajectory_dim(decision_traj, data.nvar),
        "x_norm": float(torch.norm(x_opt).item()),
        "initial_latent_mode": str(optimizer_args.get("initial_latent_mode", "center")),
        "initial_latent_radius": float(optimizer_args.get("initial_latent_radius", 1.0)),
        "evaluation_config": dict(evaluation_args),
        "train_test_split": train_test_split,
        **timing_extras_from_iter_time(per_iter_time, total_wall_time=total_wall_time),
    }
    save_json(summary_path, summary)
    artifacts = artifact_mapping(
        output_dir,
        model=model_path,
        training_record=record_path,
        inn_summary=summary_path,
    )
    visualize_indices = _visualize_instance_indices(visualize_instance_idx, n_samples)
    multi_visualize = len(visualize_indices) > 1
    if bool(visualize) and artifact_dir is not None and int(n_var) == 2:
        training_artifacts = save_inn_training_visualizations(
            output_dir=output_dir,
            artifact_root_path=artifact_dir,
            training_record=training_record,
            obj_traj=[],
            cons_traj=[],
            decision_traj=[],
            plot_optimizer_diagnostics=False,
        )
        artifacts.update(training_artifacts)
        if bool(visualize_mdh_mapping):
            from homopt.viz import visualize_mdh_mapping_transformation

            mdh_base = artifact_dir / "mdh_mapping.pdf"
            fig = visualize_mdh_mapping_transformation(
                model,
                data,
                save_path=str(mdh_base),
                seed=seed,
            )
            if fig is not None:
                import matplotlib.pyplot as plt

                plt.close(fig)
                mdh_path = artifact_dir / "mdh_mapping_mdh_mapping_visualization.pdf"
                if mdh_path.exists():
                    artifacts["mdh_mapping_transformation"] = artifact_ref(output_dir, mdh_path)

    iterative_rows, iterative_records, iterative_method_params = _run_qcqp_iterative_baselines(
        data,
        instance_batch,
        selected_lagrangian_baselines,
        seed=seed,
        max_iterations=max_iterations,
        baseline_config=lagrangian_baseline_config,
        feasibility_tol=feasibility_tol,
        initial_points=initial_decision,
    )
    ipopt_records = None
    if bool(compare_ipopt_baseline):
        ipopt_records = _run_qcqp_ipopt_baseline(
            data,
            instance_batch,
            {
                "evaluation_config": dict(evaluation_args),
                "ipopt_solver_name": str(ipopt_solver_name),
                "ipopt_options": dict(ipopt_options or {}),
            },
        )

    new_records = {QCQP_INN_METHOD_NAME: inn_record, **iterative_records}
    if ipopt_records is not None:
        new_records[_QCQP_IPOPT_METHOD_NAME] = {"instances": ipopt_records}
    new_summaries = {
        QCQP_INN_METHOD_NAME: {
            **summary,
            **aggregate,
            "final_objective": summary["final_objective"],
            "final_violation": summary["final_violation"],
        }
    }
    for row in iterative_rows:
        method = row["method"]
        new_summaries[method] = {
            "final_objective": row.get("objective_mean"),
            "final_violation": row.get("violation_max"),
            "total_wall_time": row.get("runtime_total"),
            "total_iter_time": row.get("runtime_total"),
            "iterations": row.get("iterations_mean"),
            **row,
        }
    if ipopt_records is not None:
        ipopt_summary = _summarize_qcqp_ipopt_records(
            ipopt_records,
            feasibility_tol=feasibility_tol,
        )
        new_summaries[_QCQP_IPOPT_METHOD_NAME] = {
            **ipopt_summary,
            "final_objective": ipopt_summary.get("objective_mean"),
            "final_violation": ipopt_summary.get("violation_max"),
            "total_wall_time": ipopt_summary.get("runtime_total"),
            "total_iter_time": ipopt_summary.get("runtime_total"),
            "iterations": None,
        }
    warm_start_fingerprint = stable_fingerprint(warm_start_config)
    new_algorithm_configs = {
        QCQP_INN_METHOD_NAME: {
            "model_config": dict(case_context["model_args"]),
            "training_config": dict(case_context["train_args"]),
            "optimizer_config": {**dict(optimizer_args), "max_iterations": int(max_iterations)},
            "evaluation_config": dict(evaluation_args),
            "train_test_split": train_test_split,
        }
    }
    new_algorithm_configs.update(
        {
            method: {
                "optimizer_config": dict(iterative_method_params[method]),
                "evaluation_config": dict(evaluation_args),
                "initialization": {
                    "source": "inn_prediction",
                    "inn_warm_start_fingerprint": warm_start_fingerprint,
                    "inn_warm_start_config": warm_start_config,
                },
            }
            for method in iterative_records
        }
    )
    if ipopt_records is not None:
        new_algorithm_configs[_QCQP_IPOPT_METHOD_NAME] = {
            "solver_config": {
                "solver": str(ipopt_solver_name),
                "options": dict(ipopt_options or {}),
            },
            "evaluation_config": dict(evaluation_args),
        }

    retained_methods = set(existing_records) - set(new_records)
    missing_existing_configs = sorted(retained_methods - set(existing_algorithm_configs))
    if missing_existing_configs:
        raise ValueError(
            "Retained QCQP method records lack auditable effective configs: "
            f"{missing_existing_configs}. Rerun those methods."
        )
    comparison_records = {**existing_records, **new_records}
    comparison_summaries = {**existing_summaries, **new_summaries}
    algorithm_configs = {**existing_algorithm_configs, **new_algorithm_configs}
    comparison_records, comparison_summaries = _reevaluate_active_qcqp_records(
        data,
        instance_batch,
        comparison_records,
        comparison_summaries,
        feasibility_tol=feasibility_tol,
    )
    for method in comparison_records:
        effective_config = dict(algorithm_configs[method])
        effective_config["evaluation_config"] = dict(evaluation_args)
        algorithm_configs[method] = effective_config

    selected_order = [QCQP_INN_METHOD_NAME, *selected_lagrangian_baselines]
    if ipopt_records is not None:
        selected_order.append(_QCQP_IPOPT_METHOD_NAME)
    record_artifacts, _, active_records, active_summaries = save_incremental_comparison_artifacts(
        output_dir,
        records=comparison_records,
        summaries=comparison_summaries,
        algorithm_order=selected_order,
        run_identity=run_identity,
        algorithm_configs=algorithm_configs,
        manifest_metadata={
            "problem": "qcqp_inn",
            "config_schema": _QCQP_INN_CONFIG_SCHEMA,
            "n_var": n_var,
            "n_qua_cons": n_qua_cons,
            "n_samples": n_samples,
            "evaluation_config": dict(evaluation_args),
            "train_test_split": train_test_split,
        },
    )
    artifacts.update(record_artifacts)
    active_iterative_records = {
        method: list(dict(record).get("instances") or [])
        for method, record in active_records.items()
        if method in INN_LAGRANGIAN_BASELINE_ORDER
    }
    active_iterative_rows = _active_qcqp_iterative_rows(active_summaries)
    if active_iterative_rows:
        iterative_json, iterative_csv = _save_qcqp_iterative_baseline_summary(output_dir, active_iterative_rows)
        artifacts.update(
            artifact_mapping(
                output_dir,
                iterative_baseline_json=iterative_json,
                iterative_baseline_csv=iterative_csv,
            )
        )

    ipopt_comparison_rows = []
    if _QCQP_IPOPT_METHOD_NAME in active_records:
        active_ipopt_records = list(
            dict(active_records[_QCQP_IPOPT_METHOD_NAME]).get("instances") or []
        )
        ipopt_case_params = {
            "n_var": n_var,
            "n_qua_cons": n_qua_cons,
            "num_test_instance": n_samples,
            "evaluation_config": dict(evaluation_args),
        }
        ipopt_compare_row = _summarize_qcqp_ipopt_comparison(
            ipopt_case_params,
            ipopt_rows=active_ipopt_records,
            inn_record=active_records[QCQP_INN_METHOD_NAME],
        )
        ipopt_comparison_rows.append(ipopt_compare_row)
        compare_json, compare_csv = _save_qcqp_ipopt_comparison_summary(
            output_dir,
            ipopt_comparison_rows,
        )
        instance_json, instance_csv = _save_qcqp_ipopt_instance_rows(
            output_dir,
            active_ipopt_records,
        )
        artifacts.update(
            artifact_mapping(
                output_dir,
                ipopt_comparison_json=compare_json,
                ipopt_comparison_csv=compare_csv,
                ipopt_instance_json=instance_json,
                ipopt_instance_csv=instance_csv,
            )
        )

    active_reference_objectives = convergence_reference_objectives
    if (
        convergence_reference_objective is None
        and active_reference_objectives is None
        and _QCQP_IPOPT_METHOD_NAME in active_records
    ):
        active_reference_objectives = _ipopt_reference_objectives(
            list(dict(active_records[_QCQP_IPOPT_METHOD_NAME]).get("instances") or [])
        )

    if bool(visualize) and artifact_dir is not None and int(n_var) == 2:
        for instance_idx in visualize_indices:
            instance_artifacts = save_qcqp_2d_comparison_visualizations(
                output_dir,
                artifact_dir,
                problem=data,
                model=model,
                input_params=instance_batch.inputs[instance_idx : instance_idx + 1],
                objective_params=instance_batch.objectives[instance_idx : instance_idx + 1],
                inn_record=inn_record,
                iterative_records=active_iterative_records,
                n_samples=n_samples,
                instance_idx=instance_idx,
                reference_objective=_reference_objective_for_instance(
                    convergence_reference_objective,
                    active_reference_objectives,
                    instance_idx,
                ),
                show_convergence_legend=show_convergence_legend,
                violation_y_min=violation_y_min,
                plot_convergence=plot_case_convergence,
                plot_objective_gap=plot_objective_gap,
                plot_gap_plus_violation=plot_gap_plus_violation,
                plot_runtime_summary=plot_runtime_summary,
            )
            _merge_instance_visualization_artifacts(artifacts, instance_artifacts, instance_idx, multi_visualize)

    return build_benchmark_payload(
        objective=aggregate.get("objective_mean") if aggregate.get("objective_mean") is not None else summary["final_objective"],
        feasible=aggregate.get("feasibility_rate", 0.0) >= 1.0,
        artifacts=artifacts,
        **aggregate,
        **summary,
        active_algorithms=list(active_records),
        active_method_summaries=active_summaries,
        iterative_baseline_rows=active_iterative_rows,
        ipopt_comparison_rows=ipopt_comparison_rows,
    )


__all__ = [
    "qcqp_inn_comparison",
    "_ipopt_reference_objectives",
    "_reference_objective_for_instance",
    "_run_qcqp_ipopt_baseline",
    "_save_qcqp_ipopt_comparison_summary",
    "_save_qcqp_ipopt_instance_rows",
    "_summarize_qcqp_ipopt_comparison",
]

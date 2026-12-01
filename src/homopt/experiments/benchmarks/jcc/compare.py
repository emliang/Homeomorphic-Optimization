"""JCC benchmark comparison entrypoints."""

from __future__ import annotations

import json
import math

from homopt.records.artifacts import (
    artifact_ref,
    artifact_root,
    build_benchmark_payload,
    save_incremental_comparison_artifacts,
    save_json,
    validate_incremental_comparison_artifacts,
    write_csv,
)
from homopt.records.comparison import (
    build_comparison_views,
    build_multi_instance_comparison_views,
    summarize_comparison_rows_by_method,
)
from homopt.experiments.common.config import normalize_jcc_problem_config, normalize_jcc_solver_configs
from homopt.experiments.common.inn_baselines import run_inn_lagrangian_baseline
from homopt.experiments.method_specs import normalize_jcc_lagrangian_config
from homopt.experiments.common.runtime import ensure_int_list, resolve_runtime
from homopt.problems import bind_problem_instance, sample_problem_instance_batch
from homopt.problems.instances import instance_input_fingerprints
from homopt.utils import set_global_seed, stable_fingerprint

from .methods import (
    _jcc_solver_baseline_specs,
    _normalize_jcc_inn_configs,
    _resolve_enabled_baselines,
    _run_jcc_inn_pgd_variant,
    _run_jcc_solver_suite,
)
from .reports import (
    build_jcc_comparison_metrics,
    build_jcc_iterative_method_rows,
    build_jcc_solver_method_row,
)
from .setup import _build_jcc_problem, _build_jcc_problem_family


_JCC_EXACT_METHODS = ("mixed_integer", "cvar", "scenario")
_JCC_ITERATIVE_METHODS = ("INN-PGD", "ALM", "Penalty", "Prox-Penalty")
_JCC_METHOD_ORDER = (*_JCC_ITERATIVE_METHODS[:1], *_JCC_EXACT_METHODS, *_JCC_ITERATIVE_METHODS[1:])
_JCC_COMPARISON_CONFIG_SCHEMA = "jcc_method_owned_config_v1"


def jcc_baseline_solver_sweep(
    num_bus_list,
    n_scenarios,
    epsilon=0.1,
    demand_std=0.05,
    seed=2025,
    solver_configs=None,
    enabled_baselines=None,
    output_dir=None,
    device=None,
    dtype=None,
    verbose=True,
):
    """Run solver-only JCC baseline sweeps with structured artifact output."""

    runtime_device, runtime_dtype = resolve_runtime(device, dtype, default_device="cpu")
    enabled = _resolve_enabled_baselines(enabled_baselines)
    n_scenarios_list = ensure_int_list(n_scenarios)
    records = []
    comparison_rows = []

    effective_config = {
        "num_bus_list": [int(v) for v in num_bus_list],
        "n_scenarios": n_scenarios_list,
        "epsilon": float(epsilon),
        "demand_std": float(demand_std),
        "seed": int(seed),
        "device": str(runtime_device),
        "dtype": str(runtime_dtype).replace("torch.", ""),
        "solver_configs": normalize_jcc_solver_configs(
            solver_configs=solver_configs,
        ),
        "enabled_baselines": enabled,
    }
    if verbose:
        print("\n" + "=" * 88)
        print("[jcc-baseline] Effective Config")
        print("=" * 88)
        print(json.dumps(effective_config, indent=2, ensure_ascii=False))

    solver_cfgs = effective_config["solver_configs"]
    for num_bus in num_bus_list:
        for scenario_count in n_scenarios_list:
            if verbose:
                print("\n" + "-" * 88)
                print(f"[jcc-baseline] Case: num_bus={int(num_bus)}, n_scenarios={int(scenario_count)}")
                print("-" * 88)
            problem = _build_jcc_problem(
                num_bus=num_bus,
                n_scenarios=scenario_count,
                epsilon=epsilon,
                demand_std=demand_std,
                seed=seed,
                runtime_device=runtime_device,
                runtime_dtype=runtime_dtype,
            )
            _, case_records, case_comparison_rows = _run_jcc_solver_suite(
                problem=problem,
                enabled=enabled,
                baseline_specs=_jcc_solver_baseline_specs(
                    mixed_integer_config=solver_cfgs["mixed_integer"],
                    cvar_config=solver_cfgs["cvar"],
                    scenario_config=solver_cfgs["scenario"],
                ),
                verbose=verbose,
            )
            records.extend(case_records)
            comparison_rows.extend(case_comparison_rows)
            if verbose:
                print("-" * 88)

    root = artifact_root(output_dir)
    artifacts = {}
    if root is not None:
        json_path = save_json(root / "baseline_metrics.json", records)
        csv_path = write_csv(
            root / "baseline_metrics.csv",
            records,
            fieldnames=[
                "num_bus",
                "n_scenarios",
                "solver",
                "status",
                "runtime_sec",
                "objective",
                "feasibility_rate",
                "chance_satisfied",
            ],
        )
    comparison_summary_rows = summarize_comparison_rows_by_method(comparison_rows)
    comparison_views = build_comparison_views(comparison_rows, summary_rows=comparison_summary_rows)
    if root is not None:
        comparison_json = save_json(root / "baseline_comparison_summary.json", comparison_summary_rows)
        comparison_csv = write_csv(
            root / "baseline_comparison_summary.csv",
            comparison_summary_rows,
            fieldnames=[
                "row_kind",
                "route",
                "method",
                "objective",
                "feasible",
                "violation",
                "runtime",
                "objective_mean",
                "feasibility_rate",
                "violation_mean",
                "chance_feasibility_rate_mean",
                "chance_feasibility_rate_min",
                "runtime_mean",
                "runtime_total",
                "num_instances",
            ],
        )
        artifacts = {
            "baseline_metrics_json": artifact_ref(output_dir, json_path),
            "baseline_metrics_csv": artifact_ref(output_dir, csv_path),
            "comparison_summary_json": artifact_ref(output_dir, comparison_json),
            "comparison_summary_csv": artifact_ref(output_dir, comparison_csv),
        }

    return build_benchmark_payload(
        objective=comparison_views["objective"],
        feasible=comparison_views["feasible"],
        artifacts=artifacts,
        num_cases=int(len(list(num_bus_list)) * len(n_scenarios_list)),
        num_records=int(len(records)),
        enabled_baselines=enabled,
        instance_rows=comparison_views["instance_rows"],
        method_summary_rows=comparison_views["method_summary_rows"],
        comparison_rows=comparison_views["comparison_rows"],
        comparison_summary=comparison_views["comparison_summary"],
        comparison_summary_rows=comparison_views["comparison_summary_rows"],
        best_method=comparison_views["best_method"],
        all_records_feasible=all(bool(row["chance_satisfied"]) for row in records),
    )


def _resolve_jcc_comparison_methods(methods):
    """Resolve the only method-selection list used by the JCC comparison."""

    if methods is None:
        selected = list(_JCC_EXACT_METHODS)
    else:
        requested = [methods] if isinstance(methods, str) else list(methods)
        selected = [str(name) for name in requested]
    invalid = [name for name in selected if name not in _JCC_METHOD_ORDER]
    if invalid:
        raise ValueError(
            f"Unsupported JCC comparison methods: {invalid}. "
            f"Supported: {list(_JCC_METHOD_ORDER)}"
        )
    selected_set = set(selected)
    resolved = [name for name in _JCC_METHOD_ORDER if name in selected_set]
    if not resolved:
        raise ValueError("JCC comparison methods must select at least one method.")
    return resolved


def _jcc_comparison_run_identity(
    *,
    num_bus,
    problem_config,
    runtime_device,
    runtime_dtype,
    instance_batch,
):
    """Describe immutable state shared by every active JCC method record."""

    return {
        "benchmark": "jcc_algorithm_comparison",
        "config_schema": _JCC_COMPARISON_CONFIG_SCHEMA,
        "num_bus": int(num_bus),
        "problem_config": dict(problem_config),
        "runtime": {"device": str(runtime_device), "dtype": str(runtime_dtype)},
        "test_instances": {
            "family_identity": instance_batch.family_identity.to_dict(),
            "inputs": instance_batch.inputs,
            "objectives": instance_batch.objectives,
        },
    }


def _jcc_record_summary(method, payload):
    """Return scalar, manifest-safe metrics for one active method record."""

    if method in _JCC_EXACT_METHODS:
        objective = payload.get("objective_value", payload.get("objective"))
        violation = payload.get("chance_violation", payload.get("violation"))
        runtime = payload.get("runtime_sec", 0.0)
        chance_rate = payload.get("feasibility_rate")
        feasible = payload.get("chance_satisfied", payload.get("chance_constraint_satisfied", False))
        iterations = 0
    else:
        objective = payload.get("final_objective")
        violation = payload.get("violation", payload.get("final_evaluation_violation", payload.get("final_violation")))
        runtime = payload.get("total_wall_time", sum(payload.get("iter_time", [])))
        chance_rate = payload.get("chance_feasibility_rate")
        feasible = payload.get("feasible", False)
        iterations = len(payload.get("iter_time", []))
    return {
        "status": str(payload.get("status", "completed")),
        "final_objective": objective,
        "final_violation": violation,
        "total_iter_time": float(runtime or 0.0),
        "total_wall_time": float(runtime or 0.0),
        "iterations": int(iterations),
        "chance_feasibility_rate": chance_rate,
        "feasible": bool(feasible),
    }


def _build_active_jcc_comparison_rows(bound_problems, results, provenance):
    """Rebuild comparison rows from the manifest's complete active record set."""

    rows = []
    multiple_instances = len(bound_problems) > 1
    for method in _JCC_METHOD_ORDER:
        if method not in results:
            continue
        payload = results[method]
        per_instance = list(payload.get("per_instance_records") or [payload])
        if len(per_instance) != len(bound_problems):
            raise ValueError(
                f"Active JCC record {method!r} contains {len(per_instance)} instances; "
                f"expected {len(bound_problems)} from the shared batch identity."
            )
        for instance_index, (bound_problem, instance_payload) in enumerate(
            zip(bound_problems, per_instance)
        ):
            if method in _JCC_EXACT_METHODS:
                row = build_jcc_solver_method_row(bound_problem, instance_payload)
            else:
                row = build_jcc_iterative_method_rows(
                    bound_problem,
                    {method: instance_payload},
                )[0]
            if multiple_instances:
                row["instance_index"] = int(instance_index)
                row["instance_batch_input_fingerprint"] = str(provenance["input_fingerprint"])
            rows.append(row)
    return rows


def _jcc_finite_values(records, key):
    values = []
    for record in records:
        value = record.get(key)
        if value is None:
            continue
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(numeric):
            values.append(numeric)
    return values


def _jcc_mean(records, key):
    values = _jcc_finite_values(records, key)
    return (sum(values) / len(values)) if values else None


def _jcc_max(records, key):
    values = _jcc_finite_values(records, key)
    return max(values) if values else None


def _jcc_min(records, key):
    values = _jcc_finite_values(records, key)
    return min(values) if values else None


def _jcc_status(records):
    statuses = [str(record.get("status", "unknown")) for record in records]
    if not statuses:
        return "unknown"
    return statuses[0] if len(set(statuses)) == 1 else "mixed"


def _jcc_instance_batch_provenance(instance_batch, *, seed):
    """Return JSON-safe evidence that every method used one sampled batch."""

    family_identity = getattr(instance_batch, "family_identity", None)
    identity_payload = (
        family_identity.to_dict()
        if family_identity is not None and hasattr(family_identity, "to_dict")
        else None
    )
    provenance = {
        "source": "shared_problem_instance_batch_v1",
        "shared_across_methods": True,
        "sample_seed": int(seed),
        "num_instances": int(len(instance_batch)),
        "family": str(getattr(instance_batch, "family", "unknown")),
        "family_identity": identity_payload,
        "input_fingerprint": stable_fingerprint(instance_batch.inputs),
        "instance_input_fingerprints": instance_input_fingerprints(instance_batch),
    }
    if getattr(instance_batch, "objectives", None) is not None:
        provenance["objective_fingerprint"] = stable_fingerprint(instance_batch.objectives)
    metadata = dict(getattr(instance_batch, "metadata", {}) or {})
    if metadata:
        provenance["metadata"] = metadata
    return provenance


def _attach_jcc_instance_batch_provenance(payload, provenance):
    """Attach shared-batch provenance to one persisted method record."""

    payload["test_instance_batch"] = dict(provenance)
    for instance_idx, record in enumerate(payload.get("per_instance_records") or []):
        record["instance_index"] = int(instance_idx)
        record["test_instance_batch"] = dict(provenance)
    return payload


def _aggregate_jcc_solver_results(per_instance_results):
    """Aggregate fixed JCC solver records without hiding per-instance data."""

    if len(per_instance_results) == 1:
        return per_instance_results[0]
    first = dict(per_instance_results[0])
    feasibility_rate = _jcc_mean(per_instance_results, "feasibility_rate")
    chance_violation = _jcc_max(per_instance_results, "chance_violation")
    return {
        "num_bus": int(first["num_bus"]),
        "n_scenarios": int(first["n_scenarios"]),
        "solver": str(first["solver"]),
        "status": _jcc_status(per_instance_results),
        "runtime_sec": sum(_jcc_finite_values(per_instance_results, "runtime_sec")),
        "runtime_mean": _jcc_mean(per_instance_results, "runtime_sec"),
        "objective_value": _jcc_mean(per_instance_results, "objective_value"),
        "objective": _jcc_mean(per_instance_results, "objective"),
        "feasibility_rate": feasibility_rate,
        "chance_violation": chance_violation,
        "violation": chance_violation,
        "worst_instance_chance_feasibility_rate": _jcc_min(
            per_instance_results, "feasibility_rate"
        ),
        "chance_satisfied": all(
            bool(record.get("chance_satisfied", record.get("chance_constraint_satisfied", False)))
            for record in per_instance_results
        ),
        "chance_constraint_satisfied": all(
            bool(record.get("chance_constraint_satisfied", record.get("chance_satisfied", False)))
            for record in per_instance_results
        ),
        "all_instances_chance_satisfied": all(
            bool(record.get("chance_satisfied", record.get("chance_constraint_satisfied", False)))
            for record in per_instance_results
        ),
        "selected_scenario_rate": _jcc_mean(per_instance_results, "selected_scenario_rate"),
        "required_feasible_scenarios": first.get("required_feasible_scenarios"),
        "per_instance_records": list(per_instance_results),
    }


def _aggregate_jcc_iterative_results(per_instance_results):
    """Aggregate a fixed iterative baseline while retaining each exact run."""

    if len(per_instance_results) == 1:
        return per_instance_results[0]
    first = dict(per_instance_results[0])
    chance_rates = _jcc_finite_values(per_instance_results, "chance_feasibility_rate")
    total_wall_time = sum(_jcc_finite_values(per_instance_results, "total_wall_time"))
    payload = {
        "num_instances": len(per_instance_results),
        "status": _jcc_status(per_instance_results),
        "iter_time": [
            float(value)
            for record in per_instance_results
            for value in (record.get("iter_time") or [])
        ],
        "total_wall_time": total_wall_time,
        "final_objective": _jcc_mean(per_instance_results, "final_objective"),
        # All-instance feasibility is governed by the worst exact final
        # violation, matching the batched INN-PGD reporting convention.
        "final_violation": _jcc_max(per_instance_results, "final_violation"),
        "chance_feasibility_rate": (
            sum(chance_rates) / len(chance_rates) if chance_rates else 0.0
        ),
        "per_instance_chance_feasibility_rates": chance_rates or None,
        "worst_instance_chance_feasibility_rate": min(chance_rates) if chance_rates else 0.0,
        "violation": _jcc_max(per_instance_results, "violation"),
        "feasible": all(bool(record.get("feasible", False)) for record in per_instance_results),
        "per_instance_records": list(per_instance_results),
    }
    for key in (
        "training_constraint_surrogate",
        "training_surrogate_mode",
        "training_surrogate_temperature",
        "training_surrogate_abs_smoothing",
        "bisection_feasibility_metric",
        "final_evaluation_metric",
        "chance_epsilon",
        "lagrangian_constraint_surrogate",
        "lagrangian_surrogate_mode",
        "smooth_surrogate_temperature",
        "smooth_surrogate_abs_smoothing",
        "smooth_surrogate_component_count",
        "violation_scope",
        "returned_point_kind",
        "returned_point_selection_metric",
    ):
        if key in first:
            payload[key] = first[key]
    for key in (
        "final_lagrangian_violation",
        "final_surrogate_violation",
        "final_evaluation_violation",
    ):
        value = _jcc_max(per_instance_results, key)
        if value is not None:
            payload[key] = value
    return payload


def jcc_algorithm_comparison(
    num_bus=30,
    n_scenarios=5,
    epsilon=0.1,
    demand_std=0.05,
    seed=2025,
    methods=None,
    retrain=False,
    max_iterations=300,
    num_test_instance=1,
    solver_configs=None,
    lagrangian_baseline_config=None,
    model_config=None,
    optimizer_config=None,
    train_config=None,
    problem_config=None,
    output_dir=None,
    device=None,
    dtype=None,
):
    """Run selected JCC methods and update their active records in place."""

    runtime_device, runtime_dtype = resolve_runtime(device, dtype, default_device="cpu")
    problem_cfg = normalize_jcc_problem_config(
        n_scenarios=n_scenarios,
        epsilon=epsilon,
        demand_std=demand_std,
        seed=seed,
        problem_config=problem_config,
    )
    resolved_seed = int(problem_cfg["seed"])
    set_global_seed(resolved_seed)
    selected_methods = _resolve_jcc_comparison_methods(methods)
    selected_exact_methods = [name for name in _JCC_EXACT_METHODS if name in selected_methods]
    selected_lagrangian_methods = [
        name for name in _JCC_ITERATIVE_METHODS[1:] if name in selected_methods
    ]
    if not selected_exact_methods and solver_configs is not None:
        raise ValueError("solver_configs was provided but methods selects no exact JCC solver.")
    if "INN-PGD" not in selected_methods:
        inactive_inn = [
            name
            for name, value in (
                ("model_config", model_config),
                ("optimizer_config", optimizer_config),
                ("train_config", train_config),
            )
            if value is not None
        ]
        if inactive_inn or bool(retrain):
            raise ValueError(
                "JCC INN configuration requires methods to include 'INN-PGD'; "
                f"inactive settings: {inactive_inn + (['retrain'] if retrain else [])}."
            )
    if not selected_lagrangian_methods and lagrangian_baseline_config is not None:
        raise ValueError(
            "lagrangian_baseline_config was provided but methods selects no iterative JCC baseline."
        )
    solver_cfgs = (
        normalize_jcc_solver_configs(solver_configs=solver_configs)
        if selected_exact_methods
        else {}
    )
    lag_args = None
    if selected_lagrangian_methods:
        lag_args = normalize_jcc_lagrangian_config(
            max_iterations=max_iterations,
            lagrangian_baseline_config=lagrangian_baseline_config,
        )
    resolved_inn_configs = None
    if "INN-PGD" in selected_methods:
        resolved_inn_configs = _normalize_jcc_inn_configs(
            max_iterations=max_iterations,
            model_config=model_config,
            optimizer_config=optimizer_config,
            train_config=train_config,
        )

    problem_family = _build_jcc_problem_family(
        num_bus=num_bus,
        n_scenarios=problem_cfg["n_scenarios"],
        epsilon=problem_cfg["epsilon"],
        demand_std=problem_cfg["demand_std"],
        seed=problem_cfg["seed"],
        runtime_device=runtime_device,
        runtime_dtype=runtime_dtype,
        problem_config=problem_config,
    )
    num_test_instance = int(num_test_instance)
    if num_test_instance < 1:
        raise ValueError(f"num_test_instance must be positive, got {num_test_instance}.")
    shared_instance_batch = sample_problem_instance_batch(
        problem_family,
        n_instances=num_test_instance,
        seed=resolved_seed,
    )
    instance_batch_provenance = _jcc_instance_batch_provenance(
        shared_instance_batch,
        seed=resolved_seed,
    )
    bound_problems = [
        bind_problem_instance(problem_family, shared_instance_batch.get_instance(instance_idx))
        for instance_idx in range(num_test_instance)
    ]
    run_identity = _jcc_comparison_run_identity(
        num_bus=num_bus,
        problem_config=problem_cfg,
        runtime_device=runtime_device,
        runtime_dtype=runtime_dtype,
        instance_batch=shared_instance_batch,
    )
    validate_incremental_comparison_artifacts(output_dir, run_identity=run_identity)

    new_results = {}
    if "INN-PGD" in selected_methods:
        print("Preparing JCC INN-PGD")
        resolved_model_cfg, resolved_optimizer_cfg, resolved_train_cfg = resolved_inn_configs
        new_results["INN-PGD"] = _run_jcc_inn_pgd_variant(
            problem_family,
            output_dir=output_dir,
            seed=resolved_seed,
            max_iterations=max_iterations,
            retrain=retrain,
            num_test_instance=num_test_instance,
            model_config=resolved_model_cfg,
            optimizer_config=resolved_optimizer_cfg,
            train_config=resolved_train_cfg,
            instance_batch=shared_instance_batch,
        )

    baseline_specs = (
        _jcc_solver_baseline_specs(
            mixed_integer_config=solver_cfgs["mixed_integer"],
            cvar_config=solver_cfgs["cvar"],
            scenario_config=solver_cfgs["scenario"],
        )
        if selected_exact_methods
        else {}
    )
    per_instance_solver_results = {method: [] for method in selected_exact_methods}
    per_instance_iterative_results = {method: [] for method in selected_lagrangian_methods}
    if selected_exact_methods:
        print(f"Running JCC exact solver baselines: {selected_exact_methods}")
    for instance_idx, bound_problem in enumerate(bound_problems):
        if selected_exact_methods:
            solver_results, _, _ = _run_jcc_solver_suite(
                problem=bound_problem,
                enabled=selected_exact_methods,
                baseline_specs=baseline_specs,
                verbose=False,
            )
            for method, payload in solver_results.items():
                per_instance_solver_results[method].append(payload)
        for method in selected_lagrangian_methods:
            print(f"Running JCC iterative baseline: {method} (instance {instance_idx})")
            midpoint = ((bound_problem.P_min + bound_problem.P_max) / 2).view(1, -1)
            payload = run_inn_lagrangian_baseline(
                bound_problem,
                midpoint,
                lag_args,
                method=method,
                seed=resolved_seed,
            )
            per_instance_iterative_results[method].append(payload)

    for method, per_instance_results in per_instance_solver_results.items():
        new_results[method] = _aggregate_jcc_solver_results(per_instance_results)
    for method, per_instance_results in per_instance_iterative_results.items():
        new_results[method] = _aggregate_jcc_iterative_results(per_instance_results)

    for payload in new_results.values():
        _attach_jcc_instance_batch_provenance(payload, instance_batch_provenance)
    summaries = {
        method: _jcc_record_summary(method, payload)
        for method, payload in new_results.items()
    }
    algorithm_configs = {
        method: {"solver_config": dict(solver_cfgs[method])}
        for method in selected_exact_methods
    }
    if "INN-PGD" in new_results:
        resolved_model_cfg, resolved_optimizer_cfg, resolved_train_cfg = resolved_inn_configs
        algorithm_configs["INN-PGD"] = {
            "model_config": dict(resolved_model_cfg),
            "optimizer_config": dict(resolved_optimizer_cfg),
            "training_config": dict(resolved_train_cfg),
        }
    algorithm_configs.update(
        {
            method: {
                "method": method,
                "optimizer_config": dict(lag_args),
                "initialization": "box_midpoint",
            }
            for method in selected_lagrangian_methods
        }
    )
    artifacts, _, active_results, _ = save_incremental_comparison_artifacts(
        output_dir,
        records=new_results,
        summaries=summaries,
        algorithm_order=selected_methods,
        run_identity=run_identity,
        algorithm_configs=algorithm_configs,
        manifest_metadata={
            "problem": "jcc_opf",
            "config_schema": _JCC_COMPARISON_CONFIG_SCHEMA,
            "num_bus": int(num_bus),
            "n_scenarios": int(problem_cfg["n_scenarios"]),
            "num_test_instance": int(num_test_instance),
        },
    )
    comparison_rows = _build_active_jcc_comparison_rows(
        bound_problems,
        active_results,
        instance_batch_provenance,
    )
    comparison_summary_rows = summarize_comparison_rows_by_method(comparison_rows)
    comparison_views = (
        build_multi_instance_comparison_views(comparison_rows, summary_rows=comparison_summary_rows)
        if num_test_instance > 1
        else build_comparison_views(comparison_rows, summary_rows=comparison_summary_rows)
    )
    metrics = build_jcc_comparison_metrics(
        num_bus=num_bus,
        n_scenarios=bound_problems[0].n_scenarios,
        results=active_results,
    )
    metrics["num_test_instance"] = num_test_instance
    metrics["test_instance_batch"] = instance_batch_provenance
    metrics["requested_methods"] = selected_methods
    metrics["active_methods"] = [name for name in _JCC_METHOD_ORDER if name in active_results]
    root = artifact_root(output_dir)
    if root is not None:
        comparison_json = save_json(root / "jcc_comparison_summary.json", comparison_summary_rows)
        comparison_csv = write_csv(
            root / "jcc_comparison_summary.csv",
            comparison_summary_rows,
            fieldnames=[
                "route",
                "method",
                "objective_mean",
                "feasibility_rate",
                "violation_mean",
                "chance_feasibility_rate_mean",
                "chance_feasibility_rate_min",
                "runtime_mean",
                "runtime_total",
                "num_instances",
            ],
        )
        artifacts.update(
            {
                "comparison_summary_json": artifact_ref(output_dir, comparison_json),
                "comparison_summary_csv": artifact_ref(output_dir, comparison_csv),
            }
        )

    return build_benchmark_payload(
        objective=comparison_views["objective"],
        feasible=comparison_views["feasible"],
        artifacts=artifacts,
        instance_rows=comparison_views["instance_rows"],
        method_summary_rows=comparison_views["method_summary_rows"],
        comparison_rows=comparison_views["comparison_rows"],
        comparison_summary=comparison_views["comparison_summary"],
        comparison_summary_rows=comparison_views["comparison_summary_rows"],
        best_method=comparison_views["best_method"],
        **metrics,
    )


__all__ = ["jcc_algorithm_comparison", "jcc_baseline_solver_sweep"]

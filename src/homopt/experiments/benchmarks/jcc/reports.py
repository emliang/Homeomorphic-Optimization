"""Shared JCC comparison helpers reused across benchmark entrypoints."""

from __future__ import annotations

import torch

from homopt.records.comparison import make_comparison_row, timing_extras_from_iter_time


def _evaluate_exact_chance_solution(problem, x_opt):
    """Evaluate one returned decision with the bound problem's exact JCC metric."""

    device = getattr(problem, "device", None)
    dtype = getattr(problem, "dtype", None)
    if dtype is None:
        dtype = getattr(getattr(problem, "P_min", None), "dtype", torch.float32)
    x_tensor = torch.as_tensor(x_opt, dtype=dtype, device=device).view(1, -1)
    evaluator = getattr(problem, "evaluate_chance_x", None)
    if callable(evaluator):
        with torch.no_grad():
            metrics = evaluator(x_tensor)
        scenario_feasibility = metrics["scenario_feasibility"]
        n_scenarios = int(scenario_feasibility.shape[1])
        n_feasible = int(scenario_feasibility.sum().item())
        chance_feasibility_rate = n_feasible / n_scenarios
        return {
            "chance_feasibility_rate": chance_feasibility_rate,
            "violation": max(
                0.0,
                (1.0 - float(problem.config["epsilon"])) - chance_feasibility_rate,
            ),
        }

    chance_feasibility_rate = float(problem.compute_scenario_feasibility(x_tensor).mean().item())
    violation = max(0.0, (1.0 - chance_feasibility_rate) - float(problem.config["epsilon"]))
    return {
        "chance_feasibility_rate": chance_feasibility_rate,
        "violation": violation,
    }


def build_jcc_method_row(problem, *, route, method, objective, x_opt, runtime_total, status, **extras):
    explicit_feasible = extras.pop("feasible", None)
    supplied_rate = extras.pop("chance_feasibility_rate", None)
    supplied_violation = extras.pop("violation", None)
    # INN-PGD can report an aggregate over several test instances, so its
    # supplied chance metrics remain authoritative.  Fixed ALM baselines mark
    # their trajectory as a surrogate and must always be reevaluated at the
    # returned bound-instance decision.
    force_x_evaluation = extras.get("violation_scope") == "lagrangian_surrogate"
    if supplied_rate is not None and not force_x_evaluation:
        chance_feasibility_rate = float(supplied_rate)
        violation = (
            max(0.0, (1.0 - chance_feasibility_rate) - float(problem.config["epsilon"]))
            if supplied_violation is None
            else float(supplied_violation)
        )
        feasible = bool(violation <= 1e-12 if explicit_feasible is None else explicit_feasible)
    elif x_opt is not None:
        exact = _evaluate_exact_chance_solution(problem, x_opt)
        chance_feasibility_rate = exact["chance_feasibility_rate"]
        violation = exact["violation"]
        feasible = bool(violation <= 1e-12)
        return make_comparison_row(
            route=route,
            method=method,
            objective=objective,
            feasible=feasible,
            violation=violation,
            runtime_total=runtime_total,
            status=status,
            chance_feasibility_rate=chance_feasibility_rate,
            inequality_violation=violation,
            **extras,
        )
    else:
        chance_feasibility_rate = 0.0
        violation = None
        feasible = False
    if explicit_feasible is not None:
        feasible = bool(explicit_feasible)
    return make_comparison_row(
        route=route,
        method=method,
        objective=objective,
        feasible=feasible,
        violation=violation,
        runtime_total=runtime_total,
        status=status,
        chance_feasibility_rate=chance_feasibility_rate,
        inequality_violation=violation,
        **extras,
    )


def build_jcc_solver_record(result):
    return {
        "num_bus": int(result["num_bus"]),
        "n_scenarios": int(result["n_scenarios"]),
        "solver": str(result["solver"]),
        "status": str(result["status"]),
        "runtime_sec": float(result["runtime_sec"]),
        "objective": result["objective"],
        "feasibility_rate": result["feasibility_rate"],
        "chance_satisfied": bool(result["chance_satisfied"]),
    }


def build_jcc_solver_method_row(problem, result):
    if result.get("x_optimal") is not None and hasattr(problem, "compute_scenario_feasibility"):
        return build_jcc_method_row(
            problem,
            route="solver",
            method=result["solver"],
            objective=result.get("objective_value"),
            x_opt=result.get("x_optimal"),
            runtime_total=result.get("runtime_sec", 0.0),
            status=result.get("status"),
            total_wall_time=result.get("runtime_sec"),
        )
    return make_comparison_row(
        route="solver",
        method=result["solver"],
        objective=result.get("objective"),
        feasible=result.get("chance_satisfied", result.get("chance_constraint_satisfied", False)),
        violation=max(0.0, (1.0 - float(result.get("feasibility_rate", 0.0) or 0.0)) - float(problem.config["epsilon"]))
        if hasattr(problem, "config")
        else None,
        runtime_total=result.get("runtime_sec", 0.0),
        status=result.get("status"),
        total_wall_time=result.get("runtime_sec"),
        chance_feasibility_rate=float(result.get("feasibility_rate", 0.0) or 0.0),
        num_bus=int(result["num_bus"]),
        n_scenarios=int(result["n_scenarios"]),
    )


def build_jcc_iterative_method_rows(
    problem,
    results,
    *,
    instance_index=None,
    instance_batch_input_fingerprint=None,
):
    """Build JCC iterative comparison rows for one bound instance.

    ``instance_index`` is attached only for a multi-instance comparison.  It
    keeps the existing singleton row schema unchanged while making every row
    traceable to the shared sampled batch when ``num_test_instance > 1``.
    """

    rows = []
    for method in ("INN-PGD", "ALM", "Penalty", "Prox-Penalty"):
        if method not in results:
            continue
        payload = results[method]
        extras = timing_extras_from_iter_time(
            payload.get("iter_time", []),
            total_wall_time=payload.get("total_wall_time"),
            inner_iter_time=payload.get("inner_iter_time"),
        )
        for key in (
            "chance_feasibility_rate",
            "per_instance_chance_feasibility_rates",
            "worst_instance_chance_feasibility_rate",
            "violation",
            "feasible",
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
            "final_lagrangian_violation",
            "final_surrogate_violation",
            "final_evaluation_violation",
            "violation_scope",
            "returned_point_kind",
            "returned_point_selection_metric",
            "returned_point_iteration",
        ):
            if key in payload:
                extras[key] = payload[key]
        row = build_jcc_method_row(
            problem,
            route="iterative",
            method=method,
            objective=payload.get("final_objective"),
            x_opt=payload.get("x_opt"),
            runtime_total=payload.get("total_wall_time", sum(payload.get("iter_time", []))),
            status=payload.get("status", "completed"),
            **extras,
        )
        if instance_index is not None:
            row["instance_index"] = int(instance_index)
        if instance_batch_input_fingerprint is not None:
            row["instance_batch_input_fingerprint"] = str(instance_batch_input_fingerprint)
        rows.append(row)
    return rows


def build_jcc_comparison_metrics(*, num_bus, n_scenarios, results):
    metrics = {
        "num_bus": int(num_bus),
        "n_scenarios": int(n_scenarios),
        "enabled_lagrangian_baselines": [
            method for method in ("ALM", "Penalty", "Prox-Penalty") if method in results
        ],
        **(
            {
                "inn_pgd_final_violation": results["INN-PGD"]["final_violation"],
                "inn_pgd_objective": results["INN-PGD"]["final_objective"],
                "inn_pgd_feasibility_rate": results["INN-PGD"]["chance_feasibility_rate"],
                "inn_pgd_worst_instance_chance_feasibility_rate": results["INN-PGD"].get(
                    "worst_instance_chance_feasibility_rate"
                ),
                "inn_pgd_training_constraint_surrogate": results["INN-PGD"].get(
                    "training_constraint_surrogate"
                ),
                "inn_pgd_training_surrogate_mode": results["INN-PGD"].get(
                    "training_surrogate_mode"
                ),
                "inn_pgd_training_surrogate_temperature": results["INN-PGD"].get(
                    "training_surrogate_temperature"
                ),
                "inn_pgd_training_surrogate_abs_smoothing": results["INN-PGD"].get(
                    "training_surrogate_abs_smoothing"
                ),
                "inn_pgd_bisection_feasibility_metric": results["INN-PGD"].get(
                    "bisection_feasibility_metric"
                ),
                "inn_pgd_final_evaluation_metric": results["INN-PGD"].get("final_evaluation_metric"),
                "inn_pgd_chance_epsilon": results["INN-PGD"].get("chance_epsilon"),
                "inn_pgd_train_test_split": results["INN-PGD"].get("train_test_split"),
            }
            if "INN-PGD" in results
            else {}
        ),
    }
    if "mixed_integer" in results:
        solver_result = results["mixed_integer"]
        metrics["solver_status"] = solver_result["status"]
        metrics["solver_feasibility_rate"] = solver_result["feasibility_rate"]
        metrics["solver_selected_scenario_rate"] = solver_result.get("selected_scenario_rate")
    if "cvar" in results:
        cvar_result = results["cvar"]
        metrics["cvar_status"] = cvar_result["status"]
        metrics["cvar_feasibility_rate"] = cvar_result["feasibility_rate"]
        metrics["cvar_objective"] = cvar_result["objective_value"]
    if "scenario" in results:
        scenario_result = results["scenario"]
        metrics["scenario_status"] = scenario_result["status"]
        metrics["scenario_feasibility_rate"] = scenario_result["feasibility_rate"]
        metrics["scenario_objective"] = scenario_result["objective_value"]
    if "ALM" in results:
        metrics["alm_final_violation"] = results["ALM"]["final_violation"]
        metrics["alm_final_surrogate_violation"] = results["ALM"].get(
            "final_lagrangian_violation",
            results["ALM"].get("final_surrogate_violation"),
        )
        metrics["alm_lagrangian_constraint_surrogate"] = results["ALM"].get(
            "lagrangian_constraint_surrogate"
        )
        metrics["alm_lagrangian_surrogate_mode"] = results["ALM"].get("lagrangian_surrogate_mode")
        metrics["alm_smooth_surrogate_temperature"] = results["ALM"].get("smooth_surrogate_temperature")
        metrics["alm_smooth_surrogate_abs_smoothing"] = results["ALM"].get(
            "smooth_surrogate_abs_smoothing"
        )
    if "Penalty" in results:
        metrics["penalty_final_violation"] = results["Penalty"]["final_violation"]
        metrics["penalty_final_surrogate_violation"] = results["Penalty"].get(
            "final_lagrangian_violation",
            results["Penalty"].get("final_surrogate_violation"),
        )
        metrics["penalty_lagrangian_constraint_surrogate"] = results["Penalty"].get(
            "lagrangian_constraint_surrogate"
        )
        metrics["penalty_lagrangian_surrogate_mode"] = results["Penalty"].get("lagrangian_surrogate_mode")
        metrics["penalty_smooth_surrogate_temperature"] = results["Penalty"].get(
            "smooth_surrogate_temperature"
        )
        metrics["penalty_smooth_surrogate_abs_smoothing"] = results["Penalty"].get(
            "smooth_surrogate_abs_smoothing"
        )
    if "Prox-Penalty" in results:
        metrics["prox_penalty_final_violation"] = results["Prox-Penalty"]["final_violation"]
        metrics["prox_penalty_final_surrogate_violation"] = results["Prox-Penalty"].get(
            "final_lagrangian_violation",
            results["Prox-Penalty"].get("final_surrogate_violation"),
        )
        metrics["prox_penalty_lagrangian_constraint_surrogate"] = results["Prox-Penalty"].get(
            "lagrangian_constraint_surrogate"
        )
        metrics["prox_penalty_lagrangian_surrogate_mode"] = results["Prox-Penalty"].get(
            "lagrangian_surrogate_mode")
        metrics["prox_penalty_smooth_surrogate_temperature"] = results["Prox-Penalty"].get(
            "smooth_surrogate_temperature"
        )
        metrics["prox_penalty_smooth_surrogate_abs_smoothing"] = results["Prox-Penalty"].get(
            "smooth_surrogate_abs_smoothing"
        )
    return metrics

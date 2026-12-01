"""Shared INN-PGD baseline helpers.

The INN-PGD experiments compare the learned feasible-map route against three
fixed-instance Lagrangian/penalty baselines:

* ALM: Lagrangian multiplier update plus quadratic penalty.
* Penalty: external penalty method without multiplier update.
* Prox-Penalty: proximal penalty method without multiplier update.
"""

from __future__ import annotations

import numpy as np
import torch

from homopt.optim import LagrangianOptimizer
from homopt.problems.evaluation import call_problem_constraint, evaluate_fixed_constraint_violation
from homopt.utils import synchronized_perf_counter

from .config import (
    align_outer_iterations_with_max_iterations,
    reject_iteration_budget_keys,
)
from homopt.experiments.method_specs.common import build_penalty_method_params


INN_LAGRANGIAN_BASELINE_ORDER = ("ALM", "Penalty", "Prox-Penalty")


def normalize_inn_lagrangian_baselines(baselines):
    resolved = []
    for name in baselines or []:
        label = str(name)
        if label not in INN_LAGRANGIAN_BASELINE_ORDER:
            raise ValueError(
                f"Unsupported INN-PGD iterative baseline: {label}. "
                f"Supported: {list(INN_LAGRANGIAN_BASELINE_ORDER)}"
            )
        if label not in resolved:
            resolved.append(label)
    return resolved


def inn_lagrangian_baseline_flags(method):
    method = str(method)
    if method == "ALM":
        return {"use_lagrangian": True, "use_penalty": True, "use_proximal": False}
    if method == "Penalty":
        return {"use_lagrangian": False, "use_penalty": True, "use_proximal": False}
    if method == "Prox-Penalty":
        return {"use_lagrangian": False, "use_penalty": True, "use_proximal": True}
    raise ValueError(
        f"Unsupported INN-PGD iterative baseline: {method}. "
        f"Supported: {list(INN_LAGRANGIAN_BASELINE_ORDER)}"
    )


def build_inn_lagrangian_common_config(seed, config):
    config = dict(config or {})
    invalid = sorted({"outer_learning_rate", "lr_decay", "stepsize_rule"}.intersection(config))
    if invalid:
        raise ValueError(
            f"Unsupported INN-PGD lagrangian_baseline_config keys: {invalid}. "
            "Use learning_rate, outer_lr_decay, and outer_stepsize_rule."
        )
    return {
        "seed": int(seed),
        "learning_rate": float(config["learning_rate"]),
        "inner_learning_rate": float(config["inner_learning_rate"]),
        "max_running_time": float(config["max_running_time"]),
        "convergence_threshold": float(config["convergence_threshold"]),
        "opt": str(config["opt"]),
        "momentum": float(config["momentum"]),
        "outer_lr_decay": float(config["outer_lr_decay"]),
        "inner_lr_decay": float(config["inner_lr_decay"]),
        "min_lr": float(config["min_lr"]),
        "inner_min_lr": float(config["inner_min_lr"]),
        "outer_stepsize_rule": str(config["outer_stepsize_rule"]),
        "verbose": bool(config["verbose"]),
        "verbose_interval": int(config["verbose_interval"]),
        "proximal_coef": float(config["proximal_coef"]),
    }


def build_inn_lagrangian_method_params(seed, baseline_config, *, max_iterations=None):
    reject_iteration_budget_keys(baseline_config, context="INN-PGD lagrangian_baseline_config")
    baseline_config = align_outer_iterations_with_max_iterations(
        baseline_config,
        max_iterations=max_iterations,
        context="INN-PGD lagrangian_baseline_config",
    )
    common = build_inn_lagrangian_common_config(seed, baseline_config)
    outer_iterations = int(baseline_config["outer_iterations"])
    inner_iterations = int(baseline_config["inner_iterations"])
    kwargs = {
        "outer_iterations": outer_iterations,
        "inner_iterations": inner_iterations,
        "dual_learning_rate": float(baseline_config["dual_learning_rate"]),
        "penalty_coef": float(baseline_config["penalty_coef"]),
        "penalty_growth": float(baseline_config["penalty_growth"]),
        "proximal_coef": float(baseline_config["proximal_coef"]),
        "max_penalty": float(baseline_config["max_penalty"]),
        "max_dual": float(baseline_config["max_dual"]),
        "inner_stepsize_rule": str(baseline_config["inner_stepsize_rule"]),
        "inner_solver": str(baseline_config["inner_solver"]),
        "lagrangian_gradient": str(baseline_config["lagrangian_gradient"]),
    }
    return {
        "common": common,
        **{
            method: build_penalty_method_params(common, **inn_lagrangian_baseline_flags(method), **kwargs)
            for method in INN_LAGRANGIAN_BASELINE_ORDER
        },
    }


def inn_lagrangian_feasibility_tol(config):
    return float((config or {}).get("feasibility_tol", (config or {}).get("convergence_threshold", 1e-5)))


def _numpy_or_value(value):
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    return value


def _trajectory_numpy(value):
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    values = list(value or [])
    if not values:
        return np.empty((0,))
    arrays = []
    for item in values:
        if torch.is_tensor(item):
            item = item.detach().cpu().numpy()
        arrays.append(np.asarray(item))
    return np.asarray(arrays)


def _sequence_or_empty(value):
    if value is None:
        return []
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    return list(value)


def _final_sequence_scalar(value):
    if value is None:
        return float("nan")
    if torch.is_tensor(value):
        array = value.detach().reshape(-1).cpu()
        return float(array[-1].item()) if array.numel() else float("nan")
    array = np.asarray(value, dtype=float).reshape(-1)
    return float(array[-1]) if array.size else float("nan")


def _evaluate_final_fixed_constraint(problem, x_opt):
    """Evaluate the canonical fixed-problem constraint at the returned point."""

    residual = call_problem_constraint(
        problem,
        x_opt,
        include_equalities=True,
        clip=False,
    )
    split = evaluate_fixed_constraint_violation(problem, residual)
    return float(split.full_violation.detach().max().item())


def _evaluate_final_fixed_objective(problem, x_opt):
    """Evaluate the canonical objective at the returned point."""

    with torch.no_grad():
        objective = problem.objective_x(x_opt)
    if torch.is_tensor(objective):
        return float(objective.detach().reshape(-1).mean().item())
    return float(np.asarray(objective, dtype=float).reshape(-1).mean())


def _evaluate_final_jcc_chance(problem, x_opt):
    """Return JCC-specific exact chance metrics when the bound problem exposes them."""

    evaluator = getattr(problem, "evaluate_chance_x", None)
    if not callable(evaluator):
        return None
    with torch.no_grad():
        metrics = evaluator(x_opt)
    chance_violation = float(metrics["chance_violation"].detach().max().item())
    return {
        "chance_feasibility_rate": float(metrics["feasibility_rate"].detach().mean().item()),
        "chance_residual": float(metrics["chance_residual"].detach().max().item()),
        "chance_violation": chance_violation,
        "final_violation": chance_violation,
        "final_evaluation_violation": chance_violation,
        "feasible": bool(chance_violation <= 1e-12),
        "chance_epsilon": float(problem.config["epsilon"]),
        "final_evaluation_metric": str(
            getattr(problem, "final_evaluation_metric", "sampled_chance_constraint_v1")
        ),
    }


def run_inn_lagrangian_baseline(problem, initial_point, base_args, *, method, seed):
    params = {
        **base_args,
        **inn_lagrangian_baseline_flags(method),
    }
    optimizer = LagrangianOptimizer(problem, params)
    runtime_device = getattr(problem, "device", None)
    run_start_time = synchronized_perf_counter(runtime_device)
    run_result = optimizer.optimize(
        initial_point=initial_point,
        verbose=bool(params.get("verbose", False)),
        seed=seed,
    )
    total_wall_time = synchronized_perf_counter(runtime_device) - run_start_time
    x_opt = run_result.final_decision
    x_traj = run_result.decision_trajectory
    obj_traj = run_result.objective_trajectory
    cons_traj = run_result.violation_trajectory
    per_iter_time = run_result.per_iter_time
    optimizer_metrics = dict(run_result.extra_metrics or {})
    x_np = _numpy_or_value(x_opt)
    trajectory_final_objective = _final_sequence_scalar(obj_traj)
    final_surrogate_violation = _final_sequence_scalar(cons_traj)
    result = {
        "x_opt": x_np,
        "x_solved": x_np,
        "x_traj": _trajectory_numpy(x_traj),
        "obj_traj": _numpy_or_value(obj_traj),
        "cons_traj": _numpy_or_value(cons_traj),
        "surrogate_violation_traj": _numpy_or_value(cons_traj),
        "violation_scope": "lagrangian_surrogate",
        "iter_time": list(per_iter_time),
        "total_wall_time": total_wall_time,
        "outer_iter_time": _sequence_or_empty(optimizer_metrics.get("outer_iter_time", [])),
        "inner_iter_time": _sequence_or_empty(optimizer_metrics.get("inner_iter_time", [])),
        "final_objective": _evaluate_final_fixed_objective(problem, x_opt),
        "trajectory_final_objective": trajectory_final_objective,
        "final_violation": _evaluate_final_fixed_constraint(problem, x_opt),
        "final_surrogate_violation": final_surrogate_violation,
        "trajectory_final_surrogate_violation": final_surrogate_violation,
        "final_first_order_lagrangian_gap": optimizer_metrics.get("final_first_order_lagrangian_gap"),
        "first_order_lagrangian_gap_traj": _sequence_or_empty(
            optimizer_metrics.get("first_order_lagrangian_gap_traj", [])
        ),
        "lagrangian_gradient": params.get("lagrangian_gradient"),
    }
    result.update(optimizer_metrics)
    exact_jcc_metrics = _evaluate_final_jcc_chance(problem, x_opt)
    if exact_jcc_metrics is not None:
        result.update(exact_jcc_metrics)
    return result

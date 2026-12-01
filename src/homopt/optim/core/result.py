"""Optimizer result packing and metric collection helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch


@dataclass
class OptimizerRunResult:
    """Canonical optimizer-loop result before benchmark serialization."""

    final_decision: Any
    decision_trajectory: Any
    objective_trajectory: Any
    violation_trajectory: Any
    per_iter_time: Any
    last_trans_time: float = 0.0
    latent_trajectory: Any | None = None
    extra_metrics: dict[str, Any] | None = None


@dataclass
class ParametricOptimizerRunResult:
    """Canonical result for batched parametric optimizers with latent trajectories."""

    final_decision: Any
    decision_trajectory: Any
    latent_trajectory: Any
    objective_trajectory: Any
    violation_trajectory: Any
    per_iter_time: Any
    extra_metrics: dict[str, Any] | None = None


def _pack_run_result(
    final_decision,
    decision_trajectory,
    objective_trajectory,
    violation_trajectory,
    per_iter_time,
    *,
    last_trans_time=0.0,
    latent_trajectory=None,
    extra_metrics=None,
):
    result = {
        'x_traj': decision_trajectory,
        'obj_traj': _as_numpy(objective_trajectory),
        'cons_traj': _as_numpy(violation_trajectory),
        'iter_time': per_iter_time,
        'last_trans_time': last_trans_time,
        'x_solved': _as_numpy(final_decision),
    }
    if latent_trajectory is not None:
        result['z_traj'] = latent_trajectory
    if extra_metrics:
        result.update(extra_metrics)
    return result


def _as_numpy(value):
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _pack_optimizer_run_result(run_result, *, extra_metrics=None):
    metrics = {}
    if run_result.extra_metrics:
        metrics.update(run_result.extra_metrics)
    if extra_metrics:
        metrics.update(extra_metrics)
    return _pack_run_result(
        run_result.final_decision,
        run_result.decision_trajectory,
        run_result.objective_trajectory,
        run_result.violation_trajectory,
        run_result.per_iter_time,
        last_trans_time=run_result.last_trans_time,
        latent_trajectory=run_result.latent_trajectory,
        extra_metrics=metrics,
    )


def _normalize_optimizer_result(raw_result, *, optimizer, extra_metrics=None):
    """Normalize optimizer outputs into the benchmark record dictionary."""

    del optimizer
    if not isinstance(raw_result, OptimizerRunResult):
        raise TypeError("FixedOptimizer.optimize must return OptimizerRunResult.")
    return _pack_optimizer_run_result(raw_result, extra_metrics=extra_metrics)


def _normalize_parametric_optimizer_result(raw_result, *, optimizer, extra_metrics=None):
    """Normalize a typed parametric result into the shared record vocabulary."""

    del optimizer
    if not isinstance(raw_result, ParametricOptimizerRunResult):
        raise TypeError(
            "ParametricOptimizer.optimize must return ParametricOptimizerRunResult."
        )
    metrics = {}
    if raw_result.extra_metrics:
        metrics.update(raw_result.extra_metrics)
    if extra_metrics:
        metrics.update(extra_metrics)
    return _pack_run_result(
        raw_result.final_decision,
        raw_result.decision_trajectory,
        raw_result.objective_trajectory,
        raw_result.violation_trajectory,
        raw_result.per_iter_time,
        latent_trajectory=raw_result.latent_trajectory,
        extra_metrics=metrics,
    )


def _last_sequence_scalar(value):
    if value is None or len(value) == 0:
        return None
    if torch.is_tensor(value):
        return float(value.reshape(-1)[-1].detach().cpu().item())
    array = np.asarray(value, dtype=float).reshape(-1)
    if array.size == 0:
        return None
    return float(array[-1])


_PAYLOAD_TRAJECTORY_METRICS = {
    "outer_iter_time": "outer_iter_time",
    "inner_iter_time": "inner_iter_time",
    "inner_step_counts": "inner_step_counts",
    "solver_iter_time": "solver_iter_time",
    "first_order_lagrangian_gap": "first_order_lagrangian_gap_traj",
    "eq_violation": "eq_violation_traj",
    "ineq_violation": "ineq_violation_traj",
    "full_violation": "full_violation_traj",
}


def payload_trajectory_metrics(payload):
    """Convert named loop telemetry into explicit run-result metrics."""

    metrics = {}
    for payload_key, record_key in _PAYLOAD_TRAJECTORY_METRICS.items():
        value = payload.get(payload_key)
        if value is not None:
            metrics[record_key] = _as_numpy(value)
    gap = metrics.get("first_order_lagrangian_gap_traj")
    if gap is not None:
        final_gap = _last_sequence_scalar(gap)
        if final_gap is not None:
            metrics["final_first_order_lagrangian_gap"] = final_gap
    return metrics


__all__ = [
    "OptimizerRunResult",
    "ParametricOptimizerRunResult",
    "payload_trajectory_metrics",
    *[name for name in globals() if name.startswith("_") and not name.startswith("__")],
]

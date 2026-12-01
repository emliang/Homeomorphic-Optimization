"""Central execution boundary for optimizer timing and result normalization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from homopt.optim.base import FixedOptimizerBase, ParametricOptimizerBase
from homopt.problems.binding import require_problem_instance_batch
from homopt.problems.instances import instance_batch_provenance
from homopt.utils import synchronized_perf_counter

from .result import (
    OptimizerRunResult,
    ParametricOptimizerRunResult,
    _normalize_optimizer_result,
    _normalize_parametric_optimizer_result,
)


@dataclass(frozen=True)
class FixedOptimizerExecution:
    """Typed fixed-optimizer output paired with its serializable record."""

    result: OptimizerRunResult
    record: dict[str, Any]
    total_wall_time: float


@dataclass(frozen=True)
class ParametricOptimizerExecution:
    """Typed parametric output paired with its serializable record."""

    result: ParametricOptimizerRunResult
    record: dict[str, Any]
    total_wall_time: float


def _measure_optimizer_call(optimizer, call):
    runtime_device = getattr(getattr(optimizer, "problem", None), "device", None)
    start = synchronized_perf_counter(runtime_device)
    result = call()
    elapsed = synchronized_perf_counter(runtime_device) - start
    return result, float(elapsed)


def _build_execution_metrics(
    *,
    total_wall_time,
    extra_metrics,
    post_run_metrics,
):
    metrics = {"total_wall_time": total_wall_time}
    if post_run_metrics is not None:
        collected = post_run_metrics()
        if collected:
            metrics.update(collected)
    if extra_metrics:
        metrics.update(extra_metrics)
    return metrics


def execute_fixed_optimizer(
    optimizer,
    *,
    initial_point=None,
    verbose=False,
    seed=2025,
    extra_metrics=None,
    post_run_metrics=None,
):
    """Execute one fixed optimizer through the canonical timing boundary."""

    if not isinstance(optimizer, FixedOptimizerBase):
        raise TypeError(
            "execute_fixed_optimizer requires FixedOptimizerBase; "
            f"got {type(optimizer).__name__}."
        )
    raw_result, total_wall_time = _measure_optimizer_call(
        optimizer,
        lambda: optimizer.optimize(initial_point, verbose=verbose, seed=seed),
    )
    metrics = _build_execution_metrics(
        total_wall_time=total_wall_time,
        extra_metrics=extra_metrics,
        post_run_metrics=post_run_metrics,
    )
    record = _normalize_optimizer_result(
        raw_result,
        optimizer=optimizer,
        extra_metrics=metrics,
    )
    # A fixed optimizer returns its terminal iterate unless it has explicitly
    # recorded another point-selection policy in its typed result.
    record.setdefault("returned_point_kind", "final")
    record.setdefault("returned_point_selection_metric", None)
    return FixedOptimizerExecution(
        result=raw_result,
        record=record,
        total_wall_time=total_wall_time,
    )


def execute_parametric_optimizer(
    optimizer,
    *,
    instance_batch,
    initial_point=None,
    verbose=False,
    seed=2025,
    extra_metrics=None,
    post_run_metrics=None,
):
    """Execute one parametric optimizer without routing it through a fixed API."""

    if not isinstance(optimizer, ParametricOptimizerBase):
        raise TypeError(
            "execute_parametric_optimizer requires ParametricOptimizerBase; "
            f"got {type(optimizer).__name__}."
        )
    instance_batch = require_problem_instance_batch(
        optimizer.problem,
        instance_batch,
        consumer="execute_parametric_optimizer",
    )
    raw_result, total_wall_time = _measure_optimizer_call(
        optimizer,
        lambda: optimizer.optimize(
            initial_point=initial_point,
            input_params=instance_batch.inputs,
            objective_params=instance_batch.objectives,
            verbose=verbose,
            seed=seed,
        ),
    )
    metrics = _build_execution_metrics(
        total_wall_time=total_wall_time,
        extra_metrics=extra_metrics,
        post_run_metrics=post_run_metrics,
    )
    metrics["instance_batch_provenance"] = instance_batch_provenance(instance_batch)
    record = _normalize_parametric_optimizer_result(
        raw_result,
        optimizer=optimizer,
        extra_metrics=metrics,
    )
    record.setdefault("returned_point_kind", "final")
    record.setdefault("returned_point_selection_metric", None)
    return ParametricOptimizerExecution(
        result=raw_result,
        record=record,
        total_wall_time=total_wall_time,
    )


__all__ = [
    "FixedOptimizerExecution",
    "ParametricOptimizerExecution",
    "execute_fixed_optimizer",
    "execute_parametric_optimizer",
]

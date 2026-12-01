"""Run-record normalization and summaries for experiment benchmarks."""

from __future__ import annotations

import numpy as np

from homopt.experiments.common.runtime import final_scalar


SCALAR_TIMING_FIELDS = (
    "total_wall_time",
    "last_trans_time",
    "initial_transform_time",
    "final_transform_time",
    "initial_ip_time",
)
SEQUENCE_TIMING_FIELDS = ("outer_iter_time", "inner_iter_time", "solver_iter_time")


def _add_inner_step_time_summary(summary, record):
    """Summarize actual ALM inner steps without redefining legacy timing fields."""

    counts = np.asarray(record.get("inner_step_counts", []), dtype=float).reshape(-1)
    if not counts.size:
        return
    if not np.isfinite(counts).all() or (counts < 0).any() or not np.equal(counts, np.floor(counts)).all():
        raise ValueError("inner_step_counts must contain finite nonnegative integers.")
    inner_times = np.asarray(record.get("inner_iter_time", []), dtype=float).reshape(-1)
    if inner_times.size and inner_times.size != counts.size:
        raise ValueError(
            "inner_step_counts and inner_iter_time must have one entry per completed outer iteration."
        )
    total_steps = int(counts.sum())
    summary["total_inner_steps"] = total_steps
    if total_steps and inner_times.size:
        summary["mean_inner_step_time"] = float(inner_times.sum()) / total_steps

def _add_timing_summary(summary, record):
    for key in SCALAR_TIMING_FIELDS:
        if record.get(key) is not None:
            summary[key] = float(record.get(key) or 0.0)
    for key in SEQUENCE_TIMING_FIELDS:
        values = np.asarray(record.get(key, []), dtype=float).reshape(-1)
        if values.size:
            summary[f"total_{key}"] = float(values.sum())
            summary[f"mean_{key}"] = float(values.mean())
    _add_inner_step_time_summary(summary, record)


def summarize_run_record(record, *, reference_objective=None, include_total_iter_time=False):
    final_objective = final_scalar(record["obj_traj"])
    final_violation = final_scalar(record["cons_traj"])
    summary = {
        "final_objective": final_objective,
        "final_violation": final_violation,
        "iterations": int(len(record["iter_time"])),
    }
    if include_total_iter_time:
        summary["total_iter_time"] = float(sum(record["iter_time"]))
    for key in (
        "returned_point_kind",
        "returned_point_selection_metric",
        "returned_point_iteration",
    ):
        if key in record:
            summary[key] = record[key]
    _add_timing_summary(summary, record)
    if reference_objective is not None:
        if abs(float(reference_objective)) <= 1e-12:
            summary["objective_gap"] = None
        else:
            summary["objective_gap"] = float(abs(final_objective - float(reference_objective)) / abs(float(reference_objective)))
    return summary


def run_algorithm_suite(algorithms, run_record, summarize_record):
    records = {}
    summaries = {}
    for algorithm in algorithms:
        record = run_record(algorithm)
        records[algorithm] = record
        summaries[algorithm] = summarize_record(record)
    return records, summaries

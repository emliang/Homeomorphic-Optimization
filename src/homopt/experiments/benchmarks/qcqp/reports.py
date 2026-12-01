"""QCQP rows, metrics, and comparison views."""

from __future__ import annotations

import numpy as np
import torch

from homopt.records.artifacts import load_incremental_comparison_artifacts
from homopt.problems import bind_problem_instance


QCQP_INN_METHOD_NAME = "INN-PGD"


def load_qcqp_inn_record(output_dir):
    records, _, _, _ = load_incremental_comparison_artifacts(
        output_dir,
        algorithms=[QCQP_INN_METHOD_NAME],
    )
    return records[QCQP_INN_METHOD_NAME]


def evaluate_qcqp_instance_decision(
    problem,
    instance,
    decision,
    *,
    feasibility_tol,
    index,
):
    """Evaluate one final decision with the bound QCQP's canonical constraints."""

    bound_problem = bind_problem_instance(problem, instance)
    x = torch.as_tensor(
        decision,
        device=getattr(bound_problem, "device", getattr(problem, "device", "cpu")),
        dtype=getattr(bound_problem, "dtype", getattr(problem, "dtype", torch.get_default_dtype())),
    ).reshape(1, -1)
    with torch.inference_mode():
        objective_value = float(bound_problem.objective_x(x).reshape(-1)[0].detach().cpu().item())
        residual = bound_problem.constraint_x(x, clip=True)
        violation_value = float(residual.reshape(-1).max().detach().cpu().item()) if residual.numel() else 0.0
    objective = objective_value if np.isfinite(objective_value) else None
    violation = violation_value if np.isfinite(violation_value) else float("inf")
    return {
        "index": int(index),
        "objective": objective,
        "violation": violation,
        "feasible": bool(np.isfinite(violation) and violation <= float(feasibility_tol)),
    }


def evaluate_qcqp_instance_decisions(problem, instance_batch, decisions, *, feasibility_tol):
    """Evaluate a decision batch under one shared research reporting tolerance."""

    if torch.is_tensor(decisions):
        rows = [decisions[idx] for idx in range(int(decisions.shape[0]))]
    else:
        array = np.asarray(decisions)
        if array.ndim == 1:
            array = array.reshape(1, -1)
        rows = [array[idx] for idx in range(int(array.shape[0]))]
    if len(rows) != len(instance_batch):
        raise ValueError(
            "QCQP final decisions must align one-to-one with the shared instance batch: "
            f"decisions={len(rows)}, instances={len(instance_batch)}."
        )
    return [
        evaluate_qcqp_instance_decision(
            problem,
            instance_batch.get_instance(idx),
            decision,
            feasibility_tol=feasibility_tol,
            index=idx,
        )
        for idx, decision in enumerate(rows)
    ]


def extract_qcqp_inn_instance_metrics_from_record(record, n_samples, *, feasibility_tol):
    obj_hist = np.asarray(record.get("obj_traj", []), dtype=float).reshape(-1)
    cons_hist = np.asarray(record.get("cons_traj", []), dtype=float).reshape(-1)
    per_iter = np.asarray(record.get("iter_time", []), dtype=float).reshape(-1)
    final_metrics = list(record.get("final_instance_metrics") or [])
    if final_metrics:
        if len(final_metrics) != int(n_samples):
            raise ValueError(
                "QCQP INN record final_instance_metrics does not match num_test_instance: "
                f"metrics={len(final_metrics)}, num_test_instance={int(n_samples)}."
            )
        final_obj = np.asarray([row["objective"] for row in final_metrics], dtype=float)
        final_cons = np.asarray([row["violation"] for row in final_metrics], dtype=float)
    else:
        if obj_hist.size < n_samples or cons_hist.size < n_samples:
            raise ValueError(
                "QCQP INN record does not contain enough final instance metrics: "
                f"obj={obj_hist.size}, cons={cons_hist.size}, num_test_instance={int(n_samples)}."
            )
        final_obj = obj_hist[-n_samples:]
        final_cons = np.maximum(cons_hist[-n_samples:], 0.0)
    final_cons = np.where(np.isfinite(final_cons), final_cons, float("inf"))
    total_runtime = float(record.get("total_wall_time")) if record.get("total_wall_time") is not None else (
        float(per_iter.sum()) if per_iter.size > 0 else float("nan")
    )
    per_sample_runtime = total_runtime / n_samples if n_samples > 0 and np.isfinite(total_runtime) else float("nan")
    return [
        {
            "index": idx,
            "objective": float(final_obj[idx]) if np.isfinite(final_obj[idx]) else None,
            "violation": float(final_cons[idx]),
            "feasible": bool(np.isfinite(final_cons[idx]) and final_cons[idx] <= float(feasibility_tol)),
            "runtime_est": float(per_sample_runtime),
        }
        for idx in range(n_samples)
    ]


def load_qcqp_inn_instance_metrics(output_dir, n_samples, *, feasibility_tol):
    """Load final INN-PGD instance metrics from the active comparison record."""

    if output_dir is None:
        raise ValueError("QCQP INN metrics require output_dir so the comparison record manifest can be loaded.")
    record = load_qcqp_inn_record(output_dir)
    return extract_qcqp_inn_instance_metrics_from_record(
        record,
        n_samples,
        feasibility_tol=feasibility_tol,
    )


def summarize_qcqp_inn_record(record, n_samples, *, feasibility_tol):
    rows = extract_qcqp_inn_instance_metrics_from_record(
        record,
        n_samples,
        feasibility_tol=feasibility_tol,
    )
    obj = [r["objective"] for r in rows if r.get("objective") is not None]
    vio = [r["violation"] for r in rows if r.get("violation") is not None]
    rt = [r["runtime_est"] for r in rows if np.isfinite(r.get("runtime_est", np.nan))]
    return {
        "objective_mean": float(np.mean(obj)) if obj else None,
        "feasibility_rate": float(np.mean([1.0 if r.get("feasible", False) else 0.0 for r in rows])) if rows else 0.0,
        "violation_mean": float(np.mean(vio)) if vio else None,
        "violation_max": float(np.max(vio)) if vio else None,
        "runtime_mean": float(np.mean(rt)) if rt else None,
        "runtime_total": float(np.sum(rt)) if rt else None,
    }


def summarize_qcqp_sweep_rows(rows):
    """Summarize incomparable QCQP dimensions without selecting a false winner."""

    rows = list(rows)
    feasible_count = sum(bool(row.get("feasible")) for row in rows)
    return {
        "objective": None,
        "feasible": bool(rows) and feasible_count == len(rows),
        "num_cases": len(rows),
        "num_feasible_cases": feasible_count,
        "failed_case_count": len(rows) - feasible_count,
    }

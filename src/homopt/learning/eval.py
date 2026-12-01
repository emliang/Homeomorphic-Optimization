"""Shared evaluation helpers for learning-based prediction routes."""

from __future__ import annotations

import torch

from homopt.problems.evaluation import evaluate_parametric_constraint_violation


def _objective_xy(problem, input_params, y, objective_batch=None):
    return problem.objective_xy(
        input_params,
        y,
        objective_batch=objective_batch,
    )


def _solution_error(prediction, reference):
    if reference is None:
        return None
    diff = prediction - reference.to(dtype=prediction.dtype, device=prediction.device)
    return {
        "mse": float(diff.pow(2).mean().item()),
        "mae": float(diff.abs().mean().item()),
        "max": float(diff.abs().max().item()),
    }


def _max_violation_per_instance(violation):
    if violation.shape[1] == 0:
        return violation.new_zeros((violation.shape[0],))
    return violation.max(dim=1).values


def summarize_prediction_route(
    problem,
    input_params,
    predictor,
    refiner,
    tol=1e-8,
    include_predictions=False,
    objective_batch=None,
    reference_y=None,
):
    """Evaluate a predictor and optional refiner on a shared `(input_params, y)` contract."""

    raw_y = predictor.predict(input_params)
    refined_y = refiner.refine(problem, input_params, raw_y)
    return summarize_prediction_decisions(
        problem,
        input_params,
        raw_y,
        refined_y,
        predictor_name=predictor.name,
        refiner_name=refiner.name,
        tol=tol,
        include_predictions=include_predictions,
        objective_batch=objective_batch,
        reference_y=reference_y,
    )


def summarize_prediction_decisions(
    problem,
    input_params,
    raw_y,
    refined_y,
    *,
    predictor_name,
    refiner_name,
    tol=1e-8,
    include_predictions=False,
    objective_batch=None,
    reference_y=None,
):
    """Evaluate already-computed predictions without including work in runtime."""

    raw_obj = _objective_xy(problem, input_params, raw_y, objective_batch=objective_batch)
    refined_obj = _objective_xy(problem, input_params, refined_y, objective_batch=objective_batch)
    raw_constraint_violation = evaluate_parametric_constraint_violation(
        problem,
        problem.constraint_residual_xy(input_params, raw_y, clip=False),
    )
    refined_constraint_violation = evaluate_parametric_constraint_violation(
        problem,
        problem.constraint_residual_xy(input_params, refined_y, clip=False),
    )

    raw_violation = _max_violation_per_instance(raw_constraint_violation)
    refined_violation = _max_violation_per_instance(refined_constraint_violation)
    raw_feasibility_rate = float((raw_violation <= tol).float().mean().item())
    refined_feasibility_rate = float((refined_violation <= tol).float().mean().item())

    summary = {
        "predictor": str(predictor_name),
        "refiner": str(refiner_name),
        "raw_objective_mean": float(raw_obj.mean().item()),
        "refined_objective_mean": float(refined_obj.mean().item()),
        "raw_feasibility_rate": raw_feasibility_rate,
        "refined_feasibility_rate": refined_feasibility_rate,
        "raw_violation_mean": float(raw_violation.mean().item()),
        "refined_violation_mean": float(refined_violation.mean().item()),
        "objective_improvement_mean": float((raw_obj - refined_obj).mean().item()),
        "violation_reduction_mean": float((raw_violation - refined_violation).mean().item()),
    }
    if reference_y is not None:
        reference_y = reference_y.to(dtype=raw_y.dtype, device=raw_y.device)
        reference_obj = _objective_xy(problem, input_params, reference_y, objective_batch=objective_batch)
        denom = torch.clamp(reference_obj.abs(), min=1e-12)
        raw_error = _solution_error(raw_y, reference_y)
        refined_error = _solution_error(refined_y, reference_y)
        summary.update(
            {
                "reference_objective_mean": float(reference_obj.mean().item()),
                "raw_objective_gap_mean": float(((raw_obj - reference_obj).abs() / denom).mean().item()),
                "refined_objective_gap_mean": float(((refined_obj - reference_obj).abs() / denom).mean().item()),
                "raw_solution_mse": raw_error["mse"],
                "raw_solution_mae": raw_error["mae"],
                "raw_solution_max_error": raw_error["max"],
                "refined_solution_mse": refined_error["mse"],
                "refined_solution_mae": refined_error["mae"],
                "refined_solution_max_error": refined_error["max"],
            }
        )
    if include_predictions:
        summary["raw_predictions"] = raw_y.detach().cpu().numpy()
        summary["refined_predictions"] = refined_y.detach().cpu().numpy()
    return summary


__all__ = ["summarize_prediction_decisions", "summarize_prediction_route"]

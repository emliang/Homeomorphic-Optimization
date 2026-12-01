"""Problem-owned constraint invocation and parametric evaluation helpers."""

from __future__ import annotations

import torch

from homopt.utils.signatures import supports_keyword

from homopt.constraints import (
    ConstraintViolationSplit,
    _constraint_indices,
    _select_constraint_block,
    evaluate_fixed_constraint_violation,
    normalize_fixed_constraint_residual,
    split_fixed_constraint_residual,
)


def call_problem_constraint(problem, x, *, include_equalities, clip):
    constraint_x = problem.constraint_x
    kwargs = {}
    if supports_keyword(constraint_x, "clip"):
        kwargs["clip"] = clip
    if supports_keyword(constraint_x, "eq_cons"):
        kwargs["eq_cons"] = bool(include_equalities)
    return constraint_x(x, **kwargs)


def normalize_constraint_violation(cons):
    """Standardize parametric constraint tensors to ``B x m`` when possible.

    This compatibility helper retains the existing learning-route convention:
    a one-dimensional tensor represents one residual per batch element and is
    reshaped to ``B x 1``.  It is intentionally separate from
    :func:`normalize_fixed_constraint_residual`, where a one-dimensional
    residual is interpreted as the full constraint vector for one x-space
    decision.
    """

    if isinstance(cons, torch.Tensor):
        if cons.ndim == 0:
            return cons.view(1, 1)
        if cons.ndim == 1:
            return cons.view(-1, 1)
    return cons


def evaluate_parametric_constraint_violation(problem, residual):
    """Return nonnegative violations for a parametric residual batch.

    Parametric families may declare ``ineq_cons`` and ``eq_cons`` when their
    raw residual contains signed equality rows.  Families without an explicit
    split retain the established contract that ``constraint_residual_xy``
    returns nonnegative equality violations itself (for example, ``abs(h)``).
    """

    normalized = normalize_constraint_violation(residual)
    if not isinstance(normalized, torch.Tensor):
        normalized = torch.as_tensor(normalized)
    ineq_indices = _constraint_indices(problem, "ineq_cons")
    eq_indices = _constraint_indices(problem, "eq_cons")
    if ineq_indices is None and eq_indices is None:
        return torch.clamp(normalized, min=0)

    inequality = (
        normalized.new_zeros((normalized.shape[0], 0))
        if ineq_indices is None
        else _select_constraint_block(
            normalized,
            ineq_indices,
            kind="Inequality",
            problem=problem,
        )
    )
    equality = (
        normalized.new_zeros((normalized.shape[0], 0))
        if eq_indices is None
        else _select_constraint_block(
            normalized,
            eq_indices,
            kind="Equality",
            problem=problem,
        )
    )
    return torch.cat(
        (
            torch.clamp(inequality, min=0),
            equality.abs(),
        ),
        dim=1,
    )


def is_fixed_problem_feasible(problem, x, *, tol=1e-6):
    """Evaluate fixed-problem feasibility with explicit equality semantics."""

    residual = call_problem_constraint(
        problem,
        x,
        include_equalities=True,
        clip=False,
    )
    violation = evaluate_fixed_constraint_violation(problem, residual)
    return violation.full_violation.max() <= float(tol)


def is_parametric_problem_feasible(problem, input_params, y, *, tol=1e-6):
    """Evaluate parametric feasibility without treating signed equalities as inequalities."""

    residual = problem.constraint_residual_xy(input_params, y, clip=False)
    violation = evaluate_parametric_constraint_violation(problem, residual)
    if violation.numel() == 0:
        return torch.tensor(True, device=violation.device)
    return violation.max() <= float(tol)


__all__ = [
    "ConstraintViolationSplit",
    "call_problem_constraint",
    "evaluate_fixed_constraint_violation",
    "evaluate_parametric_constraint_violation",
    "is_fixed_problem_feasible",
    "is_parametric_problem_feasible",
    "normalize_constraint_violation",
    "normalize_fixed_constraint_residual",
    "split_fixed_constraint_residual",
]

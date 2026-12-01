"""Constraint residual and violation helpers for optimizers."""

from __future__ import annotations

import torch

from homopt.constraints import evaluate_fixed_constraint_violation
from homopt.utils import supports_keyword


def resolve_lagrangian_constraint_channel(problem, params):
    """Resolve the problem-owned residual channel used by an ALM-family run.

    A fixed problem may choose its optimization surrogate from the explicit
    optimizer parameters by implementing ``resolve_lagrangian_constraint``.
    The resolver returns a mapping with a callable ``residual_fn``, a stable
    ``name`` for artifacts, and optional flat ``metadata``.  Problems that do
    not implement the hook retain the canonical legacy behavior.
    """

    resolver = getattr(problem, "resolve_lagrangian_constraint", None)
    if callable(resolver):
        channel = resolver(dict(params))
        if not isinstance(channel, dict):
            raise TypeError(
                "problem.resolve_lagrangian_constraint(params) must return a mapping with "
                "residual_fn, name, and optional metadata."
            )
        residual_fn = channel.get("residual_fn")
        name = channel.get("name")
        metadata = channel.get("metadata", {})
    else:
        residual_fn = getattr(problem, "lagrangian_constraint_x", problem.constraint_x)
        name = getattr(problem, "lagrangian_constraint_surrogate", "canonical_constraint_v1")
        metadata = {}

    if not callable(residual_fn):
        raise TypeError("The resolved ALM constraint channel must provide a callable residual_fn.")
    if not isinstance(metadata, dict):
        raise TypeError("The resolved ALM constraint channel metadata must be a dictionary.")
    return {
        "residual_fn": residual_fn,
        "name": str(name),
        "metadata": dict(metadata),
    }


def _constraint_layout(problem):
    ncon = getattr(problem, "ncon", 0)
    n_eq = getattr(problem, "n_eq", 0)
    ineq_cons = getattr(problem, "ineq_cons", None)
    eq_cons = getattr(problem, "eq_cons", None)
    if ineq_cons is None and eq_cons is not None:
        dual_dim = n_eq if n_eq else ncon
    elif eq_cons is None:
        dual_dim = ncon
    else:
        dual_dim = ncon + n_eq
    return dual_dim, ineq_cons, eq_cons


def _constraint_residual(problem, x, *, equality_only=False, residual_fn=None):
    """Evaluate one optimizer-selected fixed-problem residual channel.

    ``residual_fn`` is normally omitted, which preserves the canonical
    ``problem.constraint_x`` evaluation channel.  ALM-family optimizers may
    explicitly supply a problem-owned surrogate such as
    ``problem.lagrangian_constraint_x``; this keeps their primal gradient,
    dual update, penalty control, and stopping logic on the same constraint.
    """

    if equality_only:
        eq_constraint = getattr(problem, "eq_constraint_x", None)
        if eq_constraint is not None:
            return eq_constraint(x)
    constraint_x = problem.constraint_x if residual_fn is None else residual_fn
    if supports_keyword(constraint_x, "eq_cons"):
        return constraint_x(x, clip=False, eq_cons=True)
    return constraint_x(x, clip=False)


def _constraint_violation(problem, x, *, equality_only=False, residual_fn=None):
    residual = _constraint_residual(
        problem,
        x,
        equality_only=equality_only,
        residual_fn=residual_fn,
    )
    if residual.numel() == 0:
        return torch.zeros(1, 1, device=x.device, dtype=x.dtype)
    if equality_only:
        return residual.abs().max().view(1, -1)
    split = evaluate_fixed_constraint_violation(problem, residual)
    return split.full_violation.max().view(1, -1)


def _constraint_violation_split(problem, x, *, residual_fn=None):
    residual = _constraint_residual(
        problem,
        x,
        equality_only=False,
        residual_fn=residual_fn,
    )
    split = evaluate_fixed_constraint_violation(problem, residual)
    return {
        "eq_violation": split.equality_max_violation,
        "ineq_violation": split.inequality_max_violation,
        "full_violation": split.full_violation,
    }


def _evaluate_fixed_problem_state(problem, x, *, residual_fn=None):
    """Build one objective/violation payload for a fixed point.

    The optional residual channel lets ALM record its optimization surrogate
    without redefining the canonical problem constraint used for final
    evaluation and reporting.
    """

    split = _constraint_violation_split(problem, x, residual_fn=residual_fn)
    return {
        "objective": problem.objective_x(x),
        "violation": split["full_violation"],
        "decision": x,
        **split,
    }


def _constraint_violation_summary(problem, x):
    split = _constraint_violation_split(problem, x)
    eq_violation = float(split["eq_violation"].detach().max().item())
    ineq_violation = float(split["ineq_violation"].detach().max().item())
    return eq_violation, ineq_violation, max(eq_violation, ineq_violation)


def _is_better_candidate(violation, objective, best_violation, best_objective, *, violation_tolerance=1e-12):
    return violation < best_violation or (
        violation <= best_violation + float(violation_tolerance)
        and objective < best_objective
    )


_CONSTRAINT_SPLIT_TRACK_NAMES = ("eq_violation", "ineq_violation", "full_violation")


__all__ = [name for name in globals() if name.startswith("_") and not name.startswith("__")]

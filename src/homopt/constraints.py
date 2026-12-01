"""Shared fixed-constraint residual interpretation.

This module is intentionally neutral: optimizers choose a problem-owned raw
residual channel, while problem reports choose the canonical channel.  Both use
the same split and violation semantics defined here.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ConstraintViolationSplit:
    """Signed residual blocks and their nonnegative violations.

    Inequality residuals follow ``g(x) <= 0`` and are converted with
    ``relu(g)``. Equality residuals are converted with ``abs(h)``.
    ``equality_*`` remains ``None`` when a problem declares no equality block.
    """

    residual: torch.Tensor
    inequality_residual: torch.Tensor
    equality_residual: torch.Tensor | None
    inequality_violation: torch.Tensor
    equality_violation: torch.Tensor | None

    @property
    def inequality_max_violation(self):
        """Return the maximum inequality violation for each decision row."""

        return _max_per_row(self.inequality_violation)

    @property
    def equality_max_violation(self):
        """Return the maximum equality violation, or zeros when none exist."""

        if self.equality_violation is None:
            return torch.zeros_like(self.inequality_max_violation)
        return _max_per_row(self.equality_violation)

    @property
    def full_violation(self):
        """Return the maximum violation for each decision row."""

        return torch.maximum(self.inequality_max_violation, self.equality_max_violation)


def normalize_fixed_constraint_residual(residual):
    """Normalize a fixed-problem residual without changing its sign semantics."""

    if not isinstance(residual, torch.Tensor):
        residual = torch.as_tensor(residual)
    if residual.ndim == 0:
        return residual.view(1, 1)
    if residual.ndim == 1:
        return residual.view(1, -1)
    return residual


def _constraint_indices(problem, attribute):
    indices = getattr(problem, attribute, None)
    if indices is None:
        return None
    return tuple(int(index) for index in indices)


def _select_constraint_block(residual, indices, *, kind, problem):
    if not indices:
        return residual.new_zeros((residual.shape[0], 0))
    width = int(residual.shape[1])
    if min(indices) < -width or max(indices) >= width:
        raise IndexError(
            f"{kind} constraint indices {list(indices)} exceed residual width {width} "
            f"for {type(problem).__name__}."
        )
    return residual[:, list(indices)]


def split_fixed_constraint_residual(problem, residual):
    """Split a signed fixed residual into its declared ineq/eq blocks.

    A channel including equalities must include every declared residual at its
    stated index. Missing blocks fail loudly rather than being inferred from a
    separate problem method.
    """

    residual = normalize_fixed_constraint_residual(residual)
    ineq_indices = _constraint_indices(problem, "ineq_cons")
    eq_indices = _constraint_indices(problem, "eq_cons")
    if ineq_indices is None and eq_indices is None:
        return residual, None

    inequality_residual = (
        residual.new_zeros((residual.shape[0], 0))
        if ineq_indices is None
        else _select_constraint_block(
            residual,
            ineq_indices,
            kind="Inequality",
            problem=problem,
        )
    )
    equality_residual = (
        None
        if eq_indices is None or not eq_indices
        else _select_constraint_block(
            residual,
            eq_indices,
            kind="Equality",
            problem=problem,
        )
    )
    return inequality_residual, equality_residual


def _max_per_row(values):
    if values.numel() == 0:
        return values.new_zeros((values.shape[0], 1))
    return values.max(dim=1, keepdim=True).values


def evaluate_fixed_constraint_violation(problem, residual):
    """Build a common fixed-problem split from a raw residual channel.

    The caller selects the problem-owned channel with ``clip=False``. This may
    be the canonical constraint for final reporting or an explicit ALM
    surrogate for optimizer telemetry; interpretation remains identical.
    """

    normalized_residual = normalize_fixed_constraint_residual(residual)
    inequality_residual, equality_residual = split_fixed_constraint_residual(
        problem,
        normalized_residual,
    )
    inequality_violation = torch.clamp(inequality_residual, min=0)
    equality_violation = None if equality_residual is None else equality_residual.abs()
    return ConstraintViolationSplit(
        residual=normalized_residual,
        inequality_residual=inequality_residual,
        equality_residual=equality_residual,
        inequality_violation=inequality_violation,
        equality_violation=equality_violation,
    )


__all__ = [
    "ConstraintViolationSplit",
    "evaluate_fixed_constraint_violation",
    "normalize_fixed_constraint_residual",
    "split_fixed_constraint_residual",
]

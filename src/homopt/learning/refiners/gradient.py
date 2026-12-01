"""Gradient-based refinement policies."""

from __future__ import annotations

from math import isfinite

import torch

from homopt.problems.evaluation import evaluate_parametric_constraint_violation

from ..base import BaseRefiner
from .common import infeasible_mask


class DiffProjectionRefiner(BaseRefiner):
    name = "diff_projection"

    def __init__(self, *, steps=30, lr=1e-3, momentum=0.5, tol=1e-8):
        self.steps = int(steps)
        self.lr = float(lr)
        self.momentum = float(momentum)
        self.tol = float(tol)
        if self.steps <= 0:
            raise ValueError("DiffProjectionRefiner.steps must be positive.")
        if not isfinite(self.lr) or self.lr <= 0.0:
            raise ValueError("DiffProjectionRefiner.lr must be a finite positive float.")
        if not isfinite(self.momentum) or self.momentum < 0.0 or self.momentum >= 1.0:
            raise ValueError("DiffProjectionRefiner.momentum must lie in [0, 1).")
        if not isfinite(self.tol) or self.tol < 0.0:
            raise ValueError("DiffProjectionRefiner.tol must be a finite nonnegative float.")

    def refine(self, problem, input_params, y_pred, **kwargs):
        del kwargs
        out = y_pred.detach().clone()
        infeasible = infeasible_mask(problem, input_params, y_pred, self.tol)
        if not bool(torch.any(infeasible)):
            return out
        input_sub = input_params[infeasible]
        y_sub = out[infeasible]
        velocity = torch.zeros_like(y_sub)
        for _ in range(self.steps):
            y_var = y_sub.detach().requires_grad_(True)
            violation = evaluate_parametric_constraint_violation(
                problem,
                problem.constraint_residual_xy(input_sub, y_var, clip=False),
            )
            if bool(torch.all(violation.max(dim=1).values <= self.tol)):
                y_sub = y_var.detach()
                break
            # Each row is an independent parametric instance. Summing the
            # separable row penalties keeps its gradient invariant to the
            # number of other instances in the evaluation batch.
            penalty = violation.square().sum()
            grad = torch.autograd.grad(penalty, y_var, create_graph=False)[0]
            velocity = (1 - self.momentum) * grad + self.momentum * velocity
            y_sub = (y_var - self.lr * velocity).detach()
        out[infeasible] = y_sub
        return out


__all__ = ["DiffProjectionRefiner"]

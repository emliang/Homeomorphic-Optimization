"""Projection and linear-oracle wrappers for convex problems."""

import torch

from homopt.problems.base import BaseProblem, TensorRuntimeMixin
from homopt.problems.calculus import (
    autograd_penalty_gradient,
    explicit_lagrangian_gradient,
)


class _ConstraintViewProblem(BaseProblem, TensorRuntimeMixin):
    """Base for auxiliary objectives evaluated over another problem's constraints."""

    def __init__(self, x_init, problem):
        self.x_init = torch.as_tensor(x_init).detach().clone().view(1, -1)
        self.problem = problem
        self.nvar = problem.nvar
        self.ncon = problem.ncon
        self.n_eq = 0
        self.ineq_cons = range(self.ncon)
        self.eq_cons = None

    def constraint_x(self, x, clip=True):
        return self.problem.constraint_x(x, clip)

    def gradient_constraint_x(self, x, clip=True, dual_var=None):
        return self.problem.gradient_constraint_x(x, clip=clip, dual_var=dual_var)

    def gradient_lagrangian_x(self, x, dual_var, penalty_coef=None, proximal_coef=None, x_outer=None, method="explicit"):
        if method != "explicit":
            raise NotImplementedError(f"{type(self).__name__} supports only the explicit Lagrangian gradient.")
        return explicit_lagrangian_gradient(
            self,
            x,
            dual_var,
            penalty_coef,
            proximal_coef,
            x_outer,
        )

    def gradient_penalty_x(self, x):
        return autograd_penalty_gradient(self, x)


class ProjProblem(_ConstraintViewProblem):
    def objective_x(self, x):
        return torch.sum((x - self.x_init) ** 2, dim=-1, keepdim=True)

    def gradient_objective_x(self, x):
        return 2 * (x - self.x_init)

###################################################################
# Linear Optimization Oracle: Same constraint, Linear Objective
###################################################################
class LinearProblem(_ConstraintViewProblem):
    def __init__(self, x_init, problem):
        super().__init__(x_init, problem)
        # Store the linear objective coefficients
        self.gradient = self.problem.gradient_objective_x(self.x_init)

    def objective_x(self, x):
        return torch.sum(self.gradient * x, dim=-1, keepdim=True)

    def gradient_objective_x(self, x):
        return self.gradient

__all__ = ["LinearProblem", "ProjProblem"]

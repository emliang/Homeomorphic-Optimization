"""Explicit adapters between fixed x-space problems and parametric learning routes."""

from __future__ import annotations

from .base import ParametricProblemBase, _set_problem_runtime
from .evaluation import is_fixed_problem_feasible
from .instances import make_singleton_instance_batch
from homopt.utils.signatures import supports_keyword


def _call_with_optional_clip(fn, *args, clip=True):
    return fn(*args, clip=clip) if supports_keyword(fn, "clip") else fn(*args)


class FixedProblemParametricAdapter(ParametricProblemBase):
    """Expose one fixed problem with an explicit identity as a singleton family."""

    def __init__(self, problem, name=None):
        if isinstance(problem, ParametricProblemBase) or bool(getattr(problem, "is_parametric", False)):
            raise TypeError("FixedProblemParametricAdapter only wraps a fixed x-space problem.")
        missing = [attribute for attribute in ("nvar", "objective_x", "constraint_x") if not hasattr(problem, attribute)]
        if missing:
            raise TypeError(
                "FixedProblemParametricAdapter requires a fixed x-space problem "
                f"with nvar, objective_x, and constraint_x; missing {missing}."
            )
        self.problem = problem
        self.name = name or type(problem).__name__
        self.nvar = getattr(problem, "nvar")
        self.n_constraints = getattr(problem, "n_constraints", None)
        eq_cons = getattr(problem, "eq_cons", None)
        declared_equalities = bool(list(eq_cons)) if eq_cons is not None else False
        self.has_eq = bool(
            getattr(problem, "has_eq", False)
            or declared_equalities
            or int(getattr(problem, "n_eq", 0) or 0) > 0
        )
        self.is_parametric = True

    def objective_xy(self, input_params, y, objective_batch=None):
        del input_params, objective_batch
        return self.problem.objective_x(y)

    def constraint_residual_xy(self, input_params, y, clip=True):
        del input_params
        return _call_with_optional_clip(self.problem.constraint_x, y, clip=clip)

    def project_xy(self, input_params, y):
        del input_params
        project = getattr(self.problem, "project", None)
        return project(y) if callable(project) else y

    def is_feasible_xy(self, input_params, y, tol=1e-6):
        del input_params
        return is_fixed_problem_feasible(self.problem, y, tol=tol)

    def sample_instance_batch(self, n_instances=1, seed=2025, **kwargs):
        del seed, kwargs
        if int(n_instances) != 1:
            raise ValueError(
                "FixedProblemParametricAdapter is a singleton family and requires n_instances=1; "
                f"got {int(n_instances)}."
            )
        return make_singleton_instance_batch(self)

    def _build_bound_instance(
        self,
        input_data,
        objective_data=None,
        *,
        instance_id=None,
    ):
        del input_data, objective_data, instance_id
        return self.problem

    def instance_identity_payload(self):
        identity = getattr(self.problem, "instance_identity_payload", None)
        if not callable(identity):
            raise TypeError(
                "FixedProblemParametricAdapter requires the fixed problem to implement "
                "instance_identity_payload() with its mathematical data."
            )
        return {
            "implementation": f"{type(self).__module__}.{type(self).__qualname__}",
            "name": str(self.name),
            "fixed_problem": {
                "implementation": f"{type(self.problem).__module__}.{type(self.problem).__qualname__}",
                "nvar": int(self.nvar),
                "parameters": identity(),
            },
        }

    def with_runtime(self, device=None, dtype=None):
        _set_problem_runtime(self.problem, device=device, dtype=dtype)
        return self

    def __getattr__(self, name):
        return getattr(self.problem, name)


__all__ = ["FixedProblemParametricAdapter"]

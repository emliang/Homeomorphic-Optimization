"""Semantic base interfaces for fixed and parametric optimizers."""

from __future__ import annotations

from abc import ABC, abstractmethod

from homopt.problems.binding import require_fixed_problem, require_parametric_family


class FixedOptimizerBase(ABC):
    """Optimizer operating on one bound, fixed x-space problem."""

    name: str = "optimizer"
    supports_mapping: bool = False
    problem_kind: str = "fixed"

    def __init__(self, problem=None, params=None, hom_map=None):
        self.problem = None if problem is None else require_fixed_problem(
            problem,
            consumer=type(self).__name__,
        )
        self.params = params or {}
        self.hom_map = hom_map
        self.device = getattr(self.problem, "device", None)

    @abstractmethod
    def optimize(self, initial_point=None, verbose=False, seed=2025):
        """Run optimization and return an ``OptimizerRunResult``."""

    def set_problem(self, problem):
        self.problem = require_fixed_problem(problem, consumer=type(self).__name__)
        self.device = getattr(self.problem, "device", None)
        return self


class ParametricOptimizerBase(ABC):
    """Optimizer operating on a batch drawn from a parametric problem family."""

    name: str = "parametric_optimizer"
    problem_kind: str = "parametric"

    def __init__(self, problem=None, params=None, model=None):
        self.problem = None if problem is None else require_parametric_family(
            problem,
            consumer=type(self).__name__,
        )
        self.params = dict(params or {})
        self.model = model

    @abstractmethod
    def optimize(
        self,
        initial_point=None,
        verbose=False,
        seed=2025,
        *,
        input_params,
        objective_params=None,
    ):
        """Run batched optimization and return a ``ParametricOptimizerRunResult``."""

    def set_problem(self, problem):
        self.problem = require_parametric_family(problem, consumer=type(self).__name__)
        return self


__all__ = ["FixedOptimizerBase", "ParametricOptimizerBase"]

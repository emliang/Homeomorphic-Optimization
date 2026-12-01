"""Optimization algorithms namespace."""

from __future__ import annotations

from importlib import import_module


_SYMBOL_TO_TARGET = {
    "AdamOptimizer": ("homopt.optim.core", "AdamOptimizer"),
    "FixedOptimizerBase": ("homopt.optim.base", "FixedOptimizerBase"),
    "FrankWolfeOptimizer": ("homopt.optim.first_order", "FrankWolfeOptimizer"),
    "GDOptimizer": ("homopt.optim.core", "GDOptimizer"),
    "EqualityConstrainedALMOptimizer": ("homopt.optim.alm", "EqualityConstrainedALMOptimizer"),
    "HomALMOptimizer": ("homopt.optim.alm", "HomALMOptimizer"),
    "HomPGDOptimizer": ("homopt.optim.first_order", "HomPGDOptimizer"),
    "INNPGDOptimizer": ("homopt.optim.inn", "INNPGDOptimizer"),
    "LagrangianOptimizer": ("homopt.optim.alm", "LagrangianOptimizer"),
    "LinearizedALMOptimizer": ("homopt.optim.alm", "LinearizedALMOptimizer"),
    "NormalizedGDOptimizer": ("homopt.optim.core", "NormalizedGDOptimizer"),
    "ParametricOptimizerBase": ("homopt.optim.base", "ParametricOptimizerBase"),
    "PGDOptimizer": ("homopt.optim.first_order", "PGDOptimizer"),
    "RadialDualOptimizer": ("homopt.optim.first_order", "RadialDualOptimizer"),
    "StiefelALMEQPGDOptimizer": ("homopt.optim.manifolds", "StiefelALMEQPGDOptimizer"),
    "StiefelRetractionALMOptimizer": ("homopt.optim.manifolds", "StiefelRetractionALMOptimizer"),
    "StiefelRetractionOptimizer": ("homopt.optim.manifolds", "StiefelRetractionOptimizer"),
    "run_algorithm": ("homopt.optim.dispatch", "run_algorithm"),
    "execute_fixed_optimizer": ("homopt.optim.core", "execute_fixed_optimizer"),
    "execute_parametric_optimizer": ("homopt.optim.core", "execute_parametric_optimizer"),
}


def __getattr__(name):
    if name not in _SYMBOL_TO_TARGET:
        raise AttributeError(name)
    module_name, attr_name = _SYMBOL_TO_TARGET[name]
    module = import_module(module_name)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value

__all__ = [
    "AdamOptimizer",
    "FixedOptimizerBase",
    "FrankWolfeOptimizer",
    "GDOptimizer",
    "EqualityConstrainedALMOptimizer",
    "HomALMOptimizer",
    "HomPGDOptimizer",
    "INNPGDOptimizer",
    "LagrangianOptimizer",
    "LinearizedALMOptimizer",
    "NormalizedGDOptimizer",
    "ParametricOptimizerBase",
    "PGDOptimizer",
    "RadialDualOptimizer",
    "StiefelALMEQPGDOptimizer",
    "StiefelRetractionALMOptimizer",
    "StiefelRetractionOptimizer",
    "run_algorithm",
    "execute_fixed_optimizer",
    "execute_parametric_optimizer",
]

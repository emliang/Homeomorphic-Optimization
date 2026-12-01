"""Stable public optimizer-core contracts.

Implementation helpers stay in their owning submodules.  Optimizers import
them explicitly so dependency edges are visible in source.
"""

from .result import (
    OptimizerRunResult,
    ParametricOptimizerRunResult,
    _normalize_optimizer_result,
    _normalize_parametric_optimizer_result,
)
from .execution import (
    FixedOptimizerExecution,
    ParametricOptimizerExecution,
    execute_fixed_optimizer,
    execute_parametric_optimizer,
)
from .updates import AdamOptimizer, GDOptimizer, NormalizedGDOptimizer

__all__ = [
    "AdamOptimizer",
    "GDOptimizer",
    "FixedOptimizerExecution",
    "NormalizedGDOptimizer",
    "OptimizerRunResult",
    "ParametricOptimizerExecution",
    "ParametricOptimizerRunResult",
    "_normalize_optimizer_result",
    "_normalize_parametric_optimizer_result",
    "execute_fixed_optimizer",
    "execute_parametric_optimizer",
]

"""Deterministic convex problem families."""

from .generators import create_test_problem
from .maxcut import BMSDP, MaxCutSDP, create_maxcut_problem
from .polynomial import (
    ConvexPolynomialGaugeEqProblem,
    ConvexPolynomialGaugeProblem,
    ConvexSOSPolynomialGaugeEqProblem,
    ConvexSOSPolynomialGaugeProblem,
)
from .standard import ConvexOpt, ConvexOptEq
from .star import PolyStarOpt, ToyStarOpt
from .wrappers import LinearProblem, ProjProblem

__all__ = [
    "BMSDP",
    "ConvexOpt",
    "ConvexOptEq",
    "ConvexPolynomialGaugeEqProblem",
    "ConvexPolynomialGaugeProblem",
    "ConvexSOSPolynomialGaugeEqProblem",
    "ConvexSOSPolynomialGaugeProblem",
    "LinearProblem",
    "MaxCutSDP",
    "PolyStarOpt",
    "ProjProblem",
    "ToyStarOpt",
    "create_maxcut_problem",
    "create_test_problem",
]

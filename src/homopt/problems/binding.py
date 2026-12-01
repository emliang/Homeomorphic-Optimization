"""Explicit conversion between parametric families and fixed problem instances."""

from __future__ import annotations

from .base import ParametricProblemBase
from .instances import ProblemInstanceBatch


def require_parametric_family(problem_family, *, consumer="parametric route"):
    """Validate that a consumer received a parametric family, not a fixed problem."""

    if not isinstance(problem_family, ParametricProblemBase):
        raise TypeError(
            f"{consumer} requires ParametricProblemBase; got {type(problem_family).__name__}."
        )
    return problem_family


def require_problem_instance_batch(problem_family, instance_batch, *, consumer="parametric route"):
    """Require a typed batch produced by exactly ``problem_family``."""

    family = require_parametric_family(problem_family, consumer=consumer)
    if not isinstance(instance_batch, ProblemInstanceBatch):
        raise TypeError(
            f"{consumer} requires ProblemInstanceBatch; got {type(instance_batch).__name__}."
        )
    if instance_batch.family_identity is None:
        raise ValueError(f"{consumer} received an instance batch without family provenance.")
    if instance_batch.family_identity != family.family_identity:
        raise ValueError(
            f"{consumer} received a batch from a different family configuration: "
            f"expected {family.family_identity.fingerprint}, "
            f"got {instance_batch.family_identity.fingerprint}."
        )
    return instance_batch


def require_fixed_problem(problem, *, consumer="fixed optimizer"):
    """Reject an unbound family while retaining compatibility with legacy x-space problems."""

    if isinstance(problem, ParametricProblemBase) or bool(getattr(problem, "is_parametric", False)):
        raise TypeError(
            f"{consumer} requires a fixed bound instance, not {type(problem).__name__}. "
            "Call family.bind_instance(instance) first, or explicitly wrap a fixed problem "
            "with FixedProblemParametricAdapter for a parametric route."
        )
    missing = [name for name in ("nvar", "objective_x", "constraint_x") if not hasattr(problem, name)]
    if missing:
        raise TypeError(
            f"{consumer} requires the fixed x-space protocol "
            f"(nvar, objective_x, constraint_x); {type(problem).__name__} is missing {missing}."
        )
    return problem


def sample_problem_instance_batch(problem_family, *, n_instances=1, seed=2025, **kwargs):
    """Sample a typed instance batch from an explicit parametric family."""

    family = require_parametric_family(problem_family, consumer="instance sampling")
    sampled = family.sample_instance_batch(n_instances=n_instances, seed=seed, **kwargs)
    sampled = require_problem_instance_batch(family, sampled, consumer="instance sampling")
    if len(sampled) != int(n_instances):
        raise ValueError(
            f"{type(family).__name__}.sample_instance_batch() returned {len(sampled)} "
            f"instances for a request of {int(n_instances)}."
        )
    return sampled


def bind_problem_instance(problem_family, instance):
    """Bind one sampled instance and validate its fixed x-space interface."""

    family = require_parametric_family(problem_family, consumer="instance binding")
    bound_problem = family.bind_instance(instance)
    return require_fixed_problem(bound_problem, consumer="instance binding")


def bind_singleton_problem_instance(problem_family, *, seed=2025, **kwargs):
    """Sample and bind one instance without ever treating a family as fixed."""

    instance_batch = sample_problem_instance_batch(
        problem_family,
        n_instances=1,
        seed=seed,
        **kwargs,
    )
    return bind_problem_instance(problem_family, instance_batch.get_instance(0))


__all__ = [
    "bind_problem_instance",
    "bind_singleton_problem_instance",
    "require_fixed_problem",
    "require_parametric_family",
    "require_problem_instance_batch",
    "sample_problem_instance_batch",
]

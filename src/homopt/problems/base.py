"""Problem contracts for fixed instances and parametric families.

Fixed x-space problems and parametric families deliberately use separate base
interfaces. Sampling and binding entrypoints live in
:mod:`homopt.problems.binding`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from math import prod

import torch

from homopt.utils import cast_tensors_to_dtype, move_tensors_to_device, resolve_torch_dtype
from .evaluation import (
    call_problem_constraint,
    is_fixed_problem_feasible,
    is_parametric_problem_feasible,
)
from .instances import (
    ProblemInstance,
    coerce_problem_instance_batch as _coerce_problem_instance_batch,
    problem_family_identity as _problem_family_identity,
)


class _RuntimeConfigurableProblem:
    """Shared runtime entrypoint for fixed problems and parametric families."""

    def with_runtime(self, device=None, dtype=None):
        _set_problem_runtime(self, device=device, dtype=dtype)
        return self


class BaseProblem(_RuntimeConfigurableProblem, ABC):
    """Fixed x-space problem contract.

    The legacy name is retained for public compatibility.  A fixed problem does
    not sample or bind instances; callers that need a parametric route must use
    :class:`FixedProblemParametricAdapter` explicitly.
    """

    nvar: int
    n_constraints: int | None = None
    name: str = "problem"
    has_eq: bool = False
    is_parametric: bool = False
    is_bound_instance: bool = False

    @abstractmethod
    def objective_x(self, x):
        """Return objective value(s) at x."""

    @abstractmethod
    def constraint_x(self, x, clip=True):
        """Return signed fixed-problem constraint residual(s) at ``x``.

        When a problem declares ``ineq_cons`` and/or ``eq_cons``, a call that
        includes equalities must return every declared residual at those column
        indices.  The shared optimizer/report evaluator applies ``relu`` to
        inequality columns and ``abs`` to equality columns; it does not repair
        or infer a missing equality block from a second problem method.
        """

    def lagrangian_constraint_x(self, x, clip=True, eq_cons=None):
        """Return the residual optimized by ALM-family methods.

        Most fixed problems optimize their canonical constraint directly.  A
        problem with a non-differentiable evaluation constraint may override
        this hook with a named smooth or subdifferentiable surrogate; ALM then
        uses that same channel for its primal, dual, penalty, and stopping
        operations while ``constraint_x`` remains the final evaluation metric.
        The surrogate must preserve the declared fixed residual layout so the
        shared violation splitter can record its telemetry unambiguously.
        """

        return call_problem_constraint(
            self,
            x,
            include_equalities=True if eq_cons is None else bool(eq_cons),
            clip=clip,
        )

    def resolve_lagrangian_constraint(self, params):
        """Choose this run's ALM residual channel without mutating the problem.

        Subclasses with several valid differentiable surrogates may override
        this hook and inspect ``params``.  The returned mapping is consumed by
        ALM-family optimizers and keeps a per-run selection from leaking into
        another baseline sharing the same bound problem instance.
        """

        del params
        return {
            "residual_fn": self.lagrangian_constraint_x,
            "name": str(getattr(self, "lagrangian_constraint_surrogate", "canonical_constraint_v1")),
            "metadata": {},
        }

    def objective(self, x):
        return self.objective_x(x)

    def instance_identity_payload(self):
        """Describe this fixed problem's mathematical data for explicit adaptation.

        Fixed optimization does not require an identity payload. A problem
        exposed through ``FixedProblemParametricAdapter`` must implement this
        hook with its objective and constraint data, excluding runtime caches.
        Subclasses that add mathematical data must extend the inherited payload.
        """

        raise NotImplementedError(
            f"{type(self).__name__} must implement instance_identity_payload() "
            "before it can be used with FixedProblemParametricAdapter."
        )

    def project(self, x):
        return x

    def is_feasible(self, x, tol=1e-6):
        return is_fixed_problem_feasible(self, x, tol=tol)


class BoundProblemBase(BaseProblem):
    """A fixed x-space view obtained by binding one family instance."""

    is_parametric = False
    is_bound_instance = True

    def __init__(self, *, source_family, instance_id=None):
        self.source_family = str(source_family)
        self.instance_id = None if instance_id is None else int(instance_id)


class ParametricProblemBase(_RuntimeConfigurableProblem, ABC):
    """Family contract for batched `(input_params, decision)` learning routes."""

    nvar: int
    n_constraints: int | None = None
    name: str = "parametric_problem"
    has_eq: bool = False
    is_parametric: bool = True

    def instance_identity_payload(self):
        """Return immutable family configuration used for instance provenance."""

        payload = {
            "implementation": f"{type(self).__module__}.{type(self).__qualname__}",
            "name": str(getattr(self, "name", type(self).__name__)),
            "nvar": int(getattr(self, "nvar", 0)),
            "n_constraints": getattr(self, "n_constraints", None),
        }
        for attribute in (
            "config",
            "problem_args",
            "base_config",
            "seed",
            "dataset_path",
            "A",
            "L",
            "U",
            "input_lower",
            "input_upper",
        ):
            if hasattr(self, attribute):
                payload[attribute] = getattr(self, attribute)
        return payload

    @property
    def family_identity(self):
        return _problem_family_identity(self)

    @abstractmethod
    def objective_xy(self, input_params, y, objective_batch=None):
        """Return objective values for a batch of inputs and decisions."""

    @abstractmethod
    def constraint_residual_xy(self, input_params, y, clip=True):
        """Return constraint residuals for a batch of inputs and decisions."""

    def project_xy(self, input_params, y):
        del input_params
        return y

    def _as_batch_tensor(self, value):
        """Normalize parametric inputs to this family's runtime and batch shape."""

        if not torch.is_tensor(value):
            value = torch.as_tensor(
                value,
                device=self.device,
                dtype=self.dtype,
            )
        else:
            value = value.to(device=self.device)
            if value.is_floating_point():
                value = value.to(dtype=self.dtype)
        return value.unsqueeze(0) if value.ndim == 1 else value

    def sample_instances(self, n_samples, seed=2025, **kwargs):
        del kwargs
        raise NotImplementedError(f"{type(self).__name__} does not implement sample_instances().")

    def conditioning_layout(self, input_params):
        """Describe the raw tensor layout consumed by conditional learning models.

        The family owns the meaning and shape of one sampled input.  Learning
        models may choose to flatten that input (for an MLP) or retain its last
        feature axis (for structured encoders such as PI or Mix), but must not
        infer a QCQP-specific layout from ad-hoc attributes such as ``n_qua``
        and ``npara``.  Families with non-tensor or more structured inputs can
        override this method with an equally explicit layout.
        """

        if not torch.is_tensor(input_params):
            raise TypeError(
                f"{type(self).__name__}.conditioning_layout() requires a batched tensor input; "
                "override it for a non-tensor parametric input representation."
            )
        if input_params.ndim < 1:
            raise ValueError(
                "conditioning_layout() requires a leading instance dimension; "
                f"got shape {tuple(input_params.shape)}."
            )
        input_shape = tuple(int(size) for size in input_params.shape[1:]) or (1,)
        if any(size < 1 for size in input_shape):
            raise ValueError(
                "conditioning_layout() requires non-empty per-instance input dimensions; "
                f"got shape {tuple(input_params.shape)}."
            )
        return {
            "version": 1,
            "kind": "generic_tensor",
            "input_shape": input_shape,
            "flat_dim": int(prod(input_shape)),
            "feature_dim": int(input_shape[-1]),
            "supported_encoders": ("none", "mlp", "pi"),
        }

    def instance_batch_metadata(self, *, n_instances, seed):
        """Return family-specific metadata for a sampled instance batch."""

        del n_instances, seed
        return {}

    def sample_instance_batch(self, n_instances=1, seed=2025, **kwargs):
        sampled = self.sample_instances(n_instances, seed=seed, **kwargs)
        metadata = self.instance_batch_metadata(n_instances=n_instances, seed=seed)
        return _coerce_problem_instance_batch(
            self,
            sampled,
            n_instances=n_instances,
            seed=seed,
            metadata=metadata,
        )

    def bind_instance(self, instance):
        """Bind one provenance-bearing instance through the family-owned builder."""

        if not isinstance(instance, ProblemInstance):
            raise TypeError(
                "instance binding requires ProblemInstance with family provenance; "
                "use a sampled batch's get_instance() or make_problem_instance()."
            )
        expected_identity = self.family_identity
        if instance.family_identity is None:
            raise ValueError(
                "ProblemInstance has no family identity. Sample it from the family before binding."
            )
        if instance.family_identity != expected_identity:
            raise ValueError(
                "Cannot bind an instance produced by a different family configuration: "
                f"expected {expected_identity.fingerprint}, "
                f"got {instance.family_identity.fingerprint}."
            )
        build_instance = getattr(self, "_build_bound_instance", None)
        if not callable(build_instance):
            raise NotImplementedError(
                f"{type(self).__name__} has no fixed bound-instance representation. "
                "It can only be used by a parametric learning route."
            )
        return build_instance(
            instance.input_data,
            objective_data=instance.objective_data,
            instance_id=instance.instance_id,
        )

    def is_feasible_xy(self, input_params, y, tol=1e-6):
        return is_parametric_problem_feasible(self, input_params, y, tol=tol)


def _set_problem_runtime(problem, device=None, dtype=None):
    if device is not None:
        if hasattr(problem, "to_device"):
            problem.to_device(device)
        else:
            move_tensors_to_device(problem, device)
    if dtype is not None:
        if hasattr(problem, "to_dtype"):
            problem.to_dtype(dtype)
        else:
            cast_tensors_to_dtype(problem, dtype)


class TensorRuntimeMixin:
    """Shared runtime helper for problem classes that only store tensor attributes."""

    def to_device(self, device):
        device = torch.device(device)
        return move_tensors_to_device(self, device)

    def to_dtype(self, dtype):
        """Cast floating tensor state and persist the effective runtime dtype."""

        dtype = resolve_torch_dtype(dtype)
        cast_tensors_to_dtype(self, dtype)
        self.dtype = dtype
        return self


__all__ = [
    "BaseProblem",
    "BoundProblemBase",
    "ParametricProblemBase",
    "TensorRuntimeMixin",
]

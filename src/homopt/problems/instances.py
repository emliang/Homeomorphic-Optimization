"""Validated data carriers and pure helpers for sampled problem instances."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from homopt.utils.identity import stable_fingerprint


INSTANCE_IDENTITY_VERSION = 1


@dataclass(frozen=True)
class ProblemFamilyIdentity:
    """Stable identity of the family configuration that produced an instance."""

    family: str
    implementation: str
    fingerprint: str
    schema_version: int = INSTANCE_IDENTITY_VERSION

    def to_dict(self):
        return {
            "family": self.family,
            "implementation": self.implementation,
            "fingerprint": self.fingerprint,
            "schema_version": int(self.schema_version),
        }


@dataclass(frozen=True)
class ProblemInstance:
    """One concrete member of a sampled parametric problem family."""

    family: str
    instance_id: int
    input_data: Any
    objective_data: Any = None
    metadata: dict = field(default_factory=dict)
    family_identity: ProblemFamilyIdentity | None = None

    def __post_init__(self):
        object.__setattr__(self, "family", str(self.family))
        object.__setattr__(self, "instance_id", int(self.instance_id))
        object.__setattr__(self, "metadata", dict(self.metadata or {}))


@dataclass(frozen=True)
class ProblemInstanceBatch:
    """A batch of family inputs and optional objective-side data."""

    family: str
    inputs: Any
    objectives: Any = None
    n_instances: int = 1
    metadata: dict = field(default_factory=dict)
    family_identity: ProblemFamilyIdentity | None = None

    def __post_init__(self):
        object.__setattr__(self, "family", str(self.family))
        object.__setattr__(self, "n_instances", int(self.n_instances))
        object.__setattr__(self, "metadata", dict(self.metadata or {}))
        if self.n_instances < 0:
            raise ValueError("ProblemInstanceBatch.n_instances must be non-negative.")

        payload_dims = []
        for label, payload in (("inputs", self.inputs), ("objectives", self.objectives)):
            dims = _payload_batch_dims(payload)
            if len(set(dims)) > 1:
                raise ValueError(f"{label} contains inconsistent leading batch dimensions: {sorted(set(dims))}.")
            if dims:
                payload_dims.append((label, dims[0]))
        mismatched = [(label, count) for label, count in payload_dims if count != self.n_instances]
        if mismatched:
            detail = ", ".join(f"{label}={count}" for label, count in mismatched)
            raise ValueError(
                f"ProblemInstanceBatch cardinality mismatch: n_instances={self.n_instances}, {detail}."
            )

        requested = self.metadata.get("requested_n_instances")
        if requested is not None and int(requested) != self.n_instances:
            raise ValueError(
                "ProblemInstanceBatch returned a different number of instances than requested: "
                f"requested={int(requested)}, actual={self.n_instances}."
            )

    def __len__(self):
        return int(self.n_instances)

    def get_instance(self, index):
        index = int(index)
        if index < 0 or index >= self.n_instances:
            raise IndexError(
                f"Problem instance index {index} is outside the valid range [0, {self.n_instances - 1}]."
            )
        return ProblemInstance(
            family=self.family,
            instance_id=index,
            input_data=index_instance_payload(self.inputs, index),
            objective_data=index_instance_payload(self.objectives, index),
            metadata=dict(self.metadata),
            family_identity=self.family_identity,
        )


def index_instance_payload(payload, index):
    """Extract one instance from a tensor or nested tuple/list payload."""

    if payload is None:
        return None
    if torch.is_tensor(payload):
        return payload[index]
    if isinstance(payload, np.ndarray):
        return payload[index]
    if isinstance(payload, (list, tuple)):
        return type(payload)(index_instance_payload(item, index) for item in payload)
    return payload


def instance_input_fingerprints(instance_batch):
    """Return one stable fingerprint for each member of a batch's input payload.

    Whole-batch fingerprints establish corpus identity, but cannot reveal that a
    smaller evaluation batch is a subset of a training corpus. Split checks
    therefore use these per-instance input fingerprints.
    """

    if not hasattr(instance_batch, "inputs"):
        raise TypeError("Instance fingerprints require an object exposing an inputs payload.")
    n_instances = infer_instance_count(instance_batch.inputs)
    return [
        stable_fingerprint(index_instance_payload(instance_batch.inputs, index))
        for index in range(n_instances)
    ]


def instance_batch_identity(instance_batch):
    """Return the compact identity of one sampled instance batch."""

    if not isinstance(instance_batch, ProblemInstanceBatch):
        raise TypeError(
            "Instance-batch identity requires ProblemInstanceBatch, got "
            f"{type(instance_batch).__name__}."
        )
    family_identity = instance_batch.family_identity
    if family_identity is None or not hasattr(family_identity, "to_dict"):
        raise ValueError("Instance-batch identity requires a family identity.")
    return {
        "family": str(instance_batch.family),
        "family_identity": family_identity.to_dict(),
        "n_instances": int(len(instance_batch)),
        "input_fingerprint": stable_fingerprint(instance_batch.inputs),
    }


def instance_batch_provenance(instance_batch):
    """Return full membership provenance for a persisted training record."""

    return {
        **instance_batch_identity(instance_batch),
        "instance_input_fingerprints": instance_input_fingerprints(instance_batch),
        "metadata": dict(instance_batch.metadata or {}),
    }


def require_disjoint_instance_batches(training_batch, evaluation_batch):
    """Validate one explicit train/evaluation split and return its provenance.

    Seeds alone are not a split contract: finite datasets and prefix samplers can
    return the same instances for different calls.  The per-instance hashes are
    therefore the authoritative overlap check.
    """

    training = instance_batch_provenance(training_batch)
    evaluation = instance_batch_provenance(evaluation_batch)
    if training_batch.family_identity != evaluation_batch.family_identity:
        raise ValueError("Training and evaluation batches belong to different problem families.")
    overlap = sorted(
        set(training["instance_input_fingerprints"])
        & set(evaluation["instance_input_fingerprints"])
    )
    if overlap:
        examples = ", ".join(value[:12] for value in overlap[:3])
        raise ValueError(
            "Parametric training and evaluation batches overlap "
            f"({len(overlap)} shared instance fingerprints; examples: {examples}). "
            "Choose a disjoint split before training or evaluating the predictor."
        )
    return {
        "policy": "disjoint_instance_fingerprints_v1",
        "training": instance_batch_identity(training_batch),
        "evaluation": instance_batch_identity(evaluation_batch),
        "overlap_count": 0,
    }


def _payload_batch_dims(payload):
    if payload is None:
        return []
    if torch.is_tensor(payload):
        return [int(payload.shape[0]) if payload.ndim > 0 else 1]
    if isinstance(payload, np.ndarray):
        return [int(payload.shape[0]) if payload.ndim > 0 else 1]
    if isinstance(payload, (list, tuple)):
        if not payload:
            return [0]
        nested = []
        for item in payload:
            nested.extend(_payload_batch_dims(item))
        return nested or [len(payload)]
    return []


def infer_instance_count(inputs, objectives=None):
    counts = []
    for label, payload in (("inputs", inputs), ("objectives", objectives)):
        dims = _payload_batch_dims(payload)
        if len(set(dims)) > 1:
            raise ValueError(f"{label} contains inconsistent leading batch dimensions: {sorted(set(dims))}.")
        if dims:
            counts.append((label, dims[0]))
    if counts:
        unique = {count for _, count in counts}
        if len(unique) > 1:
            detail = ", ".join(f"{label}={count}" for label, count in counts)
            raise ValueError(f"Problem instance payload cardinality mismatch: {detail}.")
        return int(counts[0][1])
    return 1


def problem_family_identity(problem_family):
    """Build the stable identity used to reject cross-family instance binding."""

    identity_payload = problem_family.instance_identity_payload()
    family = str(getattr(problem_family, "name", type(problem_family).__name__))
    implementation = f"{type(problem_family).__module__}.{type(problem_family).__qualname__}"
    return ProblemFamilyIdentity(
        family=family,
        implementation=implementation,
        fingerprint=stable_fingerprint(identity_payload),
    )


def make_problem_instance_batch(
    problem_family,
    *,
    inputs,
    objectives=None,
    n_instances=None,
    metadata=None,
):
    """Construct a validated batch with family provenance."""

    inferred = infer_instance_count(inputs, objectives) if n_instances is None else int(n_instances)
    return ProblemInstanceBatch(
        family=getattr(problem_family, "name", type(problem_family).__name__),
        inputs=inputs,
        objectives=objectives,
        n_instances=inferred,
        metadata=dict(metadata or {}),
        family_identity=problem_family_identity(problem_family),
    )


def make_problem_instance(
    problem_family,
    *,
    input_data,
    objective_data=None,
    instance_id=0,
    metadata=None,
):
    """Explicitly associate one externally supplied payload with a family."""

    return ProblemInstance(
        family=getattr(problem_family, "name", type(problem_family).__name__),
        instance_id=int(instance_id),
        input_data=input_data,
        objective_data=objective_data,
        metadata=dict(metadata or {}),
        family_identity=problem_family_identity(problem_family),
    )


def make_singleton_instance_batch(problem_family, *, metadata=None):
    payload = {"deterministic": True}
    if metadata:
        payload.update(dict(metadata))
    payload["requested_n_instances"] = 1
    return make_problem_instance_batch(
        problem_family,
        inputs=None,
        objectives=None,
        n_instances=1,
        metadata=payload,
    )


def coerce_problem_instance_batch(
    problem_family,
    sampled,
    *,
    n_instances,
    seed=2025,
    metadata=None,
):
    """Normalize family sampling output into the public batch carrier."""

    requested_metadata = dict(metadata or {})
    if isinstance(sampled, ProblemInstanceBatch):
        batch_metadata = dict(sampled.metadata)
        batch_metadata.setdefault("seed", int(seed))
        batch_metadata.setdefault("requested_n_instances", int(n_instances))
        batch_metadata.update(requested_metadata)
        return ProblemInstanceBatch(
            family=sampled.family,
            inputs=sampled.inputs,
            objectives=sampled.objectives,
            n_instances=sampled.n_instances,
            metadata=batch_metadata,
            family_identity=sampled.family_identity or problem_family_identity(problem_family),
        )
    if isinstance(sampled, tuple) and len(sampled) == 2:
        inputs, objectives = sampled
    else:
        inputs, objectives = sampled, None
    return make_problem_instance_batch(
        problem_family,
        inputs=inputs,
        objectives=objectives,
        n_instances=infer_instance_count(inputs, objectives),
        metadata={
            "seed": int(seed),
            "requested_n_instances": int(n_instances),
            **requested_metadata,
        },
    )


__all__ = [
    "ProblemFamilyIdentity",
    "ProblemInstance",
    "ProblemInstanceBatch",
    "coerce_problem_instance_batch",
    "index_instance_payload",
    "instance_batch_identity",
    "instance_batch_provenance",
    "instance_input_fingerprints",
    "make_problem_instance",
    "make_problem_instance_batch",
    "make_singleton_instance_batch",
    "problem_family_identity",
    "require_disjoint_instance_batches",
]

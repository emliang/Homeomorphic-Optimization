"""Shared train/evaluation split verification for parametric experiments."""

from __future__ import annotations

from homopt.problems.instances import instance_input_fingerprints
from homopt.utils import stable_fingerprint


def verify_disjoint_instance_split(
    training_record,
    evaluation_batch,
    *,
    training_seed,
    evaluation_seed,
    expected_training_family_identity=None,
    experiment_name="Parametric experiment",
):
    """Verify checkpoint provenance and reject exact train/evaluation overlap."""

    prefix = str(experiment_name)
    if not isinstance(training_record, dict):
        raise ValueError(
            f"{prefix} checkpoint has an invalid training record. "
            "Set retrain=True to generate a provenance-bearing checkpoint."
        )
    training_batch = training_record.get("training_instance_batch")
    if not isinstance(training_batch, dict):
        raise ValueError(
            f"{prefix} checkpoint lacks training-instance provenance. "
            "Set retrain=True to generate a provenance-bearing checkpoint."
        )
    try:
        recorded_training_seed = int(training_record["training_seed"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            f"{prefix} checkpoint lacks a valid training_seed. "
            "Set retrain=True to regenerate the checkpoint."
        ) from exc
    if recorded_training_seed != int(training_seed):
        raise ValueError(
            f"{prefix} checkpoint training_seed does not match train_config.training_seed. "
            "Set retrain=True to regenerate the checkpoint."
        )

    training_fingerprint = training_batch.get("input_fingerprint")
    training_members = training_batch.get("instance_input_fingerprints")
    training_family_identity = training_batch.get("family_identity")
    try:
        training_count = int(training_batch["n_instances"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            f"{prefix} checkpoint lacks complete per-instance training provenance. "
            "Set retrain=True to generate a provenance-bearing checkpoint."
        ) from exc
    if (
        not isinstance(training_fingerprint, str)
        or not isinstance(training_members, (list, tuple))
        or len(training_members) != training_count
        or not all(isinstance(value, str) for value in training_members)
    ):
        raise ValueError(
            f"{prefix} checkpoint lacks complete per-instance training provenance. "
            "Set retrain=True to generate a provenance-bearing checkpoint."
        )
    if (
        expected_training_family_identity is not None
        and training_family_identity != expected_training_family_identity
    ):
        raise ValueError(
            f"{prefix} checkpoint was trained for a different family identity. "
            "Set retrain=True to regenerate the checkpoint."
        )

    evaluation_members = instance_input_fingerprints(evaluation_batch)
    train_indices_by_fingerprint = {}
    for train_index, fingerprint in enumerate(training_members):
        train_indices_by_fingerprint.setdefault(fingerprint, []).append(train_index)
    overlap = [
        (train_index, evaluation_index)
        for evaluation_index, fingerprint in enumerate(evaluation_members)
        for train_index in train_indices_by_fingerprint.get(fingerprint, [])
    ]
    if overlap:
        examples = ", ".join(
            f"train[{train_index}]=test[{evaluation_index}]"
            for train_index, evaluation_index in overlap[:3]
        )
        raise ValueError(
            f"{prefix} training and evaluation instances overlap "
            f"({examples}; training_seed={int(training_seed)}, "
            f"evaluation_seed={int(evaluation_seed)}). Choose a disjoint "
            "train_config.training_seed and retrain the mapping."
        )
    provenance = {
        "policy": "disjoint_instance_inputs_v1",
        "training_seed": int(training_seed),
        "training_num_instances": training_count,
        "training_input_fingerprint": training_fingerprint,
        "evaluation_instance_seed": int(evaluation_seed),
        "evaluation_num_instances": int(len(evaluation_members)),
        "evaluation_input_fingerprint": stable_fingerprint(evaluation_batch.inputs),
        "overlap_count": 0,
    }
    if expected_training_family_identity is not None:
        provenance["training_family_identity"] = dict(expected_training_family_identity)
    return provenance


__all__ = ["verify_disjoint_instance_split"]

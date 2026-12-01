"""Shared model-training checkpoint helpers."""

from __future__ import annotations

import json
import hashlib
from pathlib import Path

import numpy as np

from homopt.utils.identity import canonicalize_identity, stable_fingerprint
from homopt.utils.io import atomic_save_numpy, atomic_write_text


TRAINING_IDENTITY_VERSION = 3


class _TrainingIdentityMismatch(ValueError):
    """Signal a valid bundle belonging to a different experiment revision."""


def _training_data_identity(data, args):
    """Describe the provenance-bearing training pool used by mapping learners."""

    args = dict(args or {})
    model_config = dict(
        args.get("model_config")
        or args.get("ipnn_model_config")
        or args.get("predictor_model_config")
        or {}
    )
    family_identity = getattr(data, "family_identity", None)
    if family_identity is None:
        serialized_family_identity = None
    elif hasattr(family_identity, "to_dict"):
        serialized_family_identity = family_identity.to_dict()
    else:
        raise TypeError(
            f"{type(data).__name__}.family_identity must expose to_dict() for training-cache provenance."
        )
    explicit_provenance = args.get("training_data_provenance")
    if explicit_provenance is not None:
        # Per-instance membership hashes belong in the NumPy training record,
        # where split audits consume them.  The JSON checkpoint identity needs
        # only the exact whole-corpus fingerprint and family identity.
        identity_keys = ("family", "family_identity", "n_instances", "input_fingerprint")
        explicit_provenance = {
            key: explicit_provenance[key]
            for key in identity_keys
            if key in explicit_provenance
        }
    return {
        "policy": "fixed_instance_batch_v1",
        "conditioning_contract": "family_conditioning_layout_v1",
        "family_identity": serialized_family_identity,
        "n_instances": model_config.get("n_samples"),
        "training_seed": model_config.get("training_seed", model_config.get("seed")),
        "instance_batch": explicit_provenance,
    }


def build_training_identity(*, data, args, model_filename, record_filename):
    """Fingerprint the payload and runtime needed to safely reuse a checkpoint."""

    payload = {
        "args": dict(args or {}),
        "model_filename": str(model_filename),
        "record_filename": str(record_filename),
        "training_data": _training_data_identity(data, args),
        "runtime": {
            "device": str(data.device),
            "dtype": str(data.dtype),
        },
    }
    canonical_payload = canonicalize_identity(payload)
    return {
        "version": TRAINING_IDENTITY_VERSION,
        "fingerprint": stable_fingerprint(payload),
        "payload": canonical_payload,
    }


def training_identity_path(save_dir, model_filename):
    checkpoint_path = Path(save_dir) / model_filename
    return checkpoint_path.with_name(f"{checkpoint_path.name}.identity.json")


def save_training_identity(path, identity):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return atomic_write_text(path, json.dumps(identity, indent=2, sort_keys=True), encoding="utf-8")


def _file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_matching_training_identity(path, identity, checkpoint_path, record_path):
    path = Path(path)
    if not path.exists():
        raise ValueError(
            f"Missing training identity for checkpoint {checkpoint_path}: expected {path}. "
            "Set retrain=True to regenerate a verified checkpoint."
        )
    try:
        stored = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"Unreadable training identity for checkpoint {checkpoint_path}: {path}. "
            "Set retrain=True to regenerate a verified checkpoint."
        ) from exc
    if not isinstance(stored, dict) or stored.get("version") != TRAINING_IDENTITY_VERSION:
        raise ValueError(
            f"Unsupported training identity for checkpoint {checkpoint_path}: {path}. "
            "Set retrain=True to regenerate a verified checkpoint."
        )
    if stored.get("fingerprint") != identity["fingerprint"]:
        raise _TrainingIdentityMismatch(
            f"Training checkpoint identity mismatch for {checkpoint_path}. "
            "The checkpoint was trained for a different configuration."
        )
    artifacts = stored.get("artifacts")
    if not isinstance(artifacts, dict):
        raise ValueError(
            f"Training identity for {checkpoint_path} lacks checkpoint hashes. "
            "Set retrain=True to regenerate an atomic verified bundle."
        )
    actual_hashes = {
        "model_sha256": _file_sha256(checkpoint_path),
        "record_sha256": _file_sha256(record_path),
    }
    if artifacts != actual_hashes:
        raise ValueError(
            f"Training checkpoint bundle is incomplete or inconsistent at {checkpoint_path}. "
            "Set retrain=True to regenerate model, record, and identity together."
        )


def save_training_record(path, training_record):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return atomic_save_numpy(path, training_record, allow_pickle=True)


def build_training_payload(
    problem_args,
    model_args,
    train_args,
    *,
    problem_key="problem_config",
    model_key="model_config",
    ensure_results_save_freq=False,
):
    payload = {
        **dict(model_args or {}),
        "n_samples": int(train_args["n_samples"]),
        "batch_size": int(train_args["batch_size"]),
        "total_iteration": int(train_args["total_iteration"]),
    }
    if "pre_training" in train_args:
        payload["pre_training"] = int(train_args["pre_training"])
    if "resultsSaveFreq" in train_args:
        payload["resultsSaveFreq"] = int(train_args["resultsSaveFreq"])
    if "training_seed" in train_args:
        payload["training_seed"] = int(train_args["training_seed"])
    if ensure_results_save_freq and "resultsSaveFreq" not in payload:
        payload["resultsSaveFreq"] = int(train_args["total_iteration"]) + 1
    return {
        problem_key: dict(problem_args or {}),
        model_key: payload,
    }


def load_or_train_mapping(
    *,
    data,
    args,
    save_dir,
    retrain,
    model_filename,
    record_filename,
    load_fn,
    save_fn,
    train_fn,
):
    save_dir = Path(save_dir)
    model_checkpoint_path = save_dir / model_filename
    record_path = save_dir / record_filename
    identity = build_training_identity(
        data=data,
        args=args,
        model_filename=model_filename,
        record_filename=record_filename,
    )
    identity_path = training_identity_path(save_dir, model_filename)

    identity_mismatch = False
    if (not retrain) and model_checkpoint_path.exists():
        if not record_path.exists():
            raise FileNotFoundError(
                f"Missing training record for checkpoint {model_checkpoint_path}: expected {record_path}."
            )
        try:
            _require_matching_training_identity(
                identity_path,
                identity,
                model_checkpoint_path,
                record_path,
            )
        except _TrainingIdentityMismatch:
            # A same-directory experiment edit is an active revision. Replace
            # the old verified bundle atomically instead of forcing the user
            # to rename the result directory or toggle a compatibility flag.
            identity_mismatch = True
        else:
            model = load_fn(model_checkpoint_path, map_location=data.device)
            model = model.to(device=data.device, dtype=data.dtype)
            training_record = np.load(record_path, allow_pickle=True).item()
            training_record = {**training_record, "checkpoint_cache_hit": True}
            return model, training_record, model_checkpoint_path, record_path

    model, training_record = train_fn(data, args, save_dir)
    if retrain:
        creation_reason = "forced_refresh"
    elif identity_mismatch:
        creation_reason = "active_revision_identity_change"
    else:
        creation_reason = "new_checkpoint"
    training_record = {
        **training_record,
        "checkpoint_cache_hit": False,
        "checkpoint_creation_reason": creation_reason,
    }
    model_checkpoint_path = save_fn(model, save_dir, filename=model_filename)
    record_path = save_training_record(save_dir / record_filename, training_record)
    stored_identity = {
        **identity,
        "artifacts": {
            "model_sha256": _file_sha256(model_checkpoint_path),
            "record_sha256": _file_sha256(record_path),
        },
    }
    save_training_identity(identity_path, stored_identity)
    return model, training_record, model_checkpoint_path, record_path


def training_time_from_record(training_record):
    if "training_total_time_sec" in training_record:
        return float(training_record["training_total_time_sec"])
    return float(np.sum(np.asarray(training_record.get("training_time_list", []), dtype=float)))


__all__ = [
    "build_training_identity",
    "build_training_payload",
    "load_or_train_mapping",
    "save_training_record",
    "save_training_identity",
    "training_identity_path",
    "training_time_from_record",
]

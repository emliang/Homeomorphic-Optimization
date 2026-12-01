"""Deterministic identity encoding for configurations and runtime artifacts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch


def canonicalize_identity(value):
    """Return a deterministic, JSON-safe representation of ``value``."""

    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if np.isnan(value):
            return {"__float__": "nan"}
        if np.isposinf(value):
            return {"__float__": "inf"}
        if np.isneginf(value):
            return {"__float__": "-inf"}
        return value
    if isinstance(value, np.generic):
        return canonicalize_identity(value.item())
    if isinstance(value, Path):
        return {"__path__": str(value)}
    if isinstance(value, (torch.dtype, torch.device)):
        return {"__torch_type__": str(value)}
    if isinstance(value, bytes):
        return {"__bytes_sha256__": hashlib.sha256(value).hexdigest()}
    if isinstance(value, np.ndarray):
        array = np.ascontiguousarray(value)
        return {
            "__ndarray__": {
                "dtype": str(array.dtype),
                "shape": list(array.shape),
                "sha256": hashlib.sha256(array.tobytes()).hexdigest(),
            }
        }
    if torch.is_tensor(value):
        tensor = value.detach().cpu().contiguous()
        return {
            "__tensor__": {
                "dtype": str(tensor.dtype),
                "shape": list(tensor.shape),
                "sha256": hashlib.sha256(tensor.numpy().tobytes()).hexdigest(),
            }
        }
    if isinstance(value, dict):
        return {
            str(key): canonicalize_identity(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (list, tuple, range)):
        return [canonicalize_identity(item) for item in value]
    if isinstance(value, (set, frozenset)):
        items = [canonicalize_identity(item) for item in value]
        return sorted(items, key=lambda item: json.dumps(item, sort_keys=True, separators=(",", ":")))
    raise TypeError(
        "Identity payloads must contain deterministic configuration values; "
        f"got unsupported value of type {type(value).__name__}."
    )


def stable_fingerprint(payload):
    """Return the SHA-256 fingerprint of a canonical identity payload."""

    canonical_payload = canonicalize_identity(payload)
    encoded = json.dumps(
        canonical_payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


__all__ = ["canonicalize_identity", "stable_fingerprint"]

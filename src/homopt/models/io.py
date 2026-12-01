"""Model serialization helpers."""

from __future__ import annotations

import pickle
import os
import tempfile
from pathlib import Path

import torch


def atomic_torch_save(value, path):
    """Atomically replace one torch checkpoint on the destination filesystem."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    try:
        torch.save(value, temporary_path)
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return path


def save_torch_model(model, save_dir, filename):
    target_dir = Path(save_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    model_path = target_dir / filename
    return atomic_torch_save(model, model_path)


def load_torch_model(path_or_dir, filename, map_location=None):
    path = Path(path_or_dir)
    if path.is_dir():
        path = path / filename
    try:
        return torch.load(path, map_location=map_location)
    except pickle.UnpicklingError as exc:
        if "Weights only load failed" not in str(exc):
            raise
        return torch.load(path, map_location=map_location, weights_only=False)


__all__ = ["atomic_torch_save", "load_torch_model", "save_torch_model"]

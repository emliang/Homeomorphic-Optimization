"""Filesystem helpers shared across package layers."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile

import numpy as np


def ensure_dir(path):
    path_obj = Path(path)
    path_obj.mkdir(parents=True, exist_ok=True)
    return path_obj


def _temporary_sibling(path):
    path = Path(path)
    ensure_dir(path.parent)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    os.close(descriptor)
    return Path(temporary_name)


def atomic_write_text(path, text, *, encoding="utf-8"):
    """Replace a text file only after its complete payload is on disk."""

    path = Path(path)
    temporary_path = _temporary_sibling(path)
    try:
        temporary_path.write_text(text, encoding=encoding)
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return path


def atomic_save_numpy(path, payload, *, allow_pickle=True):
    """Atomically replace a NumPy artifact without extension rewriting."""

    path = Path(path)
    temporary_path = _temporary_sibling(path)
    try:
        with temporary_path.open("wb") as handle:
            np.save(handle, payload, allow_pickle=allow_pickle)
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return path


__all__ = ["atomic_save_numpy", "atomic_write_text", "ensure_dir"]

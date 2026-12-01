"""Local random-number generators that do not mutate process-global state."""

from __future__ import annotations

import numpy as np
import torch


def make_numpy_rng(seed=None):
    """Return an isolated NumPy generator with legacy RandomState semantics."""

    return np.random.RandomState(None if seed is None else int(seed))


def make_torch_generator(seed=None, *, device="cpu"):
    """Return an isolated torch generator for the requested device."""

    generator = torch.Generator(device=torch.device(device))
    if seed is None:
        generator.seed()
    else:
        generator.manual_seed(int(seed))
    return generator


__all__ = ["make_numpy_rng", "make_torch_generator"]

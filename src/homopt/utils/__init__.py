"""Small shared utilities for the package-owned code."""

from .imports import optional_import
from .identity import canonicalize_identity, stable_fingerprint
from .io import atomic_save_numpy, atomic_write_text, ensure_dir
from .random import make_numpy_rng, make_torch_generator
from .runtime import (
    cast_tensors_to_dtype,
    cast_tensors_to_float32,
    get_default_device,
    get_least_utilized_gpu,
    move_tensors_to_device,
    resolve_torch_device,
    resolve_torch_dtype,
    set_global_seed,
    synchronize_torch_device,
    synchronized_perf_counter,
)
from .signatures import callable_signature_or_none, supports_keyword

__all__ = [
    "cast_tensors_to_dtype",
    "cast_tensors_to_float32",
    "canonicalize_identity",
    "callable_signature_or_none",
    "ensure_dir",
    "atomic_save_numpy",
    "atomic_write_text",
    "get_default_device",
    "get_least_utilized_gpu",
    "make_numpy_rng",
    "make_torch_generator",
    "move_tensors_to_device",
    "optional_import",
    "resolve_torch_device",
    "resolve_torch_dtype",
    "set_global_seed",
    "stable_fingerprint",
    "supports_keyword",
    "synchronize_torch_device",
    "synchronized_perf_counter",
]

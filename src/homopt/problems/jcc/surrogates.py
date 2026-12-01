"""Configuration contract for JCC ALM surrogate channels."""

from __future__ import annotations

import math


JCC_LAGRANGIAN_SURROGATES = frozenset({"robust", "smooth"})
_SMOOTH_SURROGATE_KEYS = frozenset(
    {"smooth_surrogate_temperature", "smooth_surrogate_abs_smoothing"}
)


def normalize_jcc_lagrangian_surrogate_config(params):
    """Return one explicit robust or smooth JCC ALM surrogate selection.

    The selection belongs to an ALM baseline run, rather than the sampled JCC
    problem instance.  Smooth mode therefore requires both approximation
    parameters explicitly so a result record is reproducible by itself.
    """

    options = dict(params or {})
    mode = str(options.get("lagrangian_surrogate", "robust")).strip().lower()
    if mode not in JCC_LAGRANGIAN_SURROGATES:
        raise ValueError(
            "Unsupported JCC lagrangian_surrogate "
            f"{options.get('lagrangian_surrogate')!r}; use 'robust' or 'smooth'."
        )

    supplied_smooth_keys = _SMOOTH_SURROGATE_KEYS.intersection(options)
    if mode == "robust":
        if supplied_smooth_keys:
            raise ValueError(
                "smooth_surrogate_temperature and smooth_surrogate_abs_smoothing are meaningful only when "
                "lagrangian_surrogate='smooth'."
            )
        return {"lagrangian_surrogate": mode}

    missing = sorted(_SMOOTH_SURROGATE_KEYS - set(options))
    if missing:
        raise ValueError(
            "JCC lagrangian_surrogate='smooth' requires explicit "
            f"{missing}."
        )
    resolved = {"lagrangian_surrogate": mode}
    for key in sorted(_SMOOTH_SURROGATE_KEYS):
        value = float(options[key])
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"JCC {key} must be finite and positive, got {value!r}.")
        resolved[key] = value
    return resolved


__all__ = ["JCC_LAGRANGIAN_SURROGATES", "normalize_jcc_lagrangian_surrogate_config"]

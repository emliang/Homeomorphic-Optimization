"""Canonical configuration resolvers for prediction refiners."""

from __future__ import annotations

from math import isfinite


_DIFF_PROJECTION_KEYS = frozenset(
    {"proj_max_steps", "corr_lr", "corr_momentum", "proj_eps"}
)


def normalize_diff_projection_config(
    config,
    *,
    default_steps=30,
    default_lr,
    default_momentum=0.5,
    default_tol,
):
    """Validate and materialize the complete D-Proj algorithm configuration.

    The public experiment keys intentionally match the other parametric
    projection baselines.  Historical constructor-name aliases are rejected so
    every saved experiment has one unambiguous configuration vocabulary.
    """

    raw = {} if config is None else dict(config)
    unexpected = sorted(set(raw) - _DIFF_PROJECTION_KEYS)
    if unexpected:
        raise ValueError(
            "D-Proj refiner config supports only "
            f"{sorted(_DIFF_PROJECTION_KEYS)}; unexpected keys: {unexpected}."
        )
    resolved = {
        "proj_max_steps": int(raw.get("proj_max_steps", default_steps)),
        "corr_lr": float(raw.get("corr_lr", default_lr)),
        "corr_momentum": float(raw.get("corr_momentum", default_momentum)),
        "proj_eps": float(raw.get("proj_eps", default_tol)),
    }
    if resolved["proj_max_steps"] <= 0:
        raise ValueError("D-Proj proj_max_steps must be positive.")
    if not isfinite(resolved["corr_lr"]) or resolved["corr_lr"] <= 0.0:
        raise ValueError("D-Proj corr_lr must be a finite positive float.")
    if (
        not isfinite(resolved["corr_momentum"])
        or resolved["corr_momentum"] < 0.0
        or resolved["corr_momentum"] >= 1.0
    ):
        raise ValueError("D-Proj corr_momentum must lie in [0, 1).")
    if not isfinite(resolved["proj_eps"]) or resolved["proj_eps"] < 0.0:
        raise ValueError("D-Proj proj_eps must be a finite nonnegative float.")
    return resolved


__all__ = ["normalize_diff_projection_config"]

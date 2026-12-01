"""Shared exact-solver result and call-normalization helpers."""

from __future__ import annotations

from collections.abc import Mapping
import inspect
from time import perf_counter

import numpy as np

from homopt.utils.signatures import callable_signature_or_none


def _as_numpy_or_none(value):
    if value is None:
        return None
    return np.asarray(value)


def _normalized_exact_solver_result(
    *,
    solution=None,
    status="unknown",
    objective=None,
    runtime_total=None,
    violation=None,
    feasible=None,
    extras=None,
):
    return {
        "solution": _as_numpy_or_none(solution),
        "status": str(status),
        "objective": None if objective is None else float(objective),
        "runtime_total": None if runtime_total is None else float(runtime_total),
        "violation": None if violation is None else float(violation),
        "feasible": None if feasible is None else bool(feasible),
        "extras": dict(extras or {}),
    }


def _solver_signature_or_none(fn):
    return callable_signature_or_none(fn)


def _validate_solver_kwargs(fn, kwargs):
    """Return explicit solver keywords after verifying the target accepts them.

    Exact-solver settings control the reference problem used in an experiment.
    They must therefore never be silently filtered: an unsupported tolerance,
    time limit, or warm start means the recorded configuration did not run.
    """

    signature = _solver_signature_or_none(fn)
    if signature is None:
        # Some extension callables do not expose a Python signature.  Forward
        # the explicit configuration unchanged so their native call error is
        # visible rather than discarding any setting here.
        return dict(kwargs)
    parameters = signature.parameters
    if any(param.kind == inspect.Parameter.VAR_KEYWORD for param in parameters.values()):
        return dict(kwargs)
    unsupported = sorted(set(kwargs) - set(parameters))
    if unsupported:
        target_name = getattr(fn, "__qualname__", type(fn).__name__)
        supported = sorted(
            name
            for name, parameter in parameters.items()
            if parameter.kind
            in {inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY}
        )
        raise TypeError(
            f"{target_name} does not accept explicit solve_config key(s): {unsupported}. "
            f"Supported keyword(s): {supported}."
        )
    return dict(kwargs)


def normalize_exact_solver_call_kwargs(exact_solver, *, solve_config=None, **kwargs):
    if solve_config is None:
        normalized = {}
    elif isinstance(solve_config, Mapping):
        normalized = dict(solve_config)
    else:
        raise TypeError("solve_config must be a mapping when provided.")
    duplicate_keys = sorted(set(normalized).intersection(kwargs))
    if duplicate_keys:
        raise TypeError(
            "Exact-solver settings must have one source of truth; duplicate key(s) "
            f"appear in solve_config and direct kwargs: {duplicate_keys}."
        )
    normalized.update(kwargs)
    target = exact_solver.solve_result if hasattr(exact_solver, "solve_result") else exact_solver.solve
    return _validate_solver_kwargs(target, normalized)


def solve_exact_result(exact_solver, *args, **kwargs):
    call_kwargs = normalize_exact_solver_call_kwargs(exact_solver, **kwargs)
    if hasattr(exact_solver, "solve_result"):
        return exact_solver.solve_result(*args, **call_kwargs)
    start = perf_counter()
    raw = exact_solver.solve(*args, **call_kwargs)
    runtime_total = perf_counter() - start
    if isinstance(raw, dict):
        solution = raw.get("solution", raw.get("x_optimal"))
        status = raw.get("status", "unknown")
        objective = raw.get("objective", raw.get("objective_value"))
        violation = raw.get("violation", raw.get("max_violation"))
        feasible = raw.get("feasible")
        extras = {
            key: value
            for key, value in raw.items()
            if key not in {"solution", "x_optimal", "status", "objective", "objective_value", "violation", "max_violation", "feasible"}
        }
        return _normalized_exact_solver_result(
            solution=solution,
            status=status,
            objective=objective,
            runtime_total=runtime_total,
            violation=violation,
            feasible=feasible,
            extras=extras,
        )
    return _normalized_exact_solver_result(
        solution=raw,
        status="optimal" if raw is not None else "failed",
        objective=None,
        runtime_total=runtime_total,
        violation=None,
        feasible=None if raw is None else True,
        extras={},
    )

__all__ = [
    "_normalized_exact_solver_result",
    "normalize_exact_solver_call_kwargs",
    "solve_exact_result",
]

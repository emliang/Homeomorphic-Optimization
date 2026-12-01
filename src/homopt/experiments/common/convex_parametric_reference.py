"""CVXPY target and reference solving for convex-parametric learning experiments.

This module is intentionally experiment infrastructure rather than a method
baseline.  It solves the *realized evaluation batch* only when the caller has
explicitly requested reference quality, and keeps one replaceable cache entry
whose identity covers the mathematical family, batch, and solver settings.
"""

from __future__ import annotations

from collections.abc import Mapping
from math import isfinite
from pathlib import Path

import numpy as np
import torch

from homopt.problems.binding import require_problem_instance_batch
from homopt.problems.convex_parametric import (
    ConvexParametricProblemBase,
    ParametricConvexQCQP,
    ParametricQP,
    ParametricSDP,
    ParametricSOCP,
)
from homopt.problems.evaluation import evaluate_parametric_constraint_violation
from homopt.problems.instances import instance_batch_identity
from homopt.records.artifacts import artifact_mapping, artifact_root
from homopt.solvers.cvxpy import (
    CVXPY_SOLVER_PRIORITY,
    _require_cvxpy,
    _solve_cvxpy_problem,
)
from homopt.utils import synchronized_perf_counter
from homopt.utils.identity import canonicalize_identity, stable_fingerprint
from homopt.utils.io import atomic_save_numpy


CONVEX_PARAMETRIC_REFERENCE_CACHE_SCHEMA = "convex_parametric_reference_cache_v1"
CONVEX_PARAMETRIC_REFERENCE_CONFIG_KEYS = frozenset(
    {"solver", "solver_options", "time_limit_sec", "verbose", "feasibility_tol"}
)


def normalize_convex_parametric_reference_solver_config(config):
    """Return one fully materialized, JSON-safe reference-solver config."""

    raw = {} if config is None else config
    if not isinstance(raw, Mapping):
        raise ValueError(
            "reference_solver_config must be a mapping, got "
            f"{type(raw).__name__}."
        )
    unexpected = sorted(set(raw) - CONVEX_PARAMETRIC_REFERENCE_CONFIG_KEYS)
    if unexpected:
        raise ValueError(f"Unsupported reference_solver_config keys: {unexpected}.")

    solver = str(raw.get("solver", "auto")).strip()
    if not solver:
        raise ValueError("reference_solver_config.solver must be 'auto' or a nonempty solver name.")
    solver = "auto" if solver.lower() == "auto" else solver.upper()

    solver_options = raw.get("solver_options", {})
    if not isinstance(solver_options, Mapping):
        raise ValueError("reference_solver_config.solver_options must be a mapping.")
    solver_options = dict(solver_options)
    # Fail at config resolution, rather than after expensive solves, when an
    # option cannot participate in deterministic cache identity.
    canonicalize_identity(solver_options)

    time_limit_sec = raw.get("time_limit_sec")
    if time_limit_sec is not None:
        try:
            time_limit_sec = float(time_limit_sec)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "reference_solver_config.time_limit_sec must be a finite positive float or null."
            ) from exc
        if not isfinite(time_limit_sec) or time_limit_sec <= 0.0:
            raise ValueError(
                "reference_solver_config.time_limit_sec must be a finite positive float or null."
            )

    verbose = raw.get("verbose", False)
    if not isinstance(verbose, bool):
        raise ValueError("reference_solver_config.verbose must be a boolean.")

    try:
        feasibility_tol = float(raw.get("feasibility_tol", 1e-5))
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "reference_solver_config.feasibility_tol must be a finite nonnegative float."
        ) from exc
    if not isfinite(feasibility_tol) or feasibility_tol < 0.0:
        raise ValueError(
            "reference_solver_config.feasibility_tol must be a finite nonnegative float."
        )

    return {
        "solver": solver,
        "solver_options": canonicalize_identity(solver_options),
        "time_limit_sec": time_limit_sec,
        "verbose": verbose,
        "feasibility_tol": feasibility_tol,
    }


def _as_numpy(tensor):
    return tensor.detach().cpu().double().numpy()


def _sdp_matrix_expression(cp_mod, y, problem):
    positions = {}
    rows = problem.tril_idx[0].detach().cpu().tolist()
    cols = problem.tril_idx[1].detach().cpu().tolist()
    for index, (row, col) in enumerate(zip(rows, cols)):
        positions[(int(row), int(col))] = index
    entries = []
    for row in range(problem.matrix_dim):
        entries.append(
            [
                y[positions[(max(row, col), min(row, col))]]
                for col in range(problem.matrix_dim)
            ]
        )
    return cp_mod.bmat(entries)


def _build_convex_parametric_cvxpy_problem(problem):
    """Compile one parameterized CVXPY graph for a realized problem family."""

    cp_mod = _require_cvxpy()
    y = cp_mod.Variable(problem.nvar)
    constraints = [
        y >= _as_numpy(problem.L),
        y <= _as_numpy(problem.U),
    ]
    input_parameter = None
    if problem.n_eq:
        input_parameter = cp_mod.Parameter(problem.n_eq)
        constraints.insert(0, _as_numpy(problem.A) @ y == input_parameter)

    if isinstance(problem, ParametricSDP):
        matrix = _sdp_matrix_expression(cp_mod, y, problem)
        constraints.extend(
            [
                matrix >> 0,
                matrix >= _as_numpy(problem.matrix_lower),
                matrix <= _as_numpy(problem.matrix_upper),
            ]
        )
        objective_expression = cp_mod.sum(
            cp_mod.multiply(matrix, _as_numpy(problem.Q))
        ) / max(float(problem.nvar), 1.0)
    else:
        objective_expression = (
            0.5 * cp_mod.quad_form(y, cp_mod.psd_wrap(_as_numpy(problem.Q)))
            + _as_numpy(problem.p) @ y
        ) / max(float(problem.nvar), 1.0)
        if isinstance(problem, ParametricSOCP):
            for index in range(problem.n_ineq):
                constraints.append(
                    cp_mod.norm(
                        _as_numpy(problem.G_soc[index]) @ y
                        + _as_numpy(problem.h_soc[index]),
                        2,
                    )
                    <= _as_numpy(problem.C_soc[index]) @ y
                    + float(problem.d_soc[index].detach().cpu())
                )
        elif isinstance(problem, ParametricConvexQCQP):
            for index in range(problem.n_ineq):
                constraints.append(
                    0.5
                    * cp_mod.quad_form(
                        y,
                        cp_mod.psd_wrap(_as_numpy(problem.H[index])),
                    )
                    + _as_numpy(problem.G[index]) @ y
                    <= float(problem.h[index].detach().cpu())
                )
        elif isinstance(problem, ParametricQP):
            if problem.n_ineq:
                constraints.append(_as_numpy(problem.G) @ y <= _as_numpy(problem.h))
        else:  # pragma: no cover - guarded by the public provider
            raise TypeError(
                "Unsupported convex-parametric reference family: "
                f"{type(problem).__name__}."
            )

    return (
        cp_mod,
        cp_mod.Problem(cp_mod.Minimize(objective_expression), constraints),
        y,
        input_parameter,
    )


def _reference_cache_identity(problem, instance_batch, solver_config):
    payload = {
        "schema": CONVEX_PARAMETRIC_REFERENCE_CACHE_SCHEMA,
        "problem_family_identity": problem.family_identity.to_dict(),
        "evaluation_batch": instance_batch_identity(instance_batch),
        "solver_config": solver_config,
    }
    return {
        "fingerprint": stable_fingerprint(payload),
        "payload": canonicalize_identity(payload),
    }


def _validate_reference_decisions(problem, instance_batch, decisions, *, feasibility_tol):
    decisions = torch.as_tensor(decisions, device=problem.device, dtype=problem.dtype)
    expected_shape = (len(instance_batch), problem.nvar)
    if tuple(decisions.shape) != expected_shape:
        raise ValueError(
            "Convex-parametric reference decisions have the wrong shape: "
            f"expected {expected_shape}, got {tuple(decisions.shape)}."
        )
    if not bool(torch.isfinite(decisions).all()):
        raise ValueError("Convex-parametric reference decisions contain nonfinite values.")

    residual = problem.constraint_residual_xy(instance_batch.inputs, decisions, clip=False)
    violation = evaluate_parametric_constraint_violation(problem, residual)
    max_violation = 0.0 if violation.numel() == 0 else float(violation.max().detach().cpu())
    if not isfinite(max_violation) or max_violation > float(feasibility_tol):
        raise ValueError(
            "CVXPY returned a reference decision that fails the canonical feasibility check: "
            f"max_violation={max_violation:.6g}, tolerance={float(feasibility_tol):.6g}."
        )
    objective = problem.objective_xy(
        instance_batch.inputs,
        decisions,
        objective_batch=instance_batch.objectives,
    )
    if not bool(torch.isfinite(objective).all()):
        raise ValueError("Convex-parametric reference objectives contain nonfinite values.")
    return decisions, objective, max_violation


def _load_matching_reference_cache(path, identity, problem, instance_batch, solver_config):
    if path is None or not Path(path).exists():
        return None
    try:
        payload = np.load(path, allow_pickle=True).item()
    except Exception as exc:
        raise ValueError(f"Could not read convex-parametric reference cache at {path}.") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid convex-parametric reference cache at {path}.")
    stored_identity = payload.get("identity")
    if not isinstance(stored_identity, dict):
        raise ValueError(f"Convex-parametric reference cache at {path} has no identity.")
    if stored_identity.get("fingerprint") != identity["fingerprint"]:
        return None
    decisions, objective, max_violation = _validate_reference_decisions(
        problem,
        instance_batch,
        payload.get("decisions"),
        feasibility_tol=solver_config["feasibility_tol"],
    )
    provenance = dict(payload.get("provenance") or {})
    if provenance.get("optimality_certified") is not True:
        raise ValueError(
            f"Convex-parametric reference cache at {path} lacks certified optimal provenance."
        )
    provenance.update(
        {
            "cache_hit": True,
            "cache_identity_fingerprint": identity["fingerprint"],
            "max_canonical_violation": max_violation,
            "objective_mean": float(objective.mean().detach().cpu()),
        }
    )
    return decisions, provenance


class _ConvexParametricSolveFailure(RuntimeError):
    """A completed solve did not produce an acceptable target decision."""


def _solve_convex_parametric_decision(problem, input_row, compiled, config, *, index):
    cp_mod, cvxpy_problem, y_variable, input_parameter = compiled
    if input_parameter is not None:
        input_parameter.value = np.asarray(
            input_row.detach().cpu(), dtype=np.float64,
        ).reshape(problem.n_eq)
    solve_metadata = _solve_cvxpy_problem(
        cvxpy_problem,
        cp_mod,
        warm_start=True,
        verbose=config["verbose"],
        solver_options=config["solver_options"],
        time_limit_sec=config["time_limit_sec"],
        solver_priority=CVXPY_SOLVER_PRIORITY,
        preferred_solver=config["solver"],
    )
    status = str(getattr(cvxpy_problem, "status", "")).strip().lower()
    if status != str(cp_mod.OPTIMAL).lower():
        raise _ConvexParametricSolveFailure(
            "Convex-parametric reference solve did not return exact optimal status: "
            f"instance={index}, status={cvxpy_problem.status!r}, "
            f"solver={solve_metadata.get('solver_used')!r}."
        )
    value = np.asarray(y_variable.value, dtype=np.float64).reshape(-1)
    if value.shape != (problem.nvar,) or not np.isfinite(value).all():
        raise _ConvexParametricSolveFailure(
            "Convex-parametric reference solver returned an invalid primal decision "
            f"for instance {index}."
        )
    return value, {"instance": index, "status": status, **solve_metadata}


def solve_convex_parametric_training_targets(
    *,
    problem_family,
    input_tensor,
    solver_name,
    solver_options,
    allow_fallback,
    fallback_target,
):
    """Generate supervised targets with one shared CVXPY graph per batch.

    Explicit fallback applies only when a completed solve has an unacceptable
    status or primal decision. Exceptions propagate because backend exceptions
    can also describe unsupported options or interfaces.
    """

    if not isinstance(problem_family, ConvexParametricProblemBase):
        raise TypeError("Convex training targets require ConvexParametricProblemBase.")
    config = normalize_convex_parametric_reference_solver_config(
        {"solver": solver_name, "solver_options": solver_options},
    )
    compiled = _build_convex_parametric_cvxpy_problem(problem_family)
    cp_mod = compiled[0]
    installed = set(cp_mod.installed_solvers())
    if config["solver"] != "auto" and config["solver"] not in installed:
        raise ValueError(f"Requested training target solver {config['solver']!r} is not installed.")
    if config["solver"] == "auto" and not installed.intersection(CVXPY_SOLVER_PRIORITY):
        raise RuntimeError("No supported CVXPY solver is installed for training targets.")

    targets = []
    rows = []
    for index in range(int(input_tensor.shape[0])):
        try:
            value, row = _solve_convex_parametric_decision(
                problem_family, input_tensor[index], compiled, config, index=index,
            )
            target = torch.as_tensor(value, device=input_tensor.device, dtype=input_tensor.dtype)
            violation = evaluate_parametric_constraint_violation(
                problem_family,
                problem_family.constraint_residual_xy(
                    input_tensor[index:index + 1], target.unsqueeze(0), clip=False,
                ),
            )
            if violation.numel() and (
                not bool(torch.isfinite(violation).all())
                or float(violation.max()) > config["feasibility_tol"]
            ):
                raise _ConvexParametricSolveFailure(
                    f"Training target {index} fails the canonical feasibility check."
                )
            row["fallback_used"] = False
        except _ConvexParametricSolveFailure as exc:
            if not allow_fallback:
                raise
            target = fallback_target[index]
            row = {"instance": index, "fallback_used": True, "error": str(exc)}
        targets.append(target)
        rows.append(row)
    successes = sum(not row["fallback_used"] for row in rows)
    return {
        "decisions": torch.stack(targets),
        "provenance": {
            "provider": "cvxpy_convex_parametric_training_targets_v1",
            "solver_config": config,
            "cvxpy_version": str(cp_mod.__version__),
            "success_rate": successes / len(rows),
            "solver_rows": rows,
        },
    }


def solve_convex_parametric_reference_batch(
    *,
    problem_family,
    instance_batch,
    solver_config=None,
    output_dir=None,
):
    """Solve and cache exact references for a convex-parametric batch."""

    if not isinstance(problem_family, ConvexParametricProblemBase):
        raise TypeError(
            "Convex-parametric reference solving requires ConvexParametricProblemBase, got "
            f"{type(problem_family).__name__}."
        )
    instance_batch = require_problem_instance_batch(
        problem_family,
        instance_batch,
        consumer="solve_convex_parametric_reference_batch",
    )
    resolved_config = normalize_convex_parametric_reference_solver_config(solver_config)
    identity = _reference_cache_identity(problem_family, instance_batch, resolved_config)
    root = artifact_root(output_dir)
    cache_path = None if root is None else root / "convex_parametric_reference_cache.npy"

    cached = _load_matching_reference_cache(
        cache_path,
        identity,
        problem_family,
        instance_batch,
        resolved_config,
    )
    if cached is not None:
        decisions, provenance = cached
        return {
            "decisions": decisions,
            "solver_config": resolved_config,
            "provenance": provenance,
            "artifacts": artifact_mapping(output_dir, reference_cache=cache_path),
        }

    start = synchronized_perf_counter(problem_family.device)
    decisions = []
    rows = []
    compiled = _build_convex_parametric_cvxpy_problem(problem_family)
    cp_mod = compiled[0]
    for index in range(len(instance_batch)):
        value, row = _solve_convex_parametric_decision(
            problem_family, instance_batch.inputs[index], compiled, resolved_config, index=index,
        )
        decisions.append(value)
        rows.append(row)

    solve_time_sec = float(synchronized_perf_counter(problem_family.device) - start)
    decisions, objective, max_violation = _validate_reference_decisions(
        problem_family,
        instance_batch,
        np.stack(decisions, axis=0),
        feasibility_tol=resolved_config["feasibility_tol"],
    )
    solver_names = sorted({str(row["solver_used"]) for row in rows})
    provenance = {
        "provider": "cvxpy_convex_parametric_batch_v1",
        "cache_hit": False,
        "cache_identity_fingerprint": identity["fingerprint"],
        "n_instances": len(instance_batch),
        "solver_requested": resolved_config["solver"],
        "solvers_used": solver_names,
        "cvxpy_version": str(getattr(cp_mod, "__version__", "unknown")),
        "all_statuses_optimal": True,
        "optimality_certified": True,
        "certification_basis": "cvxpy_optimal_status_and_canonical_primal_feasibility",
        "solve_time_sec": solve_time_sec,
        "max_canonical_violation": max_violation,
        "objective_mean": float(objective.mean().detach().cpu()),
    }
    if cache_path is not None:
        atomic_save_numpy(
            cache_path,
            {
                "schema": CONVEX_PARAMETRIC_REFERENCE_CACHE_SCHEMA,
                "identity": identity,
                "decisions": decisions.detach().cpu().numpy(),
                "provenance": provenance,
                "solver_rows": rows,
            },
            allow_pickle=True,
        )
    return {
        "decisions": decisions,
        "solver_config": resolved_config,
        "provenance": provenance,
        "artifacts": artifact_mapping(output_dir, reference_cache=cache_path),
    }


__all__ = [
    "CONVEX_PARAMETRIC_REFERENCE_CACHE_SCHEMA",
    "CONVEX_PARAMETRIC_REFERENCE_CONFIG_KEYS",
    "normalize_convex_parametric_reference_solver_config",
    "solve_convex_parametric_reference_batch",
    "solve_convex_parametric_training_targets",
]

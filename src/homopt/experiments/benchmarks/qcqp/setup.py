"""QCQP problem and instance-context construction."""

from __future__ import annotations

import math
from collections.abc import Mapping

from homopt.experiments.common.config import merged
from homopt.learning.training.inn import build_inn_runtime_args
from homopt.problems import NonConvexQCProblem
from homopt.utils import set_global_seed


_QCQP_INN_OPTIMIZER_KEYS = frozenset(
    {
        "initial_latent_mode",
        "initial_latent_radius",
        "learning_rate",
        "max_running_time",
        "convergence_threshold",
        "objective_change_threshold",
        "convergence_metric",
        "min_iterations",
        "lr_decay",
        "min_lr",
        "verbose_interval",
        "step_size",
        "proj_max_steps",
        "projection_convergence_tol",
        "projection_feasibility_tol",
        "opt",
        "momentum",
        "stepsize_rule",
        "track_decisions",
    }
)
_RETIRED_QCQP_INN_OPTIMIZER_KEYS = frozenset({"feasibility_eps", "proj_eps"})
_QCQP_TRAIN_KEYS = frozenset(
    {"training_seed", "n_samples", "batch_size", "total_iteration", "pre_training"}
)


def normalize_qcqp_sweep_cases(cases):
    """Resolve the same ordered case sizes for run labels and execution."""

    case_keys = {"n_var", "n_qua_cons"}
    sizes = []
    for case in cases or ():
        if isinstance(case, Mapping) and set(case) == case_keys:
            values = case["n_var"], case["n_qua_cons"]
        elif isinstance(case, (list, tuple)) and len(case) == 2:
            values = case
        else:
            raise ValueError("Each QCQP sweep case must specify n_var and n_qua_cons.")
        n_var, n_qua_cons = map(int, values)
        if n_var <= 0 or n_qua_cons <= 0:
            raise ValueError("QCQP sweep cases require positive n_var and n_qua_cons.")
        if (n_var, n_qua_cons) in sizes:
            raise ValueError(f"Duplicate QCQP sweep case: {(n_var, n_qua_cons)}.")
        sizes.append((n_var, n_qua_cons))
    if not sizes:
        raise ValueError("A QCQP sweep requires at least one case in high_dim_sweep_cases.")
    return sizes


def normalize_qcqp_evaluation_config(evaluation_config):
    """Validate the single tolerance used only for final method comparison."""

    if evaluation_config is None:
        raise ValueError("QCQP INN requires explicit evaluation_config.feasibility_tol.")
    config = dict(evaluation_config)
    unsupported = sorted(set(config) - {"feasibility_tol"})
    if unsupported:
        raise ValueError(f"Unsupported QCQP evaluation_config key(s): {unsupported}.")
    if "feasibility_tol" not in config:
        raise ValueError("QCQP INN requires explicit evaluation_config.feasibility_tol.")
    feasibility_tol = float(config["feasibility_tol"])
    if not math.isfinite(feasibility_tol) or feasibility_tol < 0.0:
        raise ValueError("evaluation_config.feasibility_tol must be finite and non-negative.")
    return {"feasibility_tol": feasibility_tol}


def normalize_qcqp_inn_optimizer_config(optimizer_config):
    """Reject inactive or ambiguous QCQP INN optimizer controls."""

    config = dict(optimizer_config or {})
    retired = sorted(set(config).intersection(_RETIRED_QCQP_INN_OPTIMIZER_KEYS))
    if retired:
        raise ValueError(
            "Retired QCQP INN optimizer key(s) "
            f"{retired}: use projection_convergence_tol for bisection bracket "
            "convergence and projection_feasibility_tol for feasibility checks."
        )
    if "max_iterations" in config:
        raise ValueError("optimizer_config must not set max_iterations; use the top-level max_iterations budget.")
    unsupported = sorted(set(config) - _QCQP_INN_OPTIMIZER_KEYS)
    if unsupported:
        raise ValueError(f"Unsupported QCQP INN optimizer_config key(s): {unsupported}.")
    for key in ("projection_convergence_tol", "projection_feasibility_tol"):
        if key in config:
            value = float(config[key])
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"optimizer_config.{key} must be finite and non-negative.")
            config[key] = value
    return config


def normalize_qcqp_problem_config(
    *,
    seed,
    n_var,
    n_qua_cons,
    n_linear_cons,
    problem_config=None,
):
    problem_config = dict(problem_config or {})
    reserved = sorted(
        set(problem_config).intersection({"seed", "n_var", "n_qua_cons", "n_linear_cons"})
    )
    if reserved:
        raise ValueError(
            "QCQP problem_config duplicates top-level problem key(s) "
            f"{reserved}; set them only at the benchmark top level."
        )
    allowed = {
        "obj",
        "nonconvex_ratio",
        "x_lower",
        "x_upper",
        "R",
        "rank",
        "constraint_convexity",
        "objective_convexity",
    }
    unsupported = sorted(set(problem_config) - allowed)
    if unsupported:
        raise ValueError(f"Unsupported QCQP problem_config key(s): {unsupported}.")
    return {
        "n_var": int(n_var),
        "n_qua_cons": int(n_qua_cons),
        "n_linear_cons": int(n_linear_cons),
        "seed": int(seed),
        **merged(
            {
                "obj": "quad",
                "nonconvex_ratio": 0.5,
                "x_lower": -2.0,
                "x_upper": 2.0,
                "R": 5.0,
                "constraint_convexity": False,
                "objective_convexity": False,
            },
            problem_config,
        ),
    }


def normalize_qcqp_train_config(
    *,
    n_samples=10000,
    batch_size=256,
    total_iteration=10000,
    training_seed=None,
    train_config=None,
):
    config = dict(train_config or {})
    unsupported = sorted(set(config) - _QCQP_TRAIN_KEYS)
    if unsupported:
        raise ValueError(f"Unsupported QCQP train_config key(s): {unsupported}.")
    payload = {
        "n_samples": n_samples,
        "batch_size": batch_size,
        "total_iteration": total_iteration,
    }
    if training_seed is not None:
        payload["training_seed"] = int(training_seed)
    payload.update(config)
    for key in ("n_samples", "batch_size", "total_iteration"):
        try:
            payload[key] = int(payload[key])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"train_config.{key} must be a positive integer.") from exc
        if payload[key] <= 0:
            raise ValueError(f"train_config.{key} must be a positive integer.")
    if "pre_training" in payload:
        try:
            payload["pre_training"] = int(payload["pre_training"])
        except (TypeError, ValueError) as exc:
            raise ValueError("train_config.pre_training must be a non-negative integer.") from exc
        if payload["pre_training"] < 0:
            raise ValueError("train_config.pre_training must be a non-negative integer.")
    if "training_seed" in payload:
        try:
            payload["training_seed"] = int(payload["training_seed"])
        except (TypeError, ValueError) as exc:
            raise ValueError("train_config.training_seed must be an integer.") from exc
    return payload


def normalize_qcqp_inn_benchmark_config(
    *,
    seed,
    n_var,
    n_qua_cons,
    n_linear_cons,
    n_samples=10000,
    batch_size=256,
    total_iteration=10000,
    runtime_device,
    runtime_dtype,
    base_inn_args,
    base_optimizer_config,
    problem_config=None,
    model_config=None,
    optimizer_config=None,
    train_config=None,
    evaluation_config=None,
):
    problem_args = normalize_qcqp_problem_config(
        seed=seed,
        n_var=n_var,
        n_qua_cons=n_qua_cons,
        n_linear_cons=n_linear_cons,
        problem_config=problem_config,
    )
    model_args, optimizer_args = build_inn_runtime_args(
        runtime_device=runtime_device,
        runtime_dtype=runtime_dtype,
        base_inn_args=base_inn_args,
        base_optimizer_config=base_optimizer_config,
        model_config=model_config,
        optimizer_config=normalize_qcqp_inn_optimizer_config(optimizer_config),
    )
    train_args = normalize_qcqp_train_config(
        n_samples=n_samples,
        batch_size=batch_size,
        total_iteration=total_iteration,
        training_seed=None,
        train_config=train_config,
    )
    if "training_seed" not in train_args:
        raise ValueError("QCQP INN requires explicit train_config.training_seed.")
    try:
        train_args["training_seed"] = int(train_args["training_seed"])
    except (TypeError, ValueError) as exc:
        raise ValueError("QCQP INN requires a valid explicit train_config.training_seed.") from exc
    if train_args["training_seed"] == int(seed):
        raise ValueError(
            "QCQP INN train_config.training_seed must differ from the top-level seed, "
            "which samples the shared evaluation-instance batch."
        )
    return {
        "problem": problem_args,
        "model": model_args,
        "optimizer": optimizer_args,
        "train": train_args,
        "evaluation": normalize_qcqp_evaluation_config(evaluation_config),
    }


def build_qcqp_problem_args(
    *,
    seed,
    n_var,
    n_qua_cons,
    n_linear_cons,
    problem_config=None,
):
    return normalize_qcqp_problem_config(
        seed=seed,
        n_var=n_var,
        n_qua_cons=n_qua_cons,
        n_linear_cons=n_linear_cons,
        problem_config=problem_config,
    )


def build_qcqp_problem_context(
    *,
    seed=7,
    n_var=10,
    n_qua_cons=10,
    n_linear_cons=0,
    n_instances=None,
    problem_args=None,
    problem_config=None,
    device=None,
    dtype=None,
    sample_obj=False,
):
    """Build a shared QCQP problem, optionally with one sampled instance batch."""

    set_global_seed(seed)
    if problem_args is None:
        problem_args = build_qcqp_problem_args(
            seed=seed,
            n_var=n_var,
            n_qua_cons=n_qua_cons,
            n_linear_cons=n_linear_cons,
            problem_config=problem_config,
        )
    qc_problem = NonConvexQCProblem(problem_args)
    if device is not None:
        qc_problem = qc_problem.to_device(device)
    if dtype is not None:
        qc_problem = qc_problem.to_dtype(dtype)

    context = {
        "qc_problem": qc_problem,
        "problem_args": problem_args,
    }
    if n_instances is not None:
        context["instance_batch"] = qc_problem.sample_instance_batch(
            n_instances=int(n_instances),
            seed=seed,
            sample_obj=sample_obj,
            device=qc_problem.device,
            dtype=qc_problem.dtype,
        )
    return context


__all__ = [
    "build_qcqp_problem_args",
    "build_qcqp_problem_context",
    "normalize_qcqp_inn_benchmark_config",
    "normalize_qcqp_evaluation_config",
    "normalize_qcqp_inn_optimizer_config",
    "normalize_qcqp_problem_config",
    "normalize_qcqp_sweep_cases",
    "normalize_qcqp_train_config",
]

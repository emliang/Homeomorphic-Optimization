"""Shared helpers for QCQP INN benchmark workflows."""

from __future__ import annotations

import re
from pathlib import Path

from homopt.records.artifacts import artifact_root
from .setup import (
    build_qcqp_problem_context,
    normalize_qcqp_inn_benchmark_config,
)
from homopt.experiments.common.config import require_explicit_config
from homopt.learning.training import prepare_learning_mapping
from homopt.experiments.common.runtime import resolve_runtime
from homopt.utils import ensure_dir, set_global_seed, stable_fingerprint


def _resolve_qcqp_num_test_instance(params):
    params = dict(params)
    if "n_samples" in params:
        raise ValueError("QCQP INN tests use num_test_instance; train_config['n_samples'] controls INN training.")
    if "batch_size" in params or "total_iteration" in params:
        raise ValueError("QCQP INN training controls use train_config, not top-level batch_size/total_iteration.")
    params["num_test_instance"] = int(params["num_test_instance"])
    return params


def _stable_qcqp_training_cache_label(*, problem_args, model_args, train_args, seed, dtype):
    base = (
        f"qcqp_n{int(problem_args['n_var'])}"
        f"_q{int(problem_args['n_qua_cons'])}"
        f"_seed{int(seed)}"
    )
    payload = {
        "version": 1,
        "seed": int(seed),
        "dtype": str(dtype),
        "problem": problem_args,
        "model": model_args,
        "train": train_args,
    }
    digest = stable_fingerprint(payload)[:12]
    safe_base = re.sub(r"[^A-Za-z0-9_.-]+", "_", base).strip("._")
    return f"{safe_base}_{digest}"


def _qcqp_training_cache_dir(output_dir, *, problem_args, model_args, train_args, seed, dtype):
    label = _stable_qcqp_training_cache_label(
        problem_args=problem_args,
        model_args=model_args,
        train_args=train_args,
        seed=seed,
        dtype=dtype,
    )
    if output_dir is None:
        root = Path("results") / "_scratch" / "qcqp" / "training_cache"
    else:
        root = Path(output_dir).parent / "training_cache"
    return ensure_dir(root / label)


def _visualize_instance_indices(value, n_samples):
    n_samples = max(1, int(n_samples))
    if value is None:
        raw_indices = [0]
    elif isinstance(value, str) and value.strip().lower() == "all":
        raw_indices = range(n_samples)
    elif isinstance(value, (list, tuple, set)):
        raw_indices = list(value)
    else:
        raw_indices = [value]
    indices = []
    for raw in raw_indices:
        idx = int(raw)
        if idx < 0 or idx >= n_samples:
            raise ValueError(f"visualize_instance_idx={idx} is outside available range [0, {n_samples - 1}].")
        if idx not in indices:
            indices.append(idx)
    return indices or [0]


def _merge_instance_visualization_artifacts(target, source, instance_idx, multiple):
    if not multiple:
        target.update(source)
        return
    for key, value in source.items():
        target[f"{key}_inst{int(instance_idx)}"] = value


def _build_qcqp_inn_case_context(output_dir, params):
    params = _resolve_qcqp_num_test_instance(dict(params))
    seed = int(params["seed"])
    set_global_seed(seed)
    runtime_device, runtime_dtype = resolve_runtime(
        params["device"],
        params["dtype"],
        default_device="auto",
    )
    artifact_dir = artifact_root(output_dir)
    normalized = normalize_qcqp_inn_benchmark_config(
        seed=seed,
        n_var=int(params["n_var"]),
        n_qua_cons=int(params["n_qua_cons"]),
        n_linear_cons=int(params["n_linear_cons"]),
        runtime_device=runtime_device,
        runtime_dtype=runtime_dtype,
        n_samples=10000,
        batch_size=256,
        total_iteration=10000,
        base_inn_args={},
        base_optimizer_config={},
        problem_config=params["problem_config"],
        model_config=require_explicit_config(params["model_config"], "model_config"),
        optimizer_config=require_explicit_config(params["optimizer_config"], "optimizer_config"),
        train_config=require_explicit_config(params["train_config"], "train_config"),
        evaluation_config=require_explicit_config(params.get("evaluation_config"), "evaluation_config"),
    )
    problem_args = normalized["problem"]
    problem_context = build_qcqp_problem_context(
        seed=seed,
        problem_args=problem_args,
        device=runtime_device,
        dtype=runtime_dtype,
    )
    data = problem_context["qc_problem"]
    save_dir = _qcqp_training_cache_dir(
        output_dir,
        problem_args=problem_args,
        model_args=normalized["model"],
        train_args=normalized["train"],
        seed=seed,
        dtype=runtime_dtype,
    )
    return {
        "params": params,
        "seed": seed,
        "runtime_device": runtime_device,
        "runtime_dtype": runtime_dtype,
        "artifact_dir": artifact_dir,
        "save_dir": save_dir,
        "normalized": normalized,
        "problem_args": problem_args,
        "model_args": normalized["model"],
        "optimizer_args": normalized["optimizer"],
        "train_args": normalized["train"],
        "evaluation_args": normalized["evaluation"],
        "data": data,
    }


def _load_or_train_qcqp_inn_case(case_context, *, retrain):
    resource = prepare_learning_mapping(
        "inn",
        case_context["data"],
        problem_args=case_context["problem_args"],
        model_args=case_context["model_args"],
        train_args=case_context["train_args"],
        save_dir=case_context["save_dir"],
        retrain=bool(retrain),
        runtime_device=case_context["runtime_device"],
        runtime_dtype=case_context["runtime_dtype"],
        ensure_results_save_freq=True,
    )
    return (
        resource["model"],
        resource["training_record"],
        resource["model_path"],
        resource["record_path"],
    )


def _sample_qcqp_inn_test_instances(case_context):
    """Sample the test instance batch once and pass it to every compared solver."""

    return case_context["data"].sample_instance_batch(
        n_instances=int(case_context["params"]["num_test_instance"]),
        seed=int(case_context["seed"]),
        sample_obj=True,
        device=case_context["runtime_device"],
        dtype=case_context["runtime_dtype"],
    )


def _prepare_qcqp_inn_training_context(case_context):
    """Prepare the INN mapping from an already-built QCQP case context."""

    return _load_or_train_qcqp_inn_case(
        case_context,
        retrain=case_context["params"]["retrain"],
    )


__all__ = [
    "_build_qcqp_inn_case_context",
    "_load_or_train_qcqp_inn_case",
    "_merge_instance_visualization_artifacts",
    "_prepare_qcqp_inn_training_context",
    "_qcqp_training_cache_dir",
    "_resolve_qcqp_num_test_instance",
    "_sample_qcqp_inn_test_instances",
    "_stable_qcqp_training_cache_label",
    "_visualize_instance_indices",
]

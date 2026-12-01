"""Shared predictor/post-processing benchmark runner for parametric problems."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Callable

import torch

from homopt.records.artifacts import artifact_mapping, artifact_root, build_benchmark_payload
from homopt.experiments.common.config import require_explicit_config
from homopt.experiments.common.parametric_runtime import (
    require_parametric_problem_family,
    run_prediction_refinement_route,
    sample_disjoint_parametric_instance_batches,
    sample_parametric_instances,
)
from homopt.experiments.common.reports import (
    build_parametric_learning_baseline_output,
    build_parametric_learning_metrics,
)
from homopt.experiments.common.learning_reports import save_parametric_learning_artifacts
from homopt.experiments.common.runtime import resolve_runtime
from homopt.learning import ConstantDecisionPredictor, NeuralDecisionPredictor
from homopt.learning.training import prepare_decision_predictor
from homopt.learning.training.cache import training_time_from_record
from homopt.problems.base import ParametricProblemBase
from homopt.problems.evaluation import evaluate_parametric_constraint_violation
from homopt.problems.instances import instance_batch_identity
from homopt.utils import ensure_dir, set_global_seed
from homopt.utils.identity import canonicalize_identity
from homopt.utils import synchronized_perf_counter


_REFERENCE_POLICIES = frozenset({"required", "if_available"})
PARAMETRIC_LEARNING_CONFIG_SCHEMA = "parametric_learning_explicit_split_v7"

_PREDICTOR_TRAIN_KEYS = {
    "n_samples",
    "batch_size",
    "total_iteration",
    "pre_training",
    "resultsSaveFreq",
    "training_seed",
}
_PREDICTOR_MODEL_KEYS = {
    "h_dim",
    "num_layer",
    "outact",
    "dropout",
    "lr",
    "weight_decay",
    "lr_decay",
    "lr_decay_step",
    "w_ineq",
    "w_obj",
    "approach",
    "supervise_target",
    "solver_name",
    "solver_options",
    "allow_target_fallback",
}


@dataclass(frozen=True)
class ParametricLearningSpec:
    family: str
    artifact_prefix: str
    supported_baselines: tuple[str, ...]
    build_problem: Callable[..., ParametricProblemBase]
    make_refiner: Callable
    metadata: Callable
    configurable_refiners: tuple[str, ...] = ()
    normalize_refiner_config: Callable | None = None
    reference_provider: Callable | None = None
    solver_target_provider: Callable | None = None


def _require_config_mapping(value, *, name):
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping, got {type(value).__name__}.")
    return dict(value)


def normalize_learning_refiner_configs(
    refiner_configs,
    *,
    supported_baselines,
    configurable_refiners=(),
):
    """Validate canonical, method-owned refiner configurations."""

    supported = {str(name) for name in supported_baselines}
    configurable = {str(name) for name in configurable_refiners}
    if refiner_configs is None:
        return {}

    raw_configs = _require_config_mapping(refiner_configs, name="refiner_configs")
    normalized = {}
    for raw_name, raw_config in raw_configs.items():
        name = str(raw_name).strip()
        if name not in supported:
            raise ValueError(
                f"refiner_configs contains unsupported baseline {name!r}; "
                f"supported baselines are {sorted(supported)}."
            )
        if configurable and name not in configurable:
            raise ValueError(
                f"Baseline {name!r} does not consume a refiner configuration. "
                f"Configurable refiners are {sorted(configurable)}."
            )
        if name in normalized:
            raise ValueError(f"refiner_configs contains duplicate baseline {name!r} after normalization.")
        normalized[name] = _require_config_mapping(raw_config, name=f"refiner_configs[{name!r}]")
    return normalized


def normalize_learning_evaluation_config(evaluation_config):
    """Resolve reporting tolerance and the experiment's reference contract."""

    if evaluation_config is None:
        raise ValueError(
            "evaluation_config is required and must explicitly set feasibility_tol and "
            "reference_policy ('required' or 'if_available')."
        )
    config = _require_config_mapping(evaluation_config, name="evaluation_config")
    unexpected = sorted(set(config) - {"feasibility_tol", "reference_policy"})
    if unexpected:
        raise ValueError(
            "evaluation_config supports only 'feasibility_tol' and 'reference_policy'; "
            f"unexpected keys: {unexpected}."
        )
    missing = sorted({"feasibility_tol", "reference_policy"} - set(config))
    if missing:
        raise ValueError(
            "evaluation_config must explicitly set feasibility_tol and reference_policy; "
            f"missing keys: {missing}."
        )
    tolerance = config["feasibility_tol"]
    reference_policy = str(config["reference_policy"]).strip().lower()

    try:
        tolerance = float(tolerance)
    except (TypeError, ValueError) as exc:
        raise ValueError("evaluation_config.feasibility_tol must be a finite nonnegative float.") from exc
    if not isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("evaluation_config.feasibility_tol must be a finite nonnegative float.")
    if reference_policy not in _REFERENCE_POLICIES:
        raise ValueError(
            "evaluation_config.reference_policy must be 'required' or 'if_available'."
        )
    return {
        "feasibility_tol": tolerance,
        "reference_policy": reference_policy,
    }


def normalize_predictor_training_config(predictor_model_config, predictor_train_config):
    """Compile the complete, approach-aware neural predictor configuration."""
    raw_model = require_explicit_config(predictor_model_config, "predictor_model_config")
    raw_train = require_explicit_config(predictor_train_config, "predictor_train_config")
    unexpected_model = sorted(set(raw_model) - _PREDICTOR_MODEL_KEYS)
    unexpected_train = sorted(set(raw_train) - _PREDICTOR_TRAIN_KEYS)
    if unexpected_model:
        raise ValueError(f"Unsupported predictor_model_config keys: {unexpected_model}.")
    if unexpected_train:
        raise ValueError(f"Unsupported predictor_train_config keys: {unexpected_train}.")
    required_train = {"n_samples", "batch_size", "total_iteration", "training_seed"}
    missing = sorted(required_train - set(raw_train))
    if missing:
        raise ValueError(f"predictor_train_config is missing explicit keys: {missing}.")

    def _integer(value, *, name):
        if isinstance(value, bool):
            raise ValueError(f"{name} must be an integer, not a boolean.")
        try:
            result = int(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{name} must be an integer.") from exc
        try:
            exact = float(value) == float(result)
        except (TypeError, ValueError, OverflowError):
            exact = str(value).strip() == str(result)
        if not exact:
            raise ValueError(f"{name} must be an integer; fractional values are not truncated.")
        return result

    normalized_train = dict(raw_train)
    for key in ("n_samples", "batch_size", "total_iteration", "training_seed"):
        normalized_train[key] = _integer(
            normalized_train[key],
            name=f"predictor_train_config.{key}",
        )
    if normalized_train["n_samples"] <= 0:
        raise ValueError("predictor_train_config.n_samples must be positive.")
    if normalized_train["batch_size"] <= 0:
        raise ValueError("predictor_train_config.batch_size must be positive.")
    if normalized_train["batch_size"] > normalized_train["n_samples"]:
        raise ValueError(
            "predictor_train_config.batch_size cannot exceed n_samples; "
            "explicit requests are not silently clipped."
        )
    if normalized_train["total_iteration"] < 0:
        raise ValueError("predictor_train_config.total_iteration must be nonnegative.")
    normalized_train["pre_training"] = _integer(
        raw_train.get("pre_training", 0),
        name="predictor_train_config.pre_training",
    )
    if normalized_train["pre_training"] < 0:
        raise ValueError("predictor_train_config.pre_training must be nonnegative.")
    normalized_train["resultsSaveFreq"] = _integer(
        raw_train.get("resultsSaveFreq", normalized_train["total_iteration"] + 1),
        name="predictor_train_config.resultsSaveFreq",
    )
    if normalized_train["resultsSaveFreq"] <= 0:
        raise ValueError("predictor_train_config.resultsSaveFreq must be positive.")

    if "approach" not in raw_model:
        raise ValueError(
            "predictor_model_config must explicitly set approach to 'supervise' or 'unsupervise'."
        )
    approach = str(raw_model["approach"]).strip().lower()
    if approach not in {"supervise", "unsupervise"}:
        raise ValueError("predictor_model_config.approach must be 'supervise' or 'unsupervise'.")

    def _finite_float(key, default, *, lower, upper=None, upper_inclusive=True):
        try:
            value = float(raw_model.get(key, default))
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                f"predictor_model_config.{key} must be a finite number."
            ) from exc
        if not isfinite(value) or value < lower:
            raise ValueError(f"predictor_model_config.{key} is outside its valid range.")
        if upper is not None and (value > upper if upper_inclusive else value >= upper):
            raise ValueError(f"predictor_model_config.{key} is outside its valid range.")
        return value

    h_dim = _integer(raw_model.get("h_dim", 64), name="predictor_model_config.h_dim")
    num_layer = _integer(
        raw_model.get("num_layer", 3),
        name="predictor_model_config.num_layer",
    )
    if h_dim <= 0:
        raise ValueError("predictor_model_config.h_dim must be positive.")
    if num_layer < 0:
        raise ValueError("predictor_model_config.num_layer must be nonnegative.")
    outact_raw = raw_model.get("outact", "tanh")
    outact = None if outact_raw is None else str(outact_raw).strip().lower()
    if outact not in {None, "tanh", "sigmoid"}:
        raise ValueError("predictor_model_config.outact must be null, 'tanh', or 'sigmoid'.")
    normalized_model = {
        "h_dim": h_dim,
        "num_layer": num_layer,
        "outact": outact,
        "dropout": _finite_float("dropout", 0.1, lower=0.0, upper=1.0, upper_inclusive=False),
        "lr": _finite_float("lr", 1e-4, lower=0.0),
        "weight_decay": _finite_float("weight_decay", 1e-5, lower=0.0),
        "lr_decay": _finite_float("lr_decay", 1.0, lower=0.0),
        "lr_decay_step": _integer(
            raw_model.get("lr_decay_step", max(normalized_train["total_iteration"], 1)),
            name="predictor_model_config.lr_decay_step",
        ),
        "w_ineq": _finite_float("w_ineq", 1e-3, lower=0.0),
        "approach": approach,
    }
    if normalized_model["lr"] <= 0.0:
        raise ValueError("predictor_model_config.lr must be positive.")
    if normalized_model["lr_decay"] <= 0.0:
        raise ValueError("predictor_model_config.lr_decay must be positive.")
    if normalized_model["lr_decay_step"] <= 0:
        raise ValueError("predictor_model_config.lr_decay_step must be positive.")

    target_raw = raw_model.get("supervise_target")
    target = None if target_raw is None else str(target_raw).strip().lower()
    if target not in {None, "dataset", "fixed_center", "solver"}:
        raise ValueError(
            "predictor_model_config.supervise_target must be 'dataset', "
            "'fixed_center', or 'solver'."
        )
    if approach == "supervise" and target is None:
        raise ValueError("Supervised predictor training requires predictor_model_config.supervise_target.")
    if approach == "supervise" and "w_obj" in raw_model:
        raise ValueError("predictor_model_config.w_obj is inactive for supervised training.")
    if approach == "unsupervise":
        normalized_model["w_obj"] = _finite_float("w_obj", 1e-2, lower=0.0)
        if normalized_train["pre_training"] > 0 and target is None:
            raise ValueError(
                "Unsupervised predictor pre_training requires an explicit supervise_target."
            )
        if normalized_train["pre_training"] == 0 and target is not None:
            raise ValueError(
                "predictor_model_config.supervise_target is inactive when unsupervised "
                "pre_training is zero."
            )
    if target is not None:
        normalized_model["supervise_target"] = target

    solver_keys = {"solver_name", "solver_options", "allow_target_fallback"}
    configured_solver_keys = sorted(set(raw_model) & solver_keys)
    if target == "solver":
        solver_name = str(raw_model.get("solver_name", "auto")).strip()
        if not solver_name:
            raise ValueError("predictor_model_config.solver_name must be nonempty.")
        solver_options = raw_model.get("solver_options", {})
        if not isinstance(solver_options, Mapping):
            raise ValueError("predictor_model_config.solver_options must be a mapping.")
        allow_fallback = raw_model.get("allow_target_fallback", False)
        if not isinstance(allow_fallback, bool):
            raise ValueError("predictor_model_config.allow_target_fallback must be a boolean.")
        normalized_model.update(
            {
                "solver_name": solver_name,
                "solver_options": canonicalize_identity(dict(solver_options)),
                "allow_target_fallback": allow_fallback,
            }
        )
    elif configured_solver_keys:
        raise ValueError(
            "Predictor solver target settings are inactive unless supervise_target='solver': "
            f"{configured_solver_keys}."
        )
    return normalized_model, normalized_train


def _validate_learning_reference(problem_family, instance_batch, reference_y, *, tolerance):
    """Validate an aligned reference before any comparison metric can consume it."""

    reference_y = torch.as_tensor(
        reference_y,
        device=problem_family.device,
        dtype=problem_family.dtype,
    )
    expected_shape = (len(instance_batch), problem_family.nvar)
    if tuple(reference_y.shape) != expected_shape:
        raise ValueError(
            "Reference decisions are not aligned with the evaluation batch: "
            f"expected shape {expected_shape}, got {tuple(reference_y.shape)}."
        )
    if not bool(torch.isfinite(reference_y).all()):
        raise ValueError("Reference decisions contain nonfinite values.")
    objective = problem_family.objective_xy(
        instance_batch.inputs,
        reference_y,
        objective_batch=instance_batch.objectives,
    )
    if not bool(torch.isfinite(objective).all()):
        raise ValueError("Reference decisions produce nonfinite objective values.")
    residual = problem_family.constraint_residual_xy(
        instance_batch.inputs,
        reference_y,
        clip=False,
    )
    violation = evaluate_parametric_constraint_violation(problem_family, residual)
    max_violation = 0.0 if violation.numel() == 0 else float(violation.max().detach().cpu())
    if not isfinite(max_violation) or max_violation > float(tolerance):
        raise ValueError(
            "Reference decisions fail the canonical feasibility check: "
            f"max_violation={max_violation:.6g}, tolerance={float(tolerance):.6g}."
        )
    return reference_y, max_violation


def build_parametric_learning_problem_provenance(
    problem_family,
    *,
    seed,
    runtime_device,
    runtime_dtype,
    problem_kwargs,
):
    """Return JSON-safe construction and realized-family provenance.

    Training caches previously received hand-picked display metadata, which
    omitted nested ``problem_config`` settings.  The full construction request
    and the family identity now travel together into both the checkpoint
    identity and recorded experiment metadata.
    """

    family_identity = problem_family.family_identity
    if not hasattr(family_identity, "to_dict"):
        raise TypeError(
            f"{type(problem_family).__name__}.family_identity must expose to_dict() for learning provenance."
        )
    return {
        "problem_construction_config": canonicalize_identity(
            {
                "seed": int(seed),
                "runtime": {
                    "device": str(runtime_device),
                    "dtype": str(runtime_dtype),
                },
                "builder_kwargs": dict(problem_kwargs or {}),
            }
        ),
        "problem_family_identity": canonicalize_identity(family_identity.to_dict()),
    }


def normalize_learning_baselines(baselines, supported_baselines, *, family):
    supported = set(supported_baselines)
    normalized = []
    seen = set()
    for name in baselines:
        name = str(name).strip()
        if name not in supported:
            raise ValueError(f"Unsupported {family} learning baseline: {name}")
        if name in seen:
            continue
        seen.add(name)
        normalized.append(name)
    return normalized


def prepare_parametric_predictor(
    *,
    predictor_type,
    prediction_value,
    training_seed,
    training_instance_batch,
    runtime_device,
    runtime_dtype,
    problem_family,
    training_problem_identity,
    save_dir,
    output_dir,
    retrain,
    predictor_model_config,
    predictor_train_config,
    family,
    training_target_decision=None,
    solver_target_provider=None,
):
    problem_family = require_parametric_problem_family(
        problem_family,
        caller="prepare_parametric_predictor",
    )
    predictor_key = str(predictor_type).strip().lower()
    if predictor_key in {"constant", "constant_decision"}:
        if predictor_model_config or predictor_train_config or retrain:
            raise ValueError(
                "A constant predictor does not consume predictor model/train config or retrain."
            )
        return {
            "predictor": ConstantDecisionPredictor(problem_family.nvar, value=prediction_value),
            "train_time": 0.0,
            "prepare_wall_time": 0.0,
        }, {}
    if predictor_key not in {"nn", "nn_decision", "neural", "neural_decision"}:
        raise ValueError(f"Unsupported {family} predictor_type: {predictor_type}")
    if training_instance_batch is None:
        raise ValueError("Neural predictor preparation requires an explicit training instance batch.")

    model_cfg = {
        **dict(predictor_model_config),
        "device": str(runtime_device),
        "dtype": runtime_dtype,
    }
    train_cfg = dict(predictor_train_config)
    train_cfg["training_seed"] = int(training_seed)
    prepare_start = synchronized_perf_counter(runtime_device)
    predictor_resource = prepare_decision_predictor(
        problem_family,
        problem_args=training_problem_identity,
        model_args=model_cfg,
        train_args=train_cfg,
        save_dir=save_dir / "decision_predictor",
        retrain=retrain,
        ensure_results_save_freq=True,
        training_instance_batch=training_instance_batch,
        training_target_decision=training_target_decision,
        solver_target_provider=solver_target_provider,
    )
    prepare_wall_time = float(synchronized_perf_counter(runtime_device) - prepare_start)
    model = predictor_resource["model"]
    record = predictor_resource["training_record"]
    model_path = predictor_resource["model_path"]
    record_path = predictor_resource["record_path"]
    identity_path = predictor_resource["identity_path"]
    return {
        "predictor": NeuralDecisionPredictor(model, problem_family),
        "train_time": training_time_from_record(record),
        "prepare_wall_time": prepare_wall_time,
        "checkpoint_cache_hit": bool(record.get("checkpoint_cache_hit", False)),
        "checkpoint_creation_reason": record.get("checkpoint_creation_reason"),
    }, artifact_mapping(
        output_dir,
        predictor_model=model_path,
        predictor_training_record=record_path,
        predictor_training_identity=identity_path,
    )


def run_parametric_learning_benchmark(
    *,
    spec: ParametricLearningSpec,
    seed=2026,
    evaluation_seed=None,
    n_samples=8,
    predictor_type="constant",
    prediction_value=0.0,
    baselines=None,
    predictor_model_config=None,
    predictor_train_config=None,
    evaluation_config=None,
    reference_solver_config=None,
    refiner_configs=None,
    retrain=False,
    output_dir=None,
    device=None,
    dtype=None,
    problem_kwargs=None,
):
    if evaluation_seed is None:
        raise ValueError("Parametric learning benchmarks require an explicit evaluation_seed.")
    evaluation_seed = int(evaluation_seed)
    set_global_seed(seed)
    runtime_device, runtime_dtype = resolve_runtime(device, dtype, default_device="cpu")
    enabled = normalize_learning_baselines(
        spec.supported_baselines if baselines is None else baselines,
        spec.supported_baselines,
        family=spec.family,
    )
    if not enabled:
        raise ValueError(f"{spec.family} learning benchmark requires at least one baseline.")

    resolved_refiner_configs = normalize_learning_refiner_configs(
        refiner_configs,
        supported_baselines=spec.supported_baselines,
        configurable_refiners=spec.configurable_refiners,
    )
    inactive_refiner_configs = sorted(set(resolved_refiner_configs) - set(enabled))
    if inactive_refiner_configs:
        raise ValueError(
            "refiner_configs contains disabled baselines: "
            f"{inactive_refiner_configs}. Configure only active methods."
        )
    if spec.normalize_refiner_config is not None:
        configurable = set(spec.configurable_refiners)
        for baseline in enabled:
            if baseline in configurable:
                resolved_refiner_configs[baseline] = spec.normalize_refiner_config(
                    baseline,
                    resolved_refiner_configs.get(baseline, {}),
                )
    resolved_evaluation_config = normalize_learning_evaluation_config(evaluation_config)
    if reference_solver_config is not None and spec.reference_provider is None:
        raise ValueError(
            f"{spec.family} does not provide an experiment-owned exact reference solver; "
            "reference_solver_config is unsupported."
        )

    predictor_key = str(predictor_type).strip().lower()
    neural_predictor = predictor_key in {"nn", "nn_decision", "neural", "neural_decision"}
    if neural_predictor:
        resolved_model_config, resolved_train_config = normalize_predictor_training_config(
            predictor_model_config,
            predictor_train_config,
        )
        if resolved_model_config.get("supervise_target") == "solver" and spec.solver_target_provider is None:
            raise ValueError(
                f"{spec.family} does not provide solver-generated training targets; "
                "supervise_target='solver' is unsupported."
            )
        training_seed = int(resolved_train_config["training_seed"])
    else:
        if predictor_key not in {"constant", "constant_decision"}:
            raise ValueError(f"Unsupported {spec.family} predictor_type: {predictor_type}")
        if predictor_model_config or predictor_train_config or retrain:
            raise ValueError(
                "A constant predictor does not consume predictor model/train config or retrain."
            )
        resolved_model_config = None
        resolved_train_config = None
        training_seed = None

    problem_family_kwargs = dict(problem_kwargs or {})
    data_start = synchronized_perf_counter(runtime_device)
    problem_family = require_parametric_problem_family(
        spec.build_problem(
            seed=seed,
            device=runtime_device,
            dtype=runtime_dtype,
            **problem_family_kwargs,
        ),
        caller="run_parametric_learning_benchmark",
    )
    if neural_predictor:
        training_instance_batch, instance_batch, split_provenance = sample_disjoint_parametric_instance_batches(
            problem_family,
            n_training=resolved_train_config["n_samples"],
            n_evaluation=n_samples,
            training_seed=training_seed,
            evaluation_seed=evaluation_seed,
        )
    else:
        training_instance_batch = None
        instance_batch = sample_parametric_instances(
            problem_family,
            n_instances=n_samples,
            seed=evaluation_seed,
            sample_obj=False,
        )
        split_provenance = {
            "policy": "evaluation_only_v1",
            "training": None,
            "evaluation": instance_batch_identity(instance_batch),
            "evaluation_seed": evaluation_seed,
        }
    data_collection_time = float(synchronized_perf_counter(runtime_device) - data_start)
    problem_family_args = dict(spec.metadata(problem_family, seed=seed, **problem_family_kwargs))
    realized_provenance = build_parametric_learning_problem_provenance(
        problem_family,
        seed=seed,
        runtime_device=runtime_device,
        runtime_dtype=runtime_dtype,
        problem_kwargs=problem_family_kwargs,
    )
    problem_family_args.update(realized_provenance)
    # Checkpoint reuse is governed by the realized mathematical/data family,
    # not display metadata such as an absolute dataset path.  The full
    # construction request remains in the experiment summary for auditability.
    training_problem_identity = {
        "schema": "parametric_training_family_identity_v1",
        "problem_family_identity": realized_provenance["problem_family_identity"],
    }

    artifact_dir = artifact_root(output_dir)
    save_dir = artifact_dir if artifact_dir is not None else ensure_dir(Path("results") / "_scratch" / spec.artifact_prefix)
    training_target_decision = None
    if neural_predictor and resolved_model_config.get("supervise_target") == "dataset":
        reference_for_batch = getattr(problem_family, "reference_decisions_for_instance_batch", None)
        if not callable(reference_for_batch):
            raise ValueError(
                f"{type(problem_family).__name__} does not provide aligned dataset targets "
                "for supervised predictor training."
            )
        training_target_decision = reference_for_batch(training_instance_batch)
        if training_target_decision is None:
            raise ValueError("The selected parametric dataset has no supervised reference decisions.")

    reference_for_batch = getattr(problem_family, "reference_decisions_for_instance_batch", None)
    reference_y = None
    reference_artifacts = {}
    reference_provenance = None
    resolved_reference_solver_config = None
    provider_requested = spec.reference_provider is not None and (
        resolved_evaluation_config["reference_policy"] == "required"
        or reference_solver_config is not None
    )
    if provider_requested:
        reference_resource = spec.reference_provider(
            problem_family=problem_family,
            instance_batch=instance_batch,
            solver_config=reference_solver_config,
            output_dir=output_dir,
        )
        if not isinstance(reference_resource, Mapping):
            raise TypeError("A parametric reference provider must return a mapping.")
        reference_y = reference_resource.get("decisions")
        resolved_reference_solver_config = reference_resource.get("solver_config")
        reference_provenance = dict(reference_resource.get("provenance") or {})
        reference_artifacts = dict(reference_resource.get("artifacts") or {})
    elif callable(reference_for_batch):
        reference_y = reference_for_batch(instance_batch)
        if reference_y is not None:
            reference_provenance = {
                "provider": "problem_family_precomputed_reference",
                "optimality_certified": False,
            }

    if reference_y is not None:
        reference_y, reference_max_violation = _validate_learning_reference(
            problem_family,
            instance_batch,
            reference_y,
            tolerance=resolved_evaluation_config["feasibility_tol"],
        )
        reference_provenance = dict(reference_provenance or {})
        reference_provenance["max_canonical_violation"] = reference_max_violation
        reference_provenance.setdefault("optimality_certified", False)
    if resolved_evaluation_config["reference_policy"] == "required" and reference_y is None:
        raise ValueError(
            "evaluation_config.reference_policy='required', but no aligned reference "
            "decision was produced for the evaluation batch."
        )

    predictor_resource, predictor_artifacts = prepare_parametric_predictor(
        predictor_type=predictor_type,
        prediction_value=prediction_value if not neural_predictor else None,
        training_seed=training_seed,
        training_instance_batch=training_instance_batch,
        runtime_device=runtime_device,
        runtime_dtype=runtime_dtype,
        problem_family=problem_family,
        training_problem_identity=training_problem_identity,
        save_dir=save_dir,
        output_dir=output_dir,
        retrain=retrain,
        predictor_model_config=resolved_model_config,
        predictor_train_config=resolved_train_config,
        family=spec.family,
        training_target_decision=training_target_decision,
        solver_target_provider=spec.solver_target_provider,
    )

    objective_quality_available = reference_y is not None
    reference_optimality_certified = bool(
        reference_provenance is not None
        and reference_provenance.get("optimality_certified", False)
    )
    evaluation_scope = (
        "feasibility_and_reference_quality"
        if objective_quality_available
        else "feasibility_and_raw_objective_only"
    )

    predictor_start = synchronized_perf_counter(runtime_device)
    raw_prediction_tensor = predictor_resource["predictor"].predict(instance_batch.inputs)
    predictor_inference_time = float(synchronized_perf_counter(runtime_device) - predictor_start)

    rows = []
    results = {}
    prediction_payload = {
        "raw_predictions": raw_prediction_tensor.detach().cpu().numpy(),
        "refined_predictions": {},
    }
    for baseline in enabled:
        refiner = spec.make_refiner(baseline, resolved_refiner_configs.get(baseline, {}))
        summary, runtime = run_prediction_refinement_route(
            problem_family=problem_family,
            instance_batch=instance_batch,
            predictor=predictor_resource["predictor"],
            refiner=refiner,
            tol=resolved_evaluation_config["feasibility_tol"],
            include_predictions=True,
            raw_predictions=raw_prediction_tensor,
            reference_y=reference_y,
        )
        runtime["predictor_inference_time_sec"] = predictor_inference_time
        runtime["method_total_time_sec"] = predictor_inference_time + runtime["refiner_time_sec"]
        raw_predictions = summary.pop("raw_predictions")
        refined_predictions = summary.pop("refined_predictions")
        row, result, prediction_entry = build_parametric_learning_baseline_output(
            baseline=baseline,
            summary=summary,
            runtime=runtime,
            n_samples=n_samples,
            raw_predictions=raw_predictions,
            refined_predictions=refined_predictions,
            predictor_train_time=predictor_resource["train_time"],
            postprocess_train_time=0.0,
        )
        rows.append(row)
        results[baseline] = result
        prediction_payload["refined_predictions"][baseline] = prediction_entry["refined_predictions"]

    metrics = build_parametric_learning_metrics(
        results=results,
        enabled_baselines=enabled,
        seed=seed,
        n_samples=n_samples,
        prediction_value=prediction_value if not neural_predictor else None,
        metadata=problem_family_args,
        rows=rows,
    )
    metrics["config_schema"] = PARAMETRIC_LEARNING_CONFIG_SCHEMA
    metrics["evaluation_config"] = dict(resolved_evaluation_config)
    metrics["evaluation_seed"] = evaluation_seed
    metrics["training_seed"] = training_seed
    metrics["train_test_split"] = canonicalize_identity(split_provenance)
    metrics["reference_available"] = reference_y is not None
    metrics["reference_used"] = reference_y is not None
    metrics["reference_optimality_certified"] = reference_optimality_certified
    metrics["reference_solver_config"] = canonicalize_identity(resolved_reference_solver_config)
    metrics["reference_provenance"] = canonicalize_identity(reference_provenance)
    metrics["evaluation_scope"] = evaluation_scope
    metrics["objective_quality_available"] = bool(objective_quality_available)
    metrics["predictor_type"] = "neural" if neural_predictor else "constant"
    metrics["predictor_model_config"] = canonicalize_identity(resolved_model_config)
    metrics["predictor_train_config"] = canonicalize_identity(resolved_train_config)
    metrics["predictor_train_time_sec"] = float(predictor_resource["train_time"])
    metrics["predictor_prepare_wall_time_sec"] = float(
        predictor_resource["prepare_wall_time"]
    )
    metrics["predictor_checkpoint_cache_hit"] = bool(
        predictor_resource.get("checkpoint_cache_hit", False)
    )
    metrics["predictor_checkpoint_creation_reason"] = predictor_resource.get(
        "checkpoint_creation_reason"
    )
    metrics["predictor_inference_time_sec"] = predictor_inference_time
    metrics["refiner_configs"] = {
        baseline: canonicalize_identity(resolved_refiner_configs[baseline])
        for baseline in enabled
        if baseline in resolved_refiner_configs
    }
    metrics["workflow_stages"] = [
        "data_collection",
        *(["reference_solving_or_loading"] if provider_requested else []),
        "predictor_training_or_loading",
        "postprocess_evaluation",
    ]
    metrics["data_collection_time_sec"] = data_collection_time
    artifacts = save_parametric_learning_artifacts(
        output_dir,
        metrics=metrics,
        rows=rows,
        prediction_payload=prediction_payload,
        evaluation_batch_payload={
            "inputs": instance_batch.inputs.detach().cpu().numpy(),
            "objectives": (
                None
                if instance_batch.objectives is None
                else instance_batch.objectives.detach().cpu().numpy()
            ),
            "reference_y": None if reference_y is None else reference_y.detach().cpu().numpy(),
            "provenance": split_provenance["evaluation"],
        },
        artifact_prefix=spec.artifact_prefix,
    )
    artifacts.update(predictor_artifacts)
    artifacts.update(reference_artifacts)
    return build_benchmark_payload(
        objective=None,
        feasible=None,
        artifacts=artifacts,
        **metrics,
    )


__all__ = [
    "PARAMETRIC_LEARNING_CONFIG_SCHEMA",
    "ParametricLearningSpec",
    "build_parametric_learning_problem_provenance",
    "normalize_learning_baselines",
    "normalize_learning_evaluation_config",
    "normalize_learning_refiner_configs",
    "normalize_predictor_training_config",
    "prepare_parametric_predictor",
    "run_parametric_learning_benchmark",
]

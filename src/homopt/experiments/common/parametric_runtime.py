"""Shared runtime helpers for parametric learning routes."""

from __future__ import annotations

from homopt.learning import summarize_prediction_decisions
from homopt.problems.binding import (
    require_parametric_family,
    require_problem_instance_batch,
    sample_problem_instance_batch,
)
from homopt.problems.base import ParametricProblemBase
from homopt.problems.instances import ProblemInstanceBatch, require_disjoint_instance_batches
from homopt.utils import synchronized_perf_counter


def require_parametric_problem_family(
    problem_family: ParametricProblemBase,
    *,
    caller: str,
) -> ParametricProblemBase:
    """Return a learning-route family or raise a boundary-specific error.

    Fixed problems may participate in a parametric route only through an
    explicit ``FixedProblemParametricAdapter``.  Checking the concrete base
    class here prevents a fixed x-space problem from accidentally acquiring
    parametric semantics through duck typing.
    """

    try:
        return require_parametric_family(problem_family, consumer=caller)
    except TypeError as error:
        raise TypeError(
            f"{error} Wrap a fixed x-space problem explicitly with "
            "FixedProblemParametricAdapter before using a parametric route."
        ) from None


def _require_instance_batch(instance_batch, *, caller):
    if not isinstance(instance_batch, ProblemInstanceBatch):
        raise TypeError(
            f"{caller} requires a ProblemInstanceBatch, got "
            f"{type(instance_batch).__name__}."
        )
    return instance_batch


def sample_disjoint_parametric_instance_batches(
    problem_family: ParametricProblemBase,
    *,
    n_training,
    n_evaluation,
    training_seed,
    evaluation_seed,
):
    """Sample and verify the explicit training/evaluation split for a family."""

    problem_family = require_parametric_problem_family(
        problem_family,
        caller="sample_disjoint_parametric_instance_batches",
    )
    if int(training_seed) == int(evaluation_seed):
        raise ValueError(
            "training_seed and evaluation_seed must differ; the fingerprint check "
            "below remains authoritative for finite or colliding samplers."
        )

    family_split = getattr(problem_family, "sample_disjoint_instance_batches", None)
    if callable(family_split):
        training_batch, evaluation_batch = family_split(
            n_training=int(n_training),
            n_evaluation=int(n_evaluation),
            training_seed=int(training_seed),
            evaluation_seed=int(evaluation_seed),
        )
    else:
        training_batch = sample_parametric_instances(
            problem_family,
            n_instances=int(n_training),
            seed=int(training_seed),
            sample_obj=False,
        )
        evaluation_batch = sample_parametric_instances(
            problem_family,
            n_instances=int(n_evaluation),
            seed=int(evaluation_seed),
            sample_obj=False,
        )

    training_batch = require_problem_instance_batch(
        problem_family,
        training_batch,
        consumer="parametric predictor training",
    )
    evaluation_batch = require_problem_instance_batch(
        problem_family,
        evaluation_batch,
        consumer="parametric benchmark evaluation",
    )
    split_provenance = require_disjoint_instance_batches(training_batch, evaluation_batch)
    split_provenance.update(
        {
            "training_seed": int(training_seed),
            "evaluation_seed": int(evaluation_seed),
        }
    )
    return training_batch, evaluation_batch, split_provenance


def sample_parametric_instances(
    problem_family: ParametricProblemBase,
    *,
    n_instances,
    seed=2025,
    sample_obj=False,
) -> ProblemInstanceBatch:
    """Sample a typed instance batch from an explicit parametric family."""

    problem_family = require_parametric_problem_family(
        problem_family,
        caller="sample_parametric_instances",
    )
    sampling_kwargs = {
        "n_instances": int(n_instances),
        "seed": int(seed),
        "sample_obj": bool(sample_obj),
    }
    runtime_device = getattr(problem_family, "device", None)
    runtime_dtype = getattr(problem_family, "dtype", None)
    if runtime_device is not None:
        sampling_kwargs["device"] = runtime_device
    if runtime_dtype is not None:
        sampling_kwargs["dtype"] = runtime_dtype
    instance_batch = sample_problem_instance_batch(
        problem_family,
        **sampling_kwargs,
    )
    return _require_instance_batch(instance_batch, caller="sample_parametric_instances")


def run_prediction_refinement_route(
    *,
    problem_family: ParametricProblemBase,
    instance_batch: ProblemInstanceBatch,
    predictor,
    refiner,
    tol,
    objective_batch=None,
    reference_y=None,
    include_predictions=True,
    raw_predictions=None,
):
    """Evaluate a predictor/refiner pair on a parametric instance batch."""

    problem_family = require_parametric_problem_family(
        problem_family,
        caller="run_prediction_refinement_route",
    )
    instance_batch = _require_instance_batch(
        instance_batch,
        caller="run_prediction_refinement_route",
    )
    instance_batch = require_problem_instance_batch(
        problem_family,
        instance_batch,
        consumer="run_prediction_refinement_route",
    )
    runtime_device = getattr(problem_family, "device", None)
    if raw_predictions is None:
        predictor_start = synchronized_perf_counter(runtime_device)
        raw_predictions = predictor.predict(instance_batch.inputs)
        predictor_time = float(synchronized_perf_counter(runtime_device) - predictor_start)
    else:
        predictor_time = 0.0

    refiner_start = synchronized_perf_counter(runtime_device)
    refined_predictions = refiner.refine(problem_family, instance_batch.inputs, raw_predictions)
    refiner_time = float(synchronized_perf_counter(runtime_device) - refiner_start)

    metric_start = synchronized_perf_counter(runtime_device)
    summary = summarize_prediction_decisions(
        problem_family,
        instance_batch.inputs,
        raw_predictions,
        refined_predictions,
        predictor_name=predictor.name,
        refiner_name=refiner.name,
        tol=tol,
        include_predictions=include_predictions,
        objective_batch=instance_batch.objectives if objective_batch is None else objective_batch,
        reference_y=reference_y,
    )
    metric_time = float(synchronized_perf_counter(runtime_device) - metric_start)
    runtime = {
        "predictor_inference_time_sec": predictor_time,
        "refiner_time_sec": refiner_time,
        "metric_evaluation_time_sec": metric_time,
        "method_total_time_sec": predictor_time + refiner_time,
    }
    return summary, runtime


__all__ = [
    "require_parametric_problem_family",
    "run_prediction_refinement_route",
    "sample_disjoint_parametric_instance_batches",
    "sample_parametric_instances",
]

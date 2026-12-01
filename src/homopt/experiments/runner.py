"""Small orchestration helpers for experiment execution."""

from __future__ import annotations

from pathlib import Path

from homopt.utils import canonicalize_identity, synchronized_perf_counter
from .results import ExperimentResult, save_result


def _normalize_payload_dict(name, payload):
    allowed_top_level = {"name", "objective", "feasible", "artifacts", "metrics", "context"}
    unknown_keys = sorted(set(payload) - allowed_top_level)
    if unknown_keys:
        raise ValueError(f"Experiment payload has unknown top-level fields: {unknown_keys}. Put metrics under 'metrics'.")
    result_name = payload.get("name", name)
    artifacts = dict(payload.get("artifacts", {}))
    context = dict(payload.get("context", {}))

    if "metrics" in payload:
        nested_metrics = payload.get("metrics", {})
        if nested_metrics is None:
            nested_metrics = {}
        if not isinstance(nested_metrics, dict):
            raise TypeError("payload['metrics'] must be a dict when provided.")
    else:
        nested_metrics = {}

    metrics = dict(nested_metrics)
    return ExperimentResult(
        name=result_name,
        objective=payload.get("objective", None),
        feasible=payload.get("feasible", None),
        metrics=metrics,
        artifacts=artifacts,
        context=context,
    )


def _merge_context(payload_context, runtime_context):
    merged = dict(payload_context or {})
    for key, value in dict(runtime_context or {}).items():
        if key in merged and canonicalize_identity(merged[key]) != canonicalize_identity(value):
            raise ValueError(
                f"Experiment context conflict for {key!r}: "
                "the workload and entrypoint reported different values."
            )
        merged[key] = value
    return merged


def run_and_record(name, run_fn, output_dir, config=None, context=None, config_builder=None):
    if config is not None and config_builder is not None:
        raise ValueError("Pass either config or config_builder to run_and_record, not both.")
    runtime_context = dict(context or {})
    runtime_device = runtime_context.get(
        "effective_device",
        runtime_context.get("device"),
    )
    start = synchronized_perf_counter(runtime_device)
    payload = run_fn()
    elapsed = synchronized_perf_counter(runtime_device) - start

    if isinstance(payload, ExperimentResult):
        result = payload
    elif isinstance(payload, dict):
        result = _normalize_payload_dict(name=name, payload=dict(payload))
    else:
        raise TypeError('run_fn must return ExperimentResult or dict')

    result.context = _merge_context(result.context, context)
    if "elapsed_sec" in result.metrics:
        raise ValueError(
            "Experiment metric 'elapsed_sec' is reserved for run_and_record wall-clock timing."
        )
    result.metrics['elapsed_sec'] = elapsed
    resolved_config = config_builder(result) if config_builder is not None else config
    save_result(result, Path(output_dir), config=resolved_config)
    return result

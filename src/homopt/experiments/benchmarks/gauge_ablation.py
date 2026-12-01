"""Shared execution mechanics for fixed-instance gauge ablations.

This module deliberately owns only reproducible sweep mechanics: case
construction, isolated case outputs, and the common result schema.
Problem-family and optimizer semantics remain in the thin Hom-PGD and Hom-ALM
wrappers that supply ``run_case``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from homopt.experiments.common.config import deep_merged
from homopt.experiments.common.naming import sanitize_label
from homopt.records.artifacts import build_benchmark_payload, save_table_artifacts


STANDARD_RESULT_FIELDS = (
    "final_objective",
    "objective_gap",
    "final_full_violation",
    "final_equality_violation",
    "final_inequality_violation",
    "total_wall_time",
    "total_iter_time",
    "outer_iterations",
    "total_inner_steps",
    "mean_inner_step_time",
    "feasible",
    "case_output_dir",
)

CENTER_FIELDS = (
    "case",
    "algorithm",
    "center_option",
    "hom_origin_constraints",
    "hom_origin_ip_mode",
    "hom_origin_ip_eps",
    "smooth",
    "smooth_scope",
    "smooth_tie_tol",
    "smooth_temperature",
    "reference_origin_method",
    "reference_origin_equality_violation",
    *STANDARD_RESULT_FIELDS,
)

SMOOTHING_FIELDS = (
    "case",
    "algorithm",
    "smooth_option",
    "hom_origin_constraints",
    "hom_origin_ip_mode",
    "hom_origin_ip_eps",
    "smooth",
    "smooth_scope",
    "smooth_tie_tol",
    "smooth_temperature",
    "reference_origin_method",
    "reference_origin_equality_violation",
    *STANDARD_RESULT_FIELDS,
)

BISECTION_FIELDS = (
    "case",
    "algorithm",
    "bisection_epsilon",
    "optimizer_convergence_threshold",
    "reported_bisection_epsilon",
    "bisection_calls",
    "membership_queries",
    "bisection_iterations",
    "bisection_time",
    "bisection_time_fraction",
    "planned_inner_iterations",
    *STANDARD_RESULT_FIELDS,
)

_CENTER_CONFIG_KEYS = {
    "hom_origin",
    "hom_origin_constraints",
    "hom_origin_ip_eps",
    "hom_origin_ip_mode",
}

_MAPPING_CONFIG_KEYS = {
    "general_bisection_epsilon",
    "general_bisection_max_iterations",
    "hom_map_smooth_scope",
    "hom_map_smooth_temperature",
    "hom_map_smooth_tie_tol",
    "hom_p_norm",
    "smooth",
}


@dataclass(frozen=True)
class GaugeAblationCase:
    """One explicitly configured gauge-ablation case.

    ``overrides`` contains only result-affecting benchmark parameters.  The
    separate ``factors`` mapping is persisted in the summary table, so a case
    label never becomes the sole representation of the experimental setting.
    """

    label: str
    overrides: Mapping[str, Any]
    factors: Mapping[str, Any]


def require_single_algorithm(
    base_params: Mapping[str, Any],
    *,
    benchmark: str,
    supported_algorithms: set[str],
    default_algorithm: str,
) -> str:
    """Validate the semantic algorithm contract of a single-method ablation."""

    algorithms = list(base_params.get("algorithms", [default_algorithm]))
    if len(algorithms) != 1 or algorithms[0] not in supported_algorithms:
        supported = sorted(supported_algorithms)
        raise ValueError(
            f"{benchmark} requires exactly one supported Hom algorithm from {supported!r}; "
            f"got algorithms={algorithms!r}."
        )
    return algorithms[0]


def _normalize_labeled_options(
    options: Sequence[Mapping[str, Any]] | None,
    *,
    option_name: str,
    allowed_keys: set[str],
) -> list[tuple[str, dict[str, Any]]]:
    """Validate labelled factor options and return their parameter overrides."""

    normalized: list[tuple[str, dict[str, Any]]] = []
    for index, raw_option in enumerate(list(options or [])):
        if not isinstance(raw_option, Mapping):
            raise TypeError(f"{option_name}[{index}] must be a mapping.")
        option = dict(raw_option)
        label = option.pop("label", None)
        if not label:
            raise ValueError(f"{option_name}[{index}] requires a nonempty 'label'.")
        unexpected = sorted(set(option) - set(allowed_keys))
        if unexpected:
            raise ValueError(f"Unsupported {option_name}[{index}] keys: {unexpected}.")
        normalized.append((sanitize_label(label), option))
    if not normalized:
        raise ValueError(f"{option_name} must contain at least one option.")
    labels = [label for label, _ in normalized]
    if len(set(labels)) != len(labels):
        raise ValueError(f"{option_name} labels must be unique after normalization: {labels!r}.")
    return normalized


def _normalize_fixed_config(
    config: Mapping[str, Any],
    *,
    config_name: str,
    allowed_keys: set[str],
) -> dict[str, Any]:
    """Validate one fixed factor without inventing an option label."""

    if not isinstance(config, Mapping):
        raise TypeError(f"{config_name} must be a mapping.")
    normalized = dict(config)
    if not normalized:
        raise ValueError(f"{config_name} must contain at least one result-affecting parameter.")
    unexpected = sorted(set(normalized) - set(allowed_keys))
    if unexpected:
        raise ValueError(f"Unsupported {config_name} keys: {unexpected}.")
    return normalized


def positive_scalar_cases(
    values: Sequence[float] | None,
    *,
    factor_name: str,
    case_label_prefix: str,
    override_builder: Callable[[float], Mapping[str, Any]],
) -> list[GaugeAblationCase]:
    """Create one case per positive, unique numeric gauge-control value."""

    normalized = [float(value) for value in list(values or [])]
    if not normalized or any(value <= 0.0 for value in normalized):
        raise ValueError(f"{factor_name} must contain one or more positive values.")
    if len(set(normalized)) != len(normalized):
        raise ValueError(f"{factor_name} must not repeat values.")
    return [
        GaugeAblationCase(
            label=sanitize_label(f"{case_label_prefix}_{value:.0e}"),
            overrides=dict(override_builder(value)),
            factors={factor_name: value},
        )
        for value in normalized
    ]


def metric_row(payload: Mapping[str, Any], *, algorithm: str) -> dict[str, Any]:
    """Extract the shared solver-quality fields from a benchmark payload."""

    metrics = dict(payload.get("metrics") or {})
    summary = dict(metrics.get("results", {}).get(algorithm) or {})
    return {
        "final_objective": metrics.get("final_objective", summary.get("final_objective")),
        "objective_gap": summary.get("objective_gap"),
        "final_full_violation": metrics.get("final_full_violation", summary.get("final_full_violation")),
        "final_equality_violation": metrics.get("final_equality_violation", summary.get("final_equality_violation")),
        "final_inequality_violation": metrics.get(
            "final_inequality_violation", summary.get("final_inequality_violation")
        ),
        "total_wall_time": summary.get("total_wall_time"),
        "total_iter_time": summary.get("total_iter_time"),
        "outer_iterations": summary.get("iterations"),
        "total_inner_steps": summary.get("total_inner_steps"),
        "mean_inner_step_time": summary.get("mean_inner_step_time"),
        "feasible": bool(payload.get("feasible", metrics.get("feasible", False))),
        "summary": summary,
        "metrics": metrics,
    }


def bisection_measurements(
    metric: Mapping[str, Any],
    *,
    algorithm: str,
) -> dict[str, Any]:
    """Return method-owned mapping-query and timing measures.

    A bisection sweep changes the selected algorithm's map.  Its reported
    tolerance must therefore come from the persisted, per-algorithm mapping
    provenance—not from a legacy benchmark-wide ``mapping`` field.
    """

    summary = dict(metric.get("summary") or {})
    metrics = dict(metric.get("metrics") or {})
    mapping_configs = metrics.get("mapping_configs")
    if not isinstance(mapping_configs, Mapping):
        raise ValueError("Bisection ablation result is missing canonical mapping_configs provenance.")
    mapping_config = mapping_configs.get(algorithm)
    if not isinstance(mapping_config, Mapping):
        raise ValueError(
            f"Bisection ablation result is missing mapping provenance for algorithm {algorithm!r}."
        )
    total_wall_time = metric.get("total_wall_time")
    bisection_time = summary.get("hom_map_general_bisection_time")
    return {
        "reported_bisection_epsilon": mapping_config.get("general_bisection_epsilon"),
        "bisection_calls": summary.get("hom_map_general_bisection_calls"),
        "membership_queries": summary.get("hom_map_general_bisection_membership_queries"),
        "bisection_iterations": summary.get("hom_map_general_bisection_iterations"),
        "bisection_time": bisection_time,
        "bisection_time_fraction": (
            None
            if bisection_time is None or total_wall_time in {None, 0.0}
            else float(bisection_time) / float(total_wall_time)
        ),
    }


def _case_output_dir(output_dir: str | Path | None, case_group: str, label: str) -> Path | None:
    if output_dir is None:
        return None
    return Path(output_dir).joinpath("cases", case_group, label)


def with_shared_convex_reference_cache(
    base_params: Mapping[str, Any],
    output_dir: str | Path | None,
) -> dict[str, Any]:
    """Give all cases of one convex instance the same reference cache."""

    params = dict(base_params)
    if output_dir is not None:
        params.setdefault(
            "reference_cache_path",
            str(Path(output_dir).joinpath("artifacts", "convex_reference_context_cache.npy")),
        )
    return params


def _best_case(rows: Sequence[Mapping[str, Any]]) -> Mapping[str, Any] | None:
    if not rows:
        return None

    def rank(row: Mapping[str, Any]):
        gap = row.get("objective_gap")
        violation = row.get("final_full_violation")
        return (
            0 if bool(row.get("feasible")) else 1,
            float("inf") if gap is None else float(gap),
            float("inf") if violation is None else float(violation),
        )

    return min(rows, key=rank)


def _progress_scalar(value: Any) -> str:
    """Format one optional scalar for a compact, flush-safe case status line."""

    if value is None:
        return "-"
    try:
        return f"{float(value):.4g}"
    except (TypeError, ValueError):
        return str(value)


def run_gauge_ablation(
    *,
    ablation: str,
    summary_name: str | None = None,
    algorithm: str,
    output_dir: str | Path | None,
    case_group: str,
    cases: Sequence[GaugeAblationCase],
    run_case: Callable[[GaugeAblationCase, Path | None], tuple[Mapping[str, Any], Mapping[str, Any]]],
    build_case_row: Callable[[GaugeAblationCase, Mapping[str, Any], Mapping[str, Any]], Mapping[str, Any]],
    fieldnames: Sequence[str],
) -> Any:
    """Run semantic benchmark cases and persist a common ablation summary.

    ``run_case`` owns benchmark construction and returns ``(payload,
    context)``.  ``context`` is the effective parameter mapping used by the
    semantic wrapper; it is passed to ``build_case_row`` for auditable factor
    reporting.  This keeps the framework free of fixed/parametric or
    Hom-PGD/Hom-ALM control-flow assumptions.
    """

    if not cases:
        raise ValueError("Gauge ablation requires at least one case.")
    required_fields = {"case", "algorithm", *STANDARD_RESULT_FIELDS}
    missing = required_fields - set(fieldnames)
    if missing:
        raise ValueError(f"Ablation summary fieldnames omit required fields: {sorted(missing)!r}.")

    rows: list[dict[str, Any]] = []
    total_cases = len(cases)
    for case_index, case in enumerate(cases, start=1):
        case_dir = _case_output_dir(output_dir, case_group, case.label)
        print(
            f"[{ablation} {case_index}/{total_cases}] case={case.label} algorithm={algorithm}: start",
            flush=True,
        )
        payload, context = run_case(case, case_dir)
        metric = metric_row(payload, algorithm=algorithm)
        specific = dict(build_case_row(case, metric, context))
        overlap = ({"case", "algorithm", *case.factors, *STANDARD_RESULT_FIELDS} & set(specific))
        if overlap:
            raise ValueError(f"Ablation case row duplicates framework-managed fields: {sorted(overlap)!r}.")
        row = {
            "case": case.label,
            "algorithm": algorithm,
            **case.factors,
            **specific,
            **{key: value for key, value in metric.items() if key not in {"summary", "metrics"}},
            "case_output_dir": None if case_dir is None else str(case_dir),
        }
        rows.append(row)
        print(
            f"[{ablation} {case_index}/{total_cases}] case={case.label}: done "
            f"obj={_progress_scalar(row.get('final_objective'))} "
            f"eq_vio={_progress_scalar(row.get('final_equality_violation'))} "
            f"ineq_vio={_progress_scalar(row.get('final_inequality_violation'))} "
            f"feasible={bool(row.get('feasible'))} "
            f"wall={_progress_scalar(row.get('total_wall_time'))}s",
            flush=True,
        )

    artifacts, _, _, _ = save_table_artifacts(
        output_dir,
        base_name=summary_name or ablation,
        rows=rows,
        fieldnames=fieldnames,
    )
    best = _best_case(rows)
    return build_benchmark_payload(
        objective=None if best is None else best.get("final_objective"),
        feasible=all(bool(row["feasible"]) for row in rows),
        artifacts=artifacts,
        ablation=ablation,
        rows=rows,
        best_case=best,
    )


def _center_smoothing_metadata(
    metric: Mapping[str, Any],
    case_params: Mapping[str, Any],
    *,
    algorithm: str,
) -> dict[str, Any]:
    """Record the effective center and map parameters for either one-factor sweep."""

    mapping = dict((case_params.get("mapping_config") or {}).get(algorithm) or {})
    if not mapping:
        raise ValueError(
            f"Gauge ablation for {algorithm} requires mapping_config[{algorithm!r}]."
        )
    metrics = dict(metric.get("metrics") or {})
    return {
        "hom_origin_constraints": case_params.get("hom_origin_constraints"),
        "hom_origin_ip_mode": case_params.get("hom_origin_ip_mode"),
        "hom_origin_ip_eps": case_params.get("hom_origin_ip_eps"),
        "smooth": bool(mapping.get("smooth", False)),
        "smooth_scope": mapping.get("hom_map_smooth_scope", "all"),
        "smooth_tie_tol": mapping.get("hom_map_smooth_tie_tol"),
        "smooth_temperature": mapping.get("hom_map_smooth_temperature"),
        "reference_origin_method": metrics.get("reference_origin_method"),
        "reference_origin_equality_violation": metrics.get("reference_origin_equality_violation"),
    }


def _run_single_factor_ablation(
    *,
    ablation: str,
    summary_name: str,
    algorithm: str,
    base_params: Mapping[str, Any],
    factor_name: str,
    factor_prefix: str,
    factor_options: Sequence[tuple[str, Mapping[str, Any]]],
    fixed_overrides: Mapping[str, Any],
    output_dir: str | Path | None,
    run_benchmark: Callable[..., Mapping[str, Any]],
    case_group: str,
    fieldnames: Sequence[str],
    build_specific_row: Callable[[GaugeAblationCase, Mapping[str, Any], Mapping[str, Any]], Mapping[str, Any]],
) -> Any:
    """Run one explicit ablation factor while holding all others fixed."""

    cases = [
        GaugeAblationCase(
            label=f"{factor_prefix}_{option_label}",
            overrides=dict(option_overrides),
            factors={factor_name: option_label},
        )
        for option_label, option_overrides in factor_options
    ]
    def run_case(case: GaugeAblationCase, case_dir: Path | None):
        case_params = deep_merged(
            deep_merged(base_params, fixed_overrides),
            case.overrides,
        )
        case_params = deep_merged(
            case_params,
            {"scale_label": case.label},
        )
        return run_benchmark(output_dir=case_dir, **case_params), case_params

    return run_gauge_ablation(
        ablation=ablation,
        summary_name=summary_name,
        algorithm=algorithm,
        output_dir=output_dir,
        case_group=case_group,
        cases=cases,
        run_case=run_case,
        build_case_row=build_specific_row,
        fieldnames=fieldnames,
    )


def run_center_ablation(
    *,
    ablation: str,
    summary_name: str,
    algorithm: str,
    base_params: Mapping[str, Any],
    center_options: Sequence[Mapping[str, Any]] | None,
    fixed_mapping: Mapping[str, Any],
    output_dir: str | Path | None,
    run_benchmark: Callable[..., Mapping[str, Any]],
) -> Any:
    """Sweep gauge centers while holding one explicit map configuration fixed."""

    centers = _normalize_labeled_options(
        center_options,
        option_name="center_options",
        allowed_keys=_CENTER_CONFIG_KEYS,
    )
    normalized_fixed_mapping = _normalize_fixed_config(
        fixed_mapping,
        config_name="fixed_mapping",
        allowed_keys=_MAPPING_CONFIG_KEYS,
    )
    return _run_single_factor_ablation(
        ablation=ablation,
        summary_name=summary_name,
        algorithm=algorithm,
        base_params=base_params,
        factor_name="center_option",
        factor_prefix="center",
        factor_options=centers,
        fixed_overrides={"mapping_config": {algorithm: normalized_fixed_mapping}},
        output_dir=output_dir,
        run_benchmark=run_benchmark,
        case_group="center",
        fieldnames=CENTER_FIELDS,
        build_specific_row=lambda case, metric, case_params: _center_smoothing_metadata(
            metric,
            case_params,
            algorithm=algorithm,
        ),
    )


def run_smoothing_ablation(
    *,
    ablation: str,
    summary_name: str,
    algorithm: str,
    base_params: Mapping[str, Any],
    fixed_center: Mapping[str, Any],
    smooth_options: Sequence[Mapping[str, Any]] | None,
    output_dir: str | Path | None,
    run_benchmark: Callable[..., Mapping[str, Any]],
) -> Any:
    """Sweep map smoothing while holding one explicit gauge center fixed."""

    smoothing = _normalize_labeled_options(
        smooth_options,
        option_name="smooth_options",
        allowed_keys=_MAPPING_CONFIG_KEYS,
    )
    normalized_fixed_center = _normalize_fixed_config(
        fixed_center,
        config_name="fixed_center",
        allowed_keys=_CENTER_CONFIG_KEYS,
    )
    return _run_single_factor_ablation(
        ablation=ablation,
        summary_name=summary_name,
        algorithm=algorithm,
        base_params=base_params,
        factor_name="smooth_option",
        factor_prefix="map",
        factor_options=[
            (label, {"mapping_config": {algorithm: override}})
            for label, override in smoothing
        ],
        fixed_overrides=normalized_fixed_center,
        output_dir=output_dir,
        run_benchmark=run_benchmark,
        case_group="smoothing",
        fieldnames=SMOOTHING_FIELDS,
        build_specific_row=lambda case, metric, case_params: _center_smoothing_metadata(
            metric,
            case_params,
            algorithm=algorithm,
        ),
    )


def run_bisection_ablation(
    *,
    ablation: str,
    summary_name: str,
    algorithm: str,
    base_params: Mapping[str, Any],
    bisection_tolerances: Sequence[float] | None,
    output_dir: str | Path | None,
    run_benchmark: Callable[..., Mapping[str, Any]],
) -> Any:
    """Run a bisection-accuracy sweep while preserving optimizer stopping."""

    bisection_override = lambda tolerance: {
        "mapping_config": {
            algorithm: {"general_bisection_epsilon": tolerance},
        }
    }
    cases = positive_scalar_cases(
        bisection_tolerances,
        factor_name="bisection_epsilon",
        case_label_prefix="eps",
        override_builder=bisection_override,
    )

    def run_case(case: GaugeAblationCase, case_dir: Path | None):
        case_params = deep_merged(base_params, case.overrides)
        return run_benchmark(output_dir=case_dir, **case_params), case_params

    def build_case_row(case, metric, case_params):
        del case
        active_config = dict(metric["metrics"].get("algorithm_configs", {}).get(algorithm) or {})
        effective_algorithm_config = dict(active_config.get("optimizer") or active_config)
        return {
            "optimizer_convergence_threshold": case_params.get("common_config", {}).get("convergence_threshold"),
            **bisection_measurements(metric, algorithm=algorithm),
            "planned_inner_iterations": effective_algorithm_config.get(
                "inner_iterations",
                case_params.get("inner_iterations", case_params.get("inner_solver_common", {}).get("inner_iterations")),
            ),
        }

    return run_gauge_ablation(
        ablation=ablation,
        summary_name=summary_name,
        algorithm=algorithm,
        output_dir=output_dir,
        case_group="bisection",
        cases=cases,
        run_case=run_case,
        build_case_row=build_case_row,
        fieldnames=BISECTION_FIELDS,
    )


__all__ = [
    "GaugeAblationCase",
    "BISECTION_FIELDS",
    "CENTER_FIELDS",
    "SMOOTHING_FIELDS",
    "STANDARD_RESULT_FIELDS",
    "bisection_measurements",
    "metric_row",
    "positive_scalar_cases",
    "require_single_algorithm",
    "run_bisection_ablation",
    "run_center_ablation",
    "run_gauge_ablation",
    "run_smoothing_ablation",
    "with_shared_convex_reference_cache",
]

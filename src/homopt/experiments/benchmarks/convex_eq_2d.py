"""2D convex-equality Hom-ALM visualization benchmark."""

from __future__ import annotations

import numpy as np

from homopt.records.artifacts import load_incremental_comparison_artifacts
from homopt.experiments.common.runtime import resolve_runtime
from homopt.experiments.benchmarks.convex import convex_algorithm_comparison
from homopt.experiments.common.convex_reference import (
    build_convex_hom_map_from_config,
    build_convex_problem,
    build_convex_problem_config,
)
from homopt.viz import save_convex_2d_visualizations


CONVEX_EQ_2D_ALGORITHMS = ["ALM", "Hom-ALM"]

TOY_LINEAR_A = np.asarray(
    [
        [1.0, 0.0],
        [-1.0, 0.0],
        [0.0, 1.0],
        [0.0, -1.0],
        [1.0, 1.0],
        [-1.0, -1.0],
        [2.0, -1.0],
        [-1.0, 2.0],
        [1.0, -2.0],
        [0.5, 1.0],
    ],
    dtype=float,
)
TOY_LINEAR_B = np.asarray([1.5, 0.8, 1.2, 0.6, 1.8, 1.0, 2.2, 1.5, 1.8, 1.3], dtype=float)
TOY_QUAD_Q_RAW = np.asarray([[0.3, 0.1], [0.2, 2.0]], dtype=float)
TOY_QUAD_Q = 0.5 * (TOY_QUAD_Q_RAW + TOY_QUAD_Q_RAW.T)
TOY_QUAD_P = np.asarray([-0.1, -0.2], dtype=float)
TOY_OBJECTIVE_Q = np.asarray([[1.0, 0.35], [0.35, 1.0]], dtype=float)
TOY_OBJECTIVE_CENTER = np.asarray([1.2, -0.2], dtype=float)
TOY_EQUALITY_A = np.asarray([[1.0, 1.0]], dtype=float)
TOY_EQUALITY_B = np.asarray([1.0], dtype=float)
EXPECTED_BOUNDARY_OPTIMUM = np.asarray([16.0 / 15.0, -1.0 / 15.0], dtype=float)
TOY_QUAD_B = np.asarray([0.2], dtype=float)

TOY_PROBLEM_OVERRIDES = {
    "Q": TOY_OBJECTIVE_Q,
    "p": -TOY_OBJECTIVE_CENTER @ TOY_OBJECTIVE_Q,
    "A": TOY_LINEAR_A,
    "b": TOY_LINEAR_B,
    "A_eq": TOY_EQUALITY_A,
    "b_eq": TOY_EQUALITY_B,
    "Qq": TOY_QUAD_Q.reshape(1, 2, 2),
    "pq": TOY_QUAD_P.reshape(1, 2),
    "bq": TOY_QUAD_B,
    "G": None,
    "h": None,
    "C": None,
    "d": None,
    "L": np.asarray([-2.0, -2.0], dtype=float),
    "U": np.asarray([2.0, 2.0], dtype=float),
}


def _build_problem(params):
    runtime_device, runtime_dtype = resolve_runtime(
        params.get("device"),
        params.get("dtype"),
        default_device="cpu",
    )
    config = build_convex_problem_config(
        seed=params["seed"],
        n_var=params["n_var"],
        n_linear_cons=params["n_linear_cons"],
        n_soc_cons=params["n_soc_cons"],
        n_qua_cons=params["n_qua_cons"],
        n_lin_eq=params["n_lin_eq"],
        obj=params["obj"],
        x_lower=params["x_lower"],
        x_upper=params["x_upper"],
        margin_scale=params["margin_scale"],
        anchor_interior_ratio=params["anchor_interior_ratio"],
        quad_diag_lower=params["quad_diag_lower"],
        quad_diag_upper=params["quad_diag_upper"],
        low_rank_quad_ridge=params["low_rank_quad_ridge"],
        explicit_config=params["problem_config"],
    )
    return build_convex_problem(
        config=config,
        runtime_device=runtime_device,
        runtime_dtype=runtime_dtype,
        problem_type=params["problem_type"],
    )


def _method_mapping_from_manifest(manifest, algorithm):
    if not isinstance(manifest, dict):
        return {}
    entry = dict((manifest.get("algorithm_configs") or {}).get(algorithm) or {})
    effective_config = dict(entry.get("effective_config") or {})
    mapping = effective_config.get("mapping")
    return dict(mapping) if isinstance(mapping, dict) else {}


def _build_hom_map(problem, *, x_origin, mapping_config, device=None, dtype=None):
    runtime_device, runtime_dtype = resolve_runtime(
        device,
        dtype,
        default_device="cpu",
    )
    return build_convex_hom_map_from_config(
        problem,
        runtime_device=runtime_device,
        runtime_dtype=runtime_dtype,
        x_origin=np.asarray(x_origin, dtype=float),
        mapping_config=mapping_config,
    )


def _load_comparison_state(output_dir):
    records, _, _, manifest = load_incremental_comparison_artifacts(
        output_dir,
        algorithms=CONVEX_EQ_2D_ALGORITHMS,
    )
    return records, manifest


def convex_eq_2d_benchmark(output_dir=None, **params):
    if output_dir is None:
        raise ValueError("convex_eq_2d_benchmark requires output_dir to load its active records.")
    benchmark_params = dict(params)
    show_constraint_notation = bool(benchmark_params.pop("show_constraint_notation"))
    payload = convex_algorithm_comparison(output_dir=output_dir, **benchmark_params)
    problem = _build_problem(params)
    records, manifest = _load_comparison_state(output_dir)
    visualization_payload = dict(payload["metrics"])
    reference_origin = visualization_payload.get("reference_origin")
    if reference_origin is None:
        raise RuntimeError("ConvexEq 2D visualization requires the recorded reference origin.")
    mapping_config = _method_mapping_from_manifest(manifest, "Hom-ALM")
    if not mapping_config:
        raise RuntimeError("Active Hom-ALM record is missing method-owned mapping provenance.")
    hom_map = _build_hom_map(
        problem,
        x_origin=reference_origin,
        mapping_config=mapping_config,
        device=params.get("device"),
        dtype=params.get("dtype"),
    )
    viz_artifacts = save_convex_2d_visualizations(
        problem=problem,
        records=records,
        algorithms=CONVEX_EQ_2D_ALGORITHMS,
        output_dir=output_dir,
        hom_map=hom_map,
        payload=visualization_payload,
        prefix="hal_2d",
        include_individual=True,
        show_constraint_notation=show_constraint_notation,
        violation_y_min=float(params["common_config"]["convergence_threshold"]),
    )
    payload["artifacts"] = {**payload.get("artifacts", {}), **viz_artifacts}
    payload.setdefault("metrics", {})["visualization_artifacts"] = sorted(viz_artifacts)
    return payload


__all__ = [
    "CONVEX_EQ_2D_ALGORITHMS",
    "EXPECTED_BOUNDARY_OPTIMUM",
    "TOY_PROBLEM_OVERRIDES",
    "convex_eq_2d_benchmark",
]

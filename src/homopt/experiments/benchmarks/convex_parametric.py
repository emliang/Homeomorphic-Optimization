"""Convex-parametric predictor plus post-processing benchmarks."""

from __future__ import annotations

from homopt.experiments.common.convex_parametric_reference import (
    solve_convex_parametric_reference_batch,
    solve_convex_parametric_training_targets,
)
from homopt.experiments.common.parametric_learning import ParametricLearningSpec, run_parametric_learning_benchmark
from homopt.learning import (
    DiffProjectionRefiner,
    IdentityRefiner,
    normalize_diff_projection_config,
)
from homopt.problems import ParametricConvexQCQP, ParametricQP, ParametricSDP, ParametricSOCP


CONVEX_PARAMETRIC_LEARNING_BASELINES = (
    "predict_only",
    "predict_diff_projection",
)


def _build_convex_parametric_problem(
    *,
    problem_type,
    seed,
    n_var=None,
    n_eq,
    n_ineq=None,
    matrix_dim=None,
    problem_config,
    device,
    dtype,
):
    config = dict(problem_config or {})
    problem_type = str(problem_type).strip().lower()
    allowed = {"y_lower", "y_upper", "input_lower", "input_upper"}
    if problem_type == "socp":
        allowed.add("cone_dim")
    unexpected = sorted(set(config) - allowed)
    if unexpected:
        raise ValueError(
            f"Unsupported {problem_type} problem_config keys: {unexpected}. "
            "Dimensions, seed, device, and dtype are owned by top-level benchmark parameters."
        )
    common = {
        "n_eq": int(n_eq),
        "seed": int(seed),
        "device": device,
        "dtype": dtype,
    }
    if problem_type == "qp":
        if n_var is None or n_ineq is None:
            raise ValueError("QP construction requires n_var and n_ineq.")
        return ParametricQP(n_var=int(n_var), n_ineq=int(n_ineq), **common, **config)
    if problem_type in {"qcqp", "convex_qcqp"}:
        if n_var is None or n_ineq is None:
            raise ValueError("Convex-QCQP construction requires n_var and n_ineq.")
        return ParametricConvexQCQP(n_var=int(n_var), n_ineq=int(n_ineq), **common, **config)
    if problem_type == "socp":
        if n_var is None or n_ineq is None:
            raise ValueError("SOCP construction requires n_var and n_ineq.")
        return ParametricSOCP(n_var=int(n_var), n_ineq=int(n_ineq), **common, **config)
    if problem_type == "sdp":
        if matrix_dim is None:
            raise ValueError("SDP construction requires matrix_dim.")
        return ParametricSDP(matrix_dim=int(matrix_dim), **common, **config)
    raise ValueError(f"Unsupported convex-parametric problem_type: {problem_type}")


def _convex_parametric_metadata(
    problem,
    *,
    seed,
    problem_type,
    n_eq,
    n_var=None,
    n_ineq=None,
    matrix_dim=None,
    **kwargs,
):
    del kwargs
    return {
        "problem_family": "convex_parametric",
        "problem_type": str(problem_type),
        "n_var": int(problem.nvar),
        "n_eq": int(problem.n_eq),
        "n_ineq": int(getattr(problem, "n_ineq", 0)),
        "matrix_dim": getattr(problem, "matrix_dim", None),
        "seed": int(problem.seed),
    }


def _make_convex_parametric_refiner(baseline, refiner_config):
    if baseline == "predict_only":
        return IdentityRefiner()
    if baseline == "predict_diff_projection":
        return DiffProjectionRefiner(
            steps=refiner_config["proj_max_steps"],
            lr=refiner_config["corr_lr"],
            momentum=refiner_config["corr_momentum"],
            tol=refiner_config["proj_eps"],
        )
    raise ValueError(f"Unsupported convex-parametric baseline: {baseline}")


def _normalize_convex_parametric_refiner_config(baseline, config):
    if baseline != "predict_diff_projection":
        raise ValueError(f"Baseline {baseline!r} has no configurable convex-parametric refiner.")
    return normalize_diff_projection_config(
        config,
        default_steps=30,
        default_lr=1e-3,
        default_momentum=0.5,
        default_tol=1e-8,
    )


CONVEX_PARAMETRIC_LEARNING_SPEC = ParametricLearningSpec(
    family="convex-parametric",
    artifact_prefix="convex_parametric_learning",
    supported_baselines=CONVEX_PARAMETRIC_LEARNING_BASELINES,
    build_problem=_build_convex_parametric_problem,
    make_refiner=_make_convex_parametric_refiner,
    metadata=_convex_parametric_metadata,
    configurable_refiners=("predict_diff_projection",),
    normalize_refiner_config=_normalize_convex_parametric_refiner_config,
    reference_provider=solve_convex_parametric_reference_batch,
    solver_target_provider=solve_convex_parametric_training_targets,
)


def convex_parametric_learning_benchmark(
    seed=2026,
    evaluation_seed=None,
    problem_type="qp",
    n_var=None,
    n_eq=2,
    n_ineq=None,
    matrix_dim=None,
    n_samples=8,
    predictor_type="constant",
    prediction_value=0.0,
    baselines=None,
    problem_config=None,
    predictor_model_config=None,
    predictor_train_config=None,
    evaluation_config=None,
    reference_solver_config=None,
    refiner_configs=None,
    retrain=False,
    output_dir=None,
    device=None,
    dtype=None,
):
    """Run predictor/postprocess baselines for convex parametric problem families."""

    problem_type_key = str(problem_type).strip().lower()
    if problem_type_key == "sdp":
        if n_var is not None or n_ineq is not None:
            raise ValueError("SDP does not consume n_var or n_ineq; configure matrix_dim only.")
        resolved_dimensions = {"matrix_dim": 4 if matrix_dim is None else int(matrix_dim)}
    elif problem_type_key in {"qp", "qcqp", "convex_qcqp", "socp"}:
        if matrix_dim is not None:
            raise ValueError(f"{problem_type_key.upper()} does not consume matrix_dim.")
        resolved_dimensions = {
            "n_var": 10 if n_var is None else int(n_var),
            "n_ineq": 10 if n_ineq is None else int(n_ineq),
        }
    else:
        raise ValueError(f"Unsupported convex-parametric problem_type: {problem_type}")

    return run_parametric_learning_benchmark(
        spec=CONVEX_PARAMETRIC_LEARNING_SPEC,
        seed=seed,
        evaluation_seed=evaluation_seed,
        n_samples=n_samples,
        predictor_type=predictor_type,
        prediction_value=prediction_value,
        baselines=baselines,
        predictor_model_config=predictor_model_config,
        predictor_train_config=predictor_train_config,
        evaluation_config=evaluation_config,
        reference_solver_config=reference_solver_config,
        refiner_configs=refiner_configs,
        retrain=retrain,
        output_dir=output_dir,
        device=device,
        dtype=dtype,
        problem_kwargs={
            "problem_type": problem_type_key,
            "n_eq": n_eq,
            "problem_config": problem_config,
            **resolved_dimensions,
        },
    )


__all__ = [
    "CONVEX_PARAMETRIC_LEARNING_BASELINES",
    "CONVEX_PARAMETRIC_LEARNING_SPEC",
    "convex_parametric_learning_benchmark",
]

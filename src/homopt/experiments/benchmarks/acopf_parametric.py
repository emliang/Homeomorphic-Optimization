"""AC-OPF predictor plus post-processing benchmarks."""

from __future__ import annotations

from homopt.experiments.common.parametric_learning import ParametricLearningSpec, run_parametric_learning_benchmark
from homopt.learning import (
    DiffProjectionRefiner,
    IdentityRefiner,
    normalize_diff_projection_config,
)
from homopt.problems import ParametricACOPFProblem


ACOPF_PARAMETRIC_LEARNING_BASELINES = (
    "predict_only",
    "predict_diff_projection",
)


def _build_acopf_parametric_problem(
    *,
    seed,
    dataset_path=None,
    case=None,
    dataset_samples=None,
    load_std=None,
    pglib_case_name=None,
    pglib_data_dir=None,
    download_if_missing=None,
    branch_constraints=True,
    enforce_slack_angle=True,
    problem_config=None,
    device,
    dtype,
):
    config = dict(problem_config or {})
    allowed = {
        "prediction_space",
        "completion_config",
        "split_seed",
        "evaluation_holdout_size",
    }
    unexpected = sorted(set(config) - allowed)
    if unexpected:
        raise ValueError(
            "Unsupported AC-OPF problem_config keys: "
            f"{unexpected}. Dataset, seed, runtime, and constraint controls are top-level owned."
        )
    return ParametricACOPFProblem(
        dataset_path=dataset_path,
        case=None if case is None else int(case),
        dataset_samples=10000 if dataset_samples is None else int(dataset_samples),
        load_std=0.05 if load_std is None else float(load_std),
        pglib_case_name=pglib_case_name,
        pglib_data_dir=pglib_data_dir,
        download_if_missing=True if download_if_missing is None else bool(download_if_missing),
        seed=seed,
        branch_constraints=branch_constraints,
        enforce_slack_angle=enforce_slack_angle,
        device=device,
        dtype=dtype,
        **config,
    )


def _acopf_parametric_metadata(
    problem,
    *,
    seed,
    dataset_path=None,
    case=None,
    dataset_samples=None,
    load_std=None,
    pglib_case_name=None,
    pglib_data_dir=None,
    download_if_missing=None,
    branch_constraints=True,
    enforce_slack_angle=True,
    **kwargs,
):
    del kwargs
    dataset_backed = dataset_path is not None
    return {
        "problem_family": "acopf_parametric",
        "dataset_path": str(dataset_path) if dataset_path is not None else None,
        "resolved_dataset_path": str(getattr(problem, "dataset_path", "")) or None,
        "case_source": "dataset_path" if dataset_backed else "pglib-opf",
        "case": None if dataset_backed else int(case),
        "dataset_samples": int(problem.input_samples.shape[0]),
        "load_std": None if dataset_backed else float(load_std),
        "pglib_case_name": None if dataset_backed else pglib_case_name,
        "pglib_data_dir": None if dataset_backed or pglib_data_dir is None else str(pglib_data_dir),
        "download_if_missing": None if dataset_backed else bool(download_if_missing),
        "prediction_space": str(getattr(problem, "prediction_space", "full")),
        "split_seed": getattr(problem, "split_seed", None),
        "evaluation_holdout_size": getattr(problem, "evaluation_holdout_size", None),
        "n_var": int(problem.nvar),
        "partial_dim": int(getattr(problem, "partial_dim", problem.nvar)),
        "n_input": int(problem.xdim),
        "n_eq": int(problem.neq),
        "n_ineq": int(problem.nineq),
        "nb": int(problem.nb),
        "ng": int(problem.ng),
        "nl": int(problem.nl),
        "branch_constraints": bool(branch_constraints),
        "enforce_slack_angle": bool(enforce_slack_angle),
        "seed": int(seed),
    }


def _make_acopf_parametric_refiner(baseline, refiner_config):
    if baseline == "predict_only":
        return IdentityRefiner()
    if baseline == "predict_diff_projection":
        return DiffProjectionRefiner(
            steps=refiner_config["proj_max_steps"],
            lr=refiner_config["corr_lr"],
            momentum=refiner_config["corr_momentum"],
            tol=refiner_config["proj_eps"],
        )
    raise ValueError(f"Unsupported AC-OPF parametric baseline: {baseline}")


def _normalize_acopf_parametric_refiner_config(baseline, config):
    if baseline != "predict_diff_projection":
        raise ValueError(f"Baseline {baseline!r} has no configurable AC-OPF refiner.")
    return normalize_diff_projection_config(
        config,
        default_steps=30,
        default_lr=1e-4,
        default_momentum=0.5,
        default_tol=1e-6,
    )


ACOPF_PARAMETRIC_LEARNING_SPEC = ParametricLearningSpec(
    family="acopf-parametric",
    artifact_prefix="acopf_parametric_learning",
    supported_baselines=ACOPF_PARAMETRIC_LEARNING_BASELINES,
    build_problem=_build_acopf_parametric_problem,
    make_refiner=_make_acopf_parametric_refiner,
    metadata=_acopf_parametric_metadata,
    configurable_refiners=("predict_diff_projection",),
    normalize_refiner_config=_normalize_acopf_parametric_refiner_config,
)


def acopf_parametric_learning_benchmark(
    seed=2026,
    evaluation_seed=None,
    case=None,
    dataset_samples=None,
    dataset_path=None,
    load_std=None,
    pglib_case_name=None,
    pglib_data_dir=None,
    download_if_missing=None,
    n_samples=8,
    predictor_type="constant",
    prediction_value=0.0,
    baselines=None,
    problem_config=None,
    branch_constraints=True,
    enforce_slack_angle=True,
    predictor_model_config=None,
    predictor_train_config=None,
    evaluation_config=None,
    refiner_configs=None,
    retrain=False,
    output_dir=None,
    device=None,
    dtype=None,
):
    """Run predictor/postprocess baselines for dataset-backed AC-OPF."""

    if dataset_path is None:
        source_config = {
            "case": 57 if case is None else int(case),
            "dataset_samples": 10000 if dataset_samples is None else int(dataset_samples),
            "load_std": 0.05 if load_std is None else float(load_std),
            "pglib_case_name": pglib_case_name,
            "pglib_data_dir": pglib_data_dir,
            "download_if_missing": True if download_if_missing is None else bool(download_if_missing),
        }
    else:
        inactive = {
            "case": case,
            "dataset_samples": dataset_samples,
            "load_std": load_std,
            "pglib_case_name": pglib_case_name,
            "pglib_data_dir": pglib_data_dir,
            "download_if_missing": download_if_missing,
        }
        configured_inactive = sorted(key for key, value in inactive.items() if value is not None)
        if configured_inactive:
            raise ValueError(
                "dataset_path mode does not consume generated-case settings: "
                f"{configured_inactive}."
            )
        source_config = {"dataset_path": dataset_path}

    return run_parametric_learning_benchmark(
        spec=ACOPF_PARAMETRIC_LEARNING_SPEC,
        seed=seed,
        evaluation_seed=evaluation_seed,
        n_samples=n_samples,
        predictor_type=predictor_type,
        prediction_value=prediction_value,
        baselines=baselines,
        predictor_model_config=predictor_model_config,
        predictor_train_config=predictor_train_config,
        evaluation_config=evaluation_config,
        refiner_configs=refiner_configs,
        retrain=retrain,
        output_dir=output_dir,
        device=device,
        dtype=dtype,
        problem_kwargs={
            **source_config,
            "branch_constraints": branch_constraints,
            "enforce_slack_angle": enforce_slack_angle,
            "problem_config": problem_config,
        },
    )


__all__ = [
    "ACOPF_PARAMETRIC_LEARNING_BASELINES",
    "ACOPF_PARAMETRIC_LEARNING_SPEC",
    "acopf_parametric_learning_benchmark",
]

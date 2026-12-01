"""JCC benchmark method, solver, and INN adapter helpers."""

from __future__ import annotations

from pathlib import Path

import torch

from homopt.experiments.common.splits import verify_disjoint_instance_split
from homopt.records.artifacts import artifact_root
from homopt.experiments.common.runtime import as_builtin
from homopt.learning.training import prepare_learning_mapping
from homopt.optim import INNPGDOptimizer, execute_parametric_optimizer
from homopt.problems import ParametricProblemBase, require_parametric_family
from homopt.problems.instances import ProblemInstanceBatch
from homopt.solvers import JCCDCOPFCVaRSolver, JCCDCOPFRobustScenarioSolver, JCCDCOPFSolver, solve_exact_result

from .reports import build_jcc_solver_method_row, build_jcc_solver_record


def _print_jcc_solver_row(row):
    obj = "None" if row["objective"] is None else f"{row['objective']:.8f}"
    feas = "None" if row["feasibility_rate"] is None else f"{row['feasibility_rate']:.4f}"
    print(
        f"  {row['solver']:<14}"
        f"| status={row['status']:<18}"
        f"| time={row['runtime_sec']:>8.3f}s"
        f"| obj={obj:>14}"
        f"| feas={feas:>7}"
        f"| chance_ok={str(row['chance_satisfied']):<5}"
    )


def _resolve_enabled_baselines(enabled_baselines):
    supported = ("mixed_integer", "cvar", "scenario")
    enabled = enabled_baselines if enabled_baselines is not None else supported
    if isinstance(enabled, str):
        enabled = [enabled]
    enabled = [str(name).strip().lower() for name in enabled]
    invalid = [name for name in enabled if name not in supported]
    if invalid:
        raise ValueError(f"Unsupported baseline names: {invalid}. Supported: {list(supported)}")
    return [name for name in supported if name in enabled]


def _jcc_solver_baseline_specs(
    *,
    mixed_integer_config=None,
    cvar_config=None,
    scenario_config=None,
):
    return {
        "mixed_integer": {
            "solver_factory": JCCDCOPFSolver,
            "solver_config": dict(mixed_integer_config or {}),
        },
        "cvar": {
            "solver_factory": JCCDCOPFCVaRSolver,
            "solver_config": dict(cvar_config or {}),
        },
        "scenario": {
            "solver_factory": JCCDCOPFRobustScenarioSolver,
            "solver_config": dict(scenario_config or {}),
        },
    }


def _run_jcc_baseline_solver(problem, solver_name, *, solver_factory, solver_config=None):
    solver = solver_factory(problem, solver_config=dict(solver_config or {}))
    result = solve_exact_result(solver)
    extras = result.get("extras", {})
    return {
        "num_bus": int(problem.n_bus),
        "n_scenarios": int(problem.n_scenarios),
        "solver": solver_name,
        "status": str(result.get("status")),
        "runtime_sec": float(result.get("runtime_total", float("nan"))),
        "objective_value": as_builtin(result.get("objective")),
        "objective": as_builtin(result.get("objective")),
        "feasibility_rate": as_builtin(extras.get("feasibility_rate")),
        "chance_violation": as_builtin(result.get("violation")),
        "violation": as_builtin(result.get("violation")),
        "chance_satisfied": bool(
            result.get("feasible")
            if result.get("feasible") is not None
            else extras.get("chance_constraint_satisfied", False)
        ),
        "chance_constraint_satisfied": bool(
            result.get("feasible")
            if result.get("feasible") is not None
            else extras.get("chance_constraint_satisfied", False)
        ),
        "x_optimal": result.get("solution"),
        **{
            key: as_builtin(extras.get(key))
            for key in (
                "selected_scenario_rate",
                "n_feasible_scenarios",
                "required_feasible_scenarios",
            )
            if extras.get(key) is not None
        },
    }


def _run_jcc_solver_suite(
    *,
    problem,
    enabled,
    baseline_specs,
    verbose,
):
    solver_results = {}
    records = []
    comparison_rows = []
    for baseline_name in enabled:
        spec = baseline_specs[baseline_name]
        result = _run_jcc_baseline_solver(
            problem,
            baseline_name,
            solver_factory=spec["solver_factory"],
            solver_config=spec["solver_config"],
        )
        solver_results[baseline_name] = result
        record = build_jcc_solver_record(result)
        records.append(record)
        comparison_rows.append(build_jcc_solver_method_row(problem, result))
        if verbose:
            _print_jcc_solver_row(record)
    return solver_results, records, comparison_rows


class _JCCINNPGDAdapter(ParametricProblemBase):
    """Adapter exposing the shared INN-PGD training contract for JCC-DC-OPF."""

    name = "jcc_inn_training_view"

    # This is a training-only channel. Optimizer repair, bisection, and final
    # comparison always evaluate the exact sampled chance constraint below.
    training_constraint_surrogate = "robust_sum_of_scenario_max_residuals_v1"
    training_surrogate_mode = "robust"
    bisection_feasibility_metric = "sampled_chance_constraint_v1"
    final_evaluation_metric = "sampled_chance_feasibility_rate_v1"

    def __init__(self, problem_family, *, training_config=None):
        self.problem_family = require_parametric_family(
            problem_family,
            consumer="JCC INN-PGD training/control flow",
        )
        self.nvar = int(self.problem_family.nvar)
        self.n_bus = int(self.problem_family.n_bus)
        self.n_scenarios = int(self.problem_family.n_scenarios)
        self.device = getattr(self.problem_family, "device", torch.device("cpu"))
        # The mapping, latent coordinates, and sampled scenarios must follow
        # the runtime dtype selected for the underlying JCC problem.
        self.dtype = getattr(self.problem_family, "dtype", None)
        if self.dtype is None:
            self.dtype = getattr(
                getattr(self.problem_family, "P_min", None),
                "dtype",
                torch.float32,
            )
        surrogate = _normalize_jcc_inn_training_surrogate(training_config)
        self.training_constraint_surrogate = surrogate["name"]
        self.training_surrogate_mode = surrogate["mode"]
        self.training_surrogate_temperature = surrogate.get("temperature")
        self.training_surrogate_abs_smoothing = surrogate.get("abs_smoothing")

    def instance_identity_payload(self):
        """Bind this training view to both JCC data and its surrogate semantics."""

        source_identity = self.problem_family.family_identity
        if not hasattr(source_identity, "to_dict"):
            raise TypeError("JCC INN training requires a provenance-bearing problem family identity.")
        return {
            "implementation": f"{type(self).__module__}.{type(self).__qualname__}",
            "name": self.name,
            "nvar": int(self.nvar),
            "source_problem_family": source_identity.to_dict(),
            "training_constraint_surrogate": self.training_constraint_surrogate,
            "training_surrogate_mode": self.training_surrogate_mode,
            "training_surrogate_temperature": self.training_surrogate_temperature,
            "training_surrogate_abs_smoothing": self.training_surrogate_abs_smoothing,
            "bisection_feasibility_metric": self.bisection_feasibility_metric,
            "final_evaluation_metric": self.final_evaluation_metric,
        }

    def to_device(self, device):
        self.problem_family.to_device(device)
        self.device = torch.device(device)
        return self

    def sample_instances(self, n_samples, seed=2025, **kwargs):
        """Sample actual JCC scenarios under this provenance-bearing training view."""

        device = kwargs.pop("device", self.device)
        dtype = kwargs.pop("dtype", self.dtype)
        samples = self.problem_family.sample_instances(n_samples, seed=seed, **kwargs)
        return samples.to(device=device, dtype=dtype)

    def instance_batch_metadata(self, *, n_instances, seed):
        source_metadata = self.problem_family.instance_batch_metadata(
            n_instances=n_instances,
            seed=seed,
        )
        source_identity = self.problem_family.family_identity
        return {
            **dict(source_metadata or {}),
            "training_view": "jcc_inn_training_view_v1",
            "source_problem_family_identity": source_identity.to_dict(),
        }

    def conditioning_layout(self, input_params):
        """Describe scenario-token inputs without assigning QCQP semantics to them."""

        layout = super().conditioning_layout(input_params)
        expected_shape = (int(self.n_scenarios), int(self.n_bus))
        if tuple(layout["input_shape"]) != expected_shape:
            raise ValueError(
                "JCC INN conditioning inputs must be scenario-token tensors: "
                f"expected {expected_shape}, got {tuple(layout['input_shape'])}."
            )
        return {
            **layout,
            "kind": "jcc_scenario_tokens",
            "supported_encoders": ("none", "mlp", "pi"),
        }

    def scale(self, input_batch, x):
        del input_batch
        p_min = self.problem_family.P_min.to(device=x.device, dtype=x.dtype).unsqueeze(0)
        p_max = self.problem_family.P_max.to(device=x.device, dtype=x.dtype).unsqueeze(0)
        return (x + 1.0) * 0.5 * (p_max - p_min) + p_min

    def complete_partial(self, input_batch, x_scaled):
        del input_batch
        return x_scaled

    def ineq_resid(self, input_batch, x, clip=True):
        if self.training_surrogate_mode == "robust":
            # The INN trainer sums the returned columns, so this is exactly a
            # robust sum of every scenario's positive maximum residual.
            scenario_max_residuals = [
                self.problem_family.compute_scenario_k_residual_xy(
                    input_batch,
                    x,
                    scenario_idx,
                    clip=clip,
                ).max(dim=1, keepdim=True)[0]
                for scenario_idx in range(self.n_scenarios)
            ]
            return torch.cat(scenario_max_residuals, dim=1)

        temperature = float(self.training_surrogate_temperature)
        scenario_scores = []
        for scenario_idx in range(self.n_scenarios):
            signed_residuals = self.problem_family.compute_scenario_k_residual_xy(
                input_batch,
                x,
                scenario_idx,
                clip=False,
                smooth_abs_smoothing=float(self.training_surrogate_abs_smoothing),
            )
            scenario_scores.append(
                temperature
                * torch.logsumexp(signed_residuals / temperature, dim=1, keepdim=True)
            )
        smooth_violation_fraction = torch.sigmoid(
            torch.cat(scenario_scores, dim=1) / temperature
        ).mean(dim=1, keepdim=True)
        residual = smooth_violation_fraction - float(self.problem_family.config["epsilon"])
        if not clip:
            return residual
        # The INN trainer expects a nonnegative penalty.  Softplus keeps this
        # final positive-part approximation smooth as well; a hard clamp here
        # would reintroduce a kink at the chance boundary.
        return temperature * torch.nn.functional.softplus(residual / temperature)

    def chance_violation(self, input_batch, x, clip=True):
        metrics = self.problem_family.evaluate_chance_xy(input_batch, x)
        return metrics["chance_violation"] if clip else metrics["chance_residual"]

    def check_feasibility(self, input_batch, x):
        return self.chance_violation(input_batch, x, clip=True)

    def violations(self, input_batch, x):
        return self.chance_violation(input_batch, x, clip=True)

    def objective_xy(self, input_params, x, objective_batch=None):
        """Expose an explicit-instance objective to INN-PGD's parametric path."""

        return self.problem_family.objective_xy(
            input_params,
            x,
            objective_batch=objective_batch,
        )

    def constraint_residual_xy(self, input_params, x, clip=True):
        return self.chance_violation(input_params, x, clip=clip)

    def training_record_metadata(self):
        metadata = {
            "constraint_surrogate": self.training_constraint_surrogate,
            "training_constraint_surrogate": self.training_constraint_surrogate,
            "training_surrogate_mode": self.training_surrogate_mode,
            "bisection_feasibility_metric": self.bisection_feasibility_metric,
            "final_evaluation_metric": self.final_evaluation_metric,
            "chance_epsilon": float(self.problem_family.config["epsilon"]),
        }
        if self.training_surrogate_mode == "smooth_epsilon_aware":
            metadata.update(
                {
                    "training_surrogate_temperature": self.training_surrogate_temperature,
                    "training_surrogate_abs_smoothing": self.training_surrogate_abs_smoothing,
                }
            )
        return metadata


def _normalize_jcc_inn_training_surrogate(config):
    """Resolve the INN training surrogate without affecting exact evaluation."""

    options = dict(config or {})
    mode = str(options.get("training_constraint_surrogate", "robust")).strip().lower()
    if mode not in {"robust", "smooth_epsilon_aware"}:
        raise ValueError(
            "Unsupported train_config.training_constraint_surrogate "
            f"{options.get('training_constraint_surrogate')!r}; use 'robust' or "
            "'smooth_epsilon_aware'."
        )
    smooth_keys = {
        "training_surrogate_temperature",
        "training_surrogate_abs_smoothing",
    }
    supplied_smooth_keys = smooth_keys.intersection(options)
    if mode == "robust":
        if supplied_smooth_keys:
            raise ValueError(
                "train_config.training_surrogate_temperature and "
                "training_surrogate_abs_smoothing are meaningful only when "
                "training_constraint_surrogate='smooth_epsilon_aware'."
            )
        return {
            "mode": mode,
            "name": "robust_sum_of_scenario_max_residuals_v1",
        }

    missing = sorted(smooth_keys.difference(options))
    if missing:
        raise ValueError(
            "train_config.training_constraint_surrogate='smooth_epsilon_aware' "
            f"requires explicit {missing}."
        )
    temperature = float(options["training_surrogate_temperature"])
    abs_smoothing = float(options["training_surrogate_abs_smoothing"])
    if temperature <= 0.0 or abs_smoothing <= 0.0:
        raise ValueError(
            "JCC INN smooth training surrogate temperature and abs smoothing must be positive."
        )
    return {
        "mode": mode,
        "name": "smooth_epsilon_aware_chance_violation_v1",
        "temperature": temperature,
        "abs_smoothing": abs_smoothing,
    }


def _reject_jcc_model_training_keys(config, *, context):
    training_keys = {"n_samples", "batch_size", "total_iteration", "training_seed"}
    invalid = sorted(training_keys.intersection((config or {}).keys()))
    if invalid:
        raise ValueError(
            f"{context} contains training keys {invalid}; "
            "use train_config instead."
        )
    if "c_samples" in (config or {}):
        raise ValueError(
            f"{context} uses retired c_samples; set train_config.n_samples instead."
        )


def _normalize_jcc_inn_configs(
    *,
    max_iterations=None,
    model_config=None,
    optimizer_config=None,
    train_config=None,
):
    _reject_jcc_model_training_keys(model_config, context="model_config")
    if model_config is None:
        raise ValueError("model_config must be provided explicitly by the experiment script.")
    if optimizer_config is None:
        raise ValueError("optimizer_config must be provided explicitly by the experiment script.")
    if train_config is None:
        raise ValueError("train_config must be provided explicitly by the experiment script.")
    model_cfg = dict(model_config)
    train_cfg = dict(train_config)
    optimizer_cfg = dict(optimizer_config)
    training_surrogate = _normalize_jcc_inn_training_surrogate(train_cfg)
    train_cfg["training_constraint_surrogate"] = training_surrogate["mode"]
    if training_surrogate["mode"] == "smooth_epsilon_aware":
        train_cfg["training_surrogate_temperature"] = training_surrogate["temperature"]
        train_cfg["training_surrogate_abs_smoothing"] = training_surrogate["abs_smoothing"]
    if "training_seed" not in train_cfg:
        raise ValueError(
            "JCC INN-PGD requires an explicit train_config.training_seed; "
            "the top-level seed is reserved for the shared evaluation-instance batch."
        )
    try:
        train_cfg["training_seed"] = int(train_cfg["training_seed"])
    except (TypeError, ValueError) as exc:
        raise ValueError("train_config.training_seed must be an integer.") from exc
    if "max_iterations" in optimizer_cfg:
        raise ValueError("optimizer_config must not set max_iterations; use top-level max_iterations.")
    if max_iterations is not None:
        optimizer_cfg["max_iterations"] = int(max_iterations)
    return model_cfg, optimizer_cfg, train_cfg


def _jcc_inn_initial_latent(adapter, input_params, *, mode="center", radius=1.0, seed=2025):
    mode = str(mode).strip().lower()
    batch_size = int(input_params.shape[0])
    if mode == "center":
        return torch.zeros(batch_size, adapter.nvar, device=adapter.device, dtype=adapter.dtype)
    if mode == "sphere_boundary_random":
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(seed))
        directions = torch.randn(batch_size, adapter.nvar, generator=generator, dtype=adapter.dtype)
        directions = directions / directions.norm(dim=1, keepdim=True).clamp_min(1e-12)
        return (float(radius) * directions).to(device=adapter.device, dtype=adapter.dtype)
    raise ValueError(
        "Unsupported initial_latent_mode: "
        f"{mode}. Use 'center' or 'sphere_boundary_random'."
    )


def _last_batched_trajectory_values(trajectory, *, batch_size, name):
    """Return the last recorded value for every member of a batched run."""

    values = torch.as_tensor(trajectory).detach().cpu().reshape(-1)
    batch_size = int(batch_size)
    if batch_size < 1:
        raise ValueError(f"{name} requires a positive batch size, got {batch_size}.")
    if values.numel() % batch_size != 0:
        raise ValueError(
            f"{name} contains {values.numel()} values, which is not divisible by "
            f"num_test_instance={batch_size}."
        )
    return values.reshape(-1, batch_size)[-1]


def _run_jcc_inn_pgd_variant(
    problem_family,
    *,
    output_dir,
    seed,
    max_iterations,
    retrain,
    num_test_instance,
    model_config=None,
    optimizer_config=None,
    train_config=None,
    instance_batch,
):
    model_cfg, optimizer_cfg, train_cfg = _normalize_jcc_inn_configs(
        max_iterations=max_iterations,
        model_config=model_config,
        optimizer_config=optimizer_config,
        train_config=train_config,
    )
    if int(train_cfg["training_seed"]) == int(seed):
        raise ValueError(
            "JCC INN train_config.training_seed must differ from the top-level seed, "
            "which samples the shared evaluation-instance batch."
        )
    adapter = _JCCINNPGDAdapter(problem_family, training_config=train_cfg)
    if adapter.nvar < 2:
        raise ValueError(
            "JCC INN-PGD requires at least two active decision variables for the current INN flow. "
            "Use a larger OPF case such as 57-bus or disable INN-PGD for 30-bus smoke runs."
        )
    if not hasattr(instance_batch, "inputs") or not torch.is_tensor(instance_batch.inputs):
        raise TypeError("instance_batch must expose sampled JCC inputs as a tensor.")
    batch_size = int(instance_batch.inputs.shape[0])
    if batch_size != int(num_test_instance):
        raise ValueError(
            "The supplied JCC instance_batch does not match num_test_instance: "
            f"batch={batch_size}, requested={int(num_test_instance)}."
        )
    batch_identity = getattr(instance_batch, "family_identity", None)
    family_identity = getattr(problem_family, "family_identity", None)
    if batch_identity is None or family_identity is None or batch_identity != family_identity:
        raise ValueError(
            "JCC INN-PGD requires an instance_batch sampled from this provenance-bearing problem family."
        )
    artifact_dir = artifact_root(output_dir)
    save_dir = (
        artifact_dir / "jcc_inn_pgd"
        if artifact_dir is not None
        else Path("results") / "_scratch" / "jcc_inn_pgd"
    )
    problem_args = {
        "problem_family": "jcc_opf",
        "n_bus": int(adapter.n_bus),
        "n_scenarios": int(adapter.n_scenarios),
        "pglib_case_name": problem_family.config.get("pglib_case_name"),
        "pglib_data_dir": problem_family.config.get("pglib_data_dir"),
    }
    training_resource = prepare_learning_mapping(
        "inn",
        adapter,
        problem_args=problem_args,
        model_args=model_cfg,
        train_args=train_cfg,
        save_dir=save_dir,
        retrain=retrain,
        runtime_device=adapter.device,
        runtime_dtype=adapter.dtype,
        ensure_results_save_freq=True,
    )
    model = training_resource["model"]
    training_record = training_resource["training_record"]
    model_path = training_resource["model_path"]
    record_path = training_resource["record_path"]
    train_test_split = verify_disjoint_instance_split(
        training_record,
        instance_batch,
        training_seed=train_cfg["training_seed"],
        evaluation_seed=seed,
        expected_training_family_identity=adapter.family_identity.to_dict(),
        experiment_name="JCC INN",
    )
    inputs = instance_batch.inputs.to(device=adapter.device, dtype=adapter.dtype)
    source_identity = problem_family.family_identity
    source_identity_payload = (
        source_identity.to_dict() if hasattr(source_identity, "to_dict") else None
    )
    execution_batch = ProblemInstanceBatch(
        family=str(getattr(adapter, "name", type(adapter).__name__)),
        inputs=inputs,
        objectives=getattr(instance_batch, "objectives", None),
        n_instances=int(num_test_instance),
        metadata={
            **dict(getattr(instance_batch, "metadata", {}) or {}),
            **(
                {"source_problem_family_identity": source_identity_payload}
                if source_identity_payload is not None
                else {}
            ),
        },
        family_identity=adapter.family_identity,
    )
    initial_latent = _jcc_inn_initial_latent(
        adapter,
        inputs,
        mode=optimizer_cfg.get("initial_latent_mode", "center"),
        radius=optimizer_cfg.get("initial_latent_radius", 1.0),
        seed=seed,
    )
    optimizer = INNPGDOptimizer(problem=adapter, params=optimizer_cfg, model=model)
    execution = execute_parametric_optimizer(
        optimizer,
        initial_point=initial_latent,
        instance_batch=execution_batch,
        seed=seed,
    )
    run_result = execution.result
    x_opt = run_result.final_decision
    decision_traj = run_result.decision_trajectory
    latent_traj = run_result.latent_trajectory
    obj_traj = run_result.objective_trajectory
    cons_traj = run_result.violation_trajectory
    per_iter_time = run_result.per_iter_time
    total_wall_time = execution.total_wall_time
    final_objective_tensor = _last_batched_trajectory_values(
        obj_traj,
        batch_size=int(num_test_instance),
        name="JCC INN-PGD objective trajectory",
    )
    final_violation_tensor = _last_batched_trajectory_values(
        cons_traj,
        batch_size=int(num_test_instance),
        name="JCC INN-PGD violation trajectory",
    )
    finite_solution = bool(torch.isfinite(x_opt).all().item())
    finite_objective = bool(torch.isfinite(final_objective_tensor).all().item())
    finite_violation = bool(torch.isfinite(final_violation_tensor).all().item())
    final_objective = float(final_objective_tensor.mean().item()) if finite_objective else None
    final_violation = float(final_violation_tensor.max().item()) if finite_violation else None
    chance_epsilon = float(problem_family.config["epsilon"])
    per_instance_chance_feasibility_rates = None
    per_instance_chance_violations = None
    worst_instance_chance_feasibility_rate = 0.0
    with torch.inference_mode():
        if finite_solution:
            scenario_feasibility = problem_family.compute_scenario_feasibility_xy(inputs, x_opt)
            per_instance_rates = scenario_feasibility.mean(dim=1)
            per_instance_chance_feasibility_rates = per_instance_rates.detach().cpu().tolist()
            chance_feasibility_rate = float(per_instance_rates.mean().item())
            worst_instance_chance_feasibility_rate = float(per_instance_rates.min().item())
            chance_violation = torch.clamp((1.0 - chance_epsilon) - per_instance_rates, min=0)
            per_instance_chance_violations = chance_violation.detach().cpu().tolist()
            violation = float(chance_violation.max().item())
        else:
            chance_feasibility_rate = 0.0
            violation = 1.0 - chance_epsilon
    status = "completed" if finite_solution and finite_objective and finite_violation else "failed_nonfinite"
    nonfinite_reason = None
    if status != "completed":
        failed_parts = []
        if not finite_solution:
            failed_parts.append("x_opt")
        if not finite_objective:
            failed_parts.append("objective")
        if not finite_violation:
            failed_parts.append("violation")
        nonfinite_reason = "non-finite " + ", ".join(failed_parts)
    payload = {
        "x_opt": x_opt.detach().cpu().numpy() if finite_solution else None,
        "obj_traj": obj_traj.detach().cpu().numpy(),
        "cons_traj": cons_traj.detach().cpu().numpy(),
        "iter_time": list(per_iter_time),
        "total_wall_time": total_wall_time,
        "final_objective": final_objective,
        "final_violation": final_violation,
        "chance_feasibility_rate": chance_feasibility_rate,
        "per_instance_chance_feasibility_rates": per_instance_chance_feasibility_rates,
        "per_instance_chance_violations": per_instance_chance_violations,
        "worst_instance_chance_feasibility_rate": worst_instance_chance_feasibility_rate,
        "violation": violation,
        "feasible": status == "completed" and violation <= 1e-12,
        "training_constraint_surrogate": getattr(adapter, "training_constraint_surrogate", None),
        "training_surrogate_mode": getattr(adapter, "training_surrogate_mode", None),
        "training_surrogate_temperature": getattr(
            adapter, "training_surrogate_temperature", None
        ),
        "training_surrogate_abs_smoothing": getattr(
            adapter, "training_surrogate_abs_smoothing", None
        ),
        "bisection_feasibility_metric": getattr(adapter, "bisection_feasibility_metric", None),
        "final_evaluation_metric": getattr(adapter, "final_evaluation_metric", None),
        "chance_epsilon": chance_epsilon,
        "status": status,
        "failure_reason": nonfinite_reason,
        "decision_trajectory": decision_traj.detach().cpu().numpy() if hasattr(decision_traj, "detach") else [],
        "latent_trajectory": latent_traj.detach().cpu().numpy() if hasattr(latent_traj, "detach") else [],
        "input_params": inputs.detach().cpu().numpy(),
        "initial_latent_mode": str(optimizer_cfg.get("initial_latent_mode", "center")),
        "initial_latent_radius": float(optimizer_cfg.get("initial_latent_radius", 1.0)),
        "training_record_path": str(record_path),
        "model_path": str(model_path),
        "train_config": train_cfg,
        "train_test_split": train_test_split,
    }
    if int(num_test_instance) > 1:
        per_instance_iter_time = [float(value) / int(num_test_instance) for value in per_iter_time]
        per_instance_wall_time = float(total_wall_time) / int(num_test_instance)
        x_opt_cpu = x_opt.detach().cpu().numpy() if finite_solution else None
        per_instance_records = []
        for instance_idx in range(int(num_test_instance)):
            chance_rate = (
                float(per_instance_chance_feasibility_rates[instance_idx])
                if per_instance_chance_feasibility_rates is not None
                else 0.0
            )
            chance_violation = (
                float(per_instance_chance_violations[instance_idx])
                if per_instance_chance_violations is not None
                else float(1.0 - chance_epsilon)
            )
            per_instance_records.append(
                {
                    "instance_index": int(instance_idx),
                    "x_opt": None if x_opt_cpu is None else x_opt_cpu[instance_idx : instance_idx + 1],
                    "iter_time": list(per_instance_iter_time),
                    "total_wall_time": per_instance_wall_time,
                    "final_objective": (
                        float(final_objective_tensor[instance_idx].item()) if finite_objective else None
                    ),
                    # The comparison row must use the actual sampled chance
                    # constraint, not the optimization-channel surrogate.
                    "final_violation": chance_violation,
                    "chance_feasibility_rate": chance_rate,
                    "violation": chance_violation,
                    "feasible": status == "completed" and chance_violation <= 1e-12,
                    "status": status,
                    "training_constraint_surrogate": getattr(
                        adapter, "training_constraint_surrogate", None
                    ),
                    "training_surrogate_mode": getattr(adapter, "training_surrogate_mode", None),
                    "training_surrogate_temperature": getattr(
                        adapter, "training_surrogate_temperature", None
                    ),
                    "training_surrogate_abs_smoothing": getattr(
                        adapter, "training_surrogate_abs_smoothing", None
                    ),
                    "bisection_feasibility_metric": getattr(
                        adapter, "bisection_feasibility_metric", None
                    ),
                    "final_evaluation_metric": getattr(adapter, "final_evaluation_metric", None),
                    "chance_epsilon": chance_epsilon,
                    "runtime_allocation": "equal_split_of_batched_wall_time_v1",
                }
            )
        payload["per_instance_records"] = per_instance_records
    return payload


__all__ = [
    "_JCCINNPGDAdapter",
    "_jcc_solver_baseline_specs",
    "_normalize_jcc_inn_configs",
    "_resolve_enabled_baselines",
    "_run_jcc_inn_pgd_variant",
    "_run_jcc_solver_suite",
]

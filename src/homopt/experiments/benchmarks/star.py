"""Toy star-domain single-problem benchmarks."""

from __future__ import annotations

import copy
import numpy as np
import torch
import warnings
from time import perf_counter

from homopt.records.artifacts import (
    build_benchmark_payload,
    build_visualize_only_benchmark_payload,
    load_incremental_comparison_manifest,
    load_visualize_only_comparison_artifacts,
    read_method_mapping_configs,
    save_incremental_comparison_artifacts,
    validate_incremental_comparison_artifacts,
)
from homopt.experiments.common.config import (
    apply_config_groups,
    enforce_alm_outer_iteration_budget,
    merged,
    normalize_single_common_config,
    reject_algorithm_iteration_budget_keys,
    resolve_method_owned_mapping_config_groups,
)
from homopt.experiments.common.convex_reference import resolve_convex_reference_label
from homopt.experiments.common.run_records import summarize_run_record
from homopt.experiments.common.runtime import resolve_runtime
from homopt.experiments.common.single_problem import _ineq_algorithm_params
from homopt.mappings import GaugeMap, PolyStarMap
from homopt.mappings.star import StarMap
from homopt.optim import run_algorithm
from homopt.optim.registry import requires_hom_map
from homopt.problems import ConvexOpt, PolyStarOpt, ToyStarOpt, create_test_problem
from homopt.solvers import ConvexSolver
from homopt.solvers.pyomo import PYOMO_AVAILABLE, PYOMO_NLP_SOLVER, SolverStatus, TerminationCondition, pyo
from homopt.utils import cast_tensors_to_dtype, set_global_seed
from homopt.viz import save_convex_2d_visualizations


_POLY_STAR_MAPPING_ALGORITHMS = frozenset({"RD", "Hom-PGD"})
_POLY_STAR_BASE_MAPPING_CONFIG_KEYS = frozenset({"hom_p_norm"})
_POLY_STAR_GAUGE_MAPPING_CONFIG_KEYS = _POLY_STAR_BASE_MAPPING_CONFIG_KEYS | frozenset(
    {"general_bisection_epsilon", "general_bisection_max_iterations"}
)
_POLY_STAR_MAPPING_CONFIG_SCHEMA = "poly_star_method_owned_mapping_v4"


def _poly_star_mapping_config_keys(problem_type):
    """Return only the map controls consumed by one toy problem family."""

    if problem_type == "poly":
        return _POLY_STAR_GAUGE_MAPPING_CONFIG_KEYS
    return _POLY_STAR_BASE_MAPPING_CONFIG_KEYS


def _poly_star_mapping_defaults(*, problem_type, convergence_threshold):
    """Return complete, method-owned settings for one toy-map family."""

    defaults = {"hom_p_norm": 2}
    if problem_type == "poly":
        # Preserve the historical registry behavior, but materialize the
        # GaugeMap bisection controls in each method's own configuration.
        defaults.update(
            {
                "general_bisection_epsilon": convergence_threshold,
                "general_bisection_max_iterations": 60,
            }
        )
    return defaults


def _normalize_poly_star_context_mapping_config(*, problem_type, mapping_config):
    """Resolve one context map's supported settings without an algorithm wrapper."""

    problem_type = str(problem_type).lower()
    if problem_type not in {"poly", "star", "poly_star"}:
        raise ValueError("problem_type must be 'poly', 'star', or 'poly_star'.")
    if mapping_config is not None and not isinstance(mapping_config, dict):
        raise TypeError("mapping_config must be a mapping of toy-map settings.")
    mapping_config = copy.deepcopy(dict(mapping_config or {}))
    allowed_mapping_keys = _poly_star_mapping_config_keys(problem_type)
    unsupported = sorted(set(mapping_config) - allowed_mapping_keys)
    if unsupported:
        raise ValueError(
            f"Unsupported {problem_type!r} toy mapping_config keys: {unsupported}. "
            f"Supported keys are {sorted(allowed_mapping_keys)}."
        )
    return {
        **_poly_star_mapping_defaults(
            problem_type=problem_type,
            convergence_threshold=1e-6,
        ),
        **mapping_config,
    }


def _resolve_poly_star_mapping_config_groups(
    *,
    algorithms,
    common_config,
    algorithm_config,
    mapping_config,
    problem_type="star",
):
    """Resolve canonical, method-owned toy-map settings."""

    problem_type = str(problem_type).lower()
    if problem_type not in {"poly", "star", "poly_star"}:
        raise ValueError("problem_type must be 'poly', 'star', or 'poly_star'.")
    allowed_mapping_keys = _poly_star_mapping_config_keys(problem_type)
    return resolve_method_owned_mapping_config_groups(
        algorithms=algorithms,
        common_config=common_config,
        algorithm_config=algorithm_config,
        mapping_config=mapping_config,
        defaults=_poly_star_mapping_defaults(
            problem_type=problem_type,
            convergence_threshold=dict(common_config or {}).get("convergence_threshold", 1e-6),
        ),
        mapping_algorithms=_POLY_STAR_MAPPING_ALGORITHMS,
        allowed_mapping_keys=allowed_mapping_keys,
        family_name="poly/star",
    )

def _mapping_center_as_numpy(hom_map):
    center = getattr(hom_map, "center", None)
    if center is None:
        raise ValueError("Toy map construction requires an explicit map center.")
    if torch.is_tensor(center):
        return center.detach().cpu().numpy()
    return np.asarray(center, dtype=float)


def _build_poly_star_hom_map(
    problem,
    *,
    problem_type,
    mapping_config,
    runtime_device,
    runtime_dtype,
    template_hom_map=None,
):
    """Build an isolated map for one RD or Hom-PGD toy-method record."""

    hom_p_norm = mapping_config["hom_p_norm"]
    if problem_type == "star":
        mapping = StarMap(problem, p_norm=hom_p_norm).to_device(runtime_device)
    elif problem_type == "poly_star":
        poly_map = GaugeMap(
            problem.poly_problem,
            p_norm=hom_p_norm,
            x_origin=np.zeros(int(problem.nvar)),
        ).to_device(runtime_device)
        star_map = StarMap(problem.star_problem, p_norm=hom_p_norm).to_device(runtime_device)
        mapping = PolyStarMap(poly_map, star_map, p_norm=hom_p_norm).to_device(runtime_device)
    elif problem_type == "poly":
        if template_hom_map is None:
            x_origin = ConvexSolver(problem.prob_para).solve("central_ip")
        else:
            x_origin = _mapping_center_as_numpy(template_hom_map)
        mapping = GaugeMap(
            problem,
            p_norm=hom_p_norm,
            x_origin=x_origin,
            general_bisection_epsilon=mapping_config["general_bisection_epsilon"],
            general_bisection_max_iterations=mapping_config["general_bisection_max_iterations"],
        ).to_device(runtime_device)
    else:
        raise ValueError(f"Unsupported poly/star problem type: {problem_type!r}.")
    return cast_tensors_to_dtype(mapping, runtime_dtype)


def _initialization_mapping_algorithm(algorithms):
    """Preserve the historical Hom-PGD source when a shared random start is needed."""

    if "Hom-PGD" in algorithms:
        return "Hom-PGD"
    if "RD" in algorithms:
        return "RD"
    return None


def _poly_star_initialization_identity(
    *,
    initial_point_mode,
    mapping_algorithm,
    mapping_config,
    seed,
):
    """Describe only the shared start state that can change a comparison."""

    mode = str(initial_point_mode or "gauge_center").lower()
    if mode not in {"gauge_center", "random"}:
        raise ValueError("initial_point_mode must be 'gauge_center' or 'random'.")
    identity = {"mode": mode}
    if mode == "random":
        # A map change is a per-method revision for a fixed gauge-center start,
        # but it changes the shared x-space start under random initialization.
        # The map owner is therefore part of the shared identity only here.
        # In gauge-center mode every supported map has the same origin, so
        # selecting a different map-dependent method must not prevent a safe
        # partial revision of an existing comparison directory.
        identity["mapping_algorithm"] = mapping_algorithm or "default"
        identity["seed"] = int(seed)
        identity["mapping_config"] = copy.deepcopy(mapping_config)
    return identity


def _active_poly_star_algorithm_config(params, algorithm):
    """Materialize the exact optimizer and map settings for one toy record."""

    config = {"optimizer": copy.deepcopy(params[algorithm])}
    if algorithm in _POLY_STAR_MAPPING_ALGORITHMS:
        config["mapping"] = copy.deepcopy(params["mapping_config"][algorithm])
    return config


def _build_active_poly_star_maps(
    problem,
    *,
    problem_type,
    mapping_configs,
    runtime_device,
    runtime_dtype,
    template_hom_map,
):
    """Construct one independent map for every active provenance entry."""

    return {
        algorithm: _build_poly_star_hom_map(
            problem,
            problem_type=problem_type,
            mapping_config=mapping_config,
            runtime_device=runtime_device,
            runtime_dtype=runtime_dtype,
            template_hom_map=template_hom_map,
        )
        for algorithm, mapping_config in mapping_configs.items()
    }


def _select_poly_star_visualization_map(records, hom_maps, mapping_configs):
    """Return a z-space map only when every plotted z trace shares one map."""

    z_space_algorithms = [
        algorithm
        for algorithm, record in records.items()
        if algorithm in hom_maps
        and np.asarray(record.get("z_traj", []), dtype=float).size
    ]
    if not z_space_algorithms:
        return None
    first_algorithm = z_space_algorithms[0]
    first_config = mapping_configs[first_algorithm]
    if any(mapping_configs[algorithm] != first_config for algorithm in z_space_algorithms[1:]):
        # One landscape cannot correctly represent differently configured maps.
        return None
    return hom_maps[first_algorithm]


def _origin_polytope_config(poly_config, *, seed):
    config = dict(poly_config or {})
    n_linear = int(config.get("n_linear_cons", 6))
    x_lower = float(config.get("x_lower", -2.0))
    x_upper = float(config.get("x_upper", 2.0))
    if x_lower >= 0 or x_upper <= 0:
        raise ValueError("poly_star intersection requires poly_config bounds to contain the origin.")
    radius = float(config.get("poly_radius", 1.0))
    radius_jitter = float(config.get("poly_radius_jitter", 0.0))
    if radius <= 0:
        raise ValueError("poly_radius must be positive.")
    if radius_jitter < 0:
        raise ValueError("poly_radius_jitter must be nonnegative.")

    rng = np.random.RandomState(config.get("seed", seed))
    if n_linear > 0:
        angle_offset = float(config.get("angle_offset", rng.uniform(0.0, 2.0 * np.pi / max(n_linear, 1))))
        angles = angle_offset + np.linspace(0.0, 2.0 * np.pi, n_linear, endpoint=False)
        a_matrix = np.stack([np.cos(angles), np.sin(angles)], axis=1)
        jitter = rng.uniform(-radius_jitter, radius_jitter, size=n_linear)
        b_vector = np.maximum(radius * (1.0 + jitter), 1e-6)
    else:
        a_matrix = None
        b_vector = None

    return {
        "Q": np.eye(2),
        "p": np.zeros(2),
        "U": np.full(2, x_upper),
        "L": np.full(2, x_lower),
        "A": a_matrix,
        "b": b_vector,
        "Qq": None,
        "pq": None,
        "bq": None,
        "G": None,
        "h": None,
        "C": None,
        "d": None,
    }


def _toy_problem_tensor_dtype(problem):
    if hasattr(problem, "Q") and torch.is_tensor(problem.Q):
        return problem.Q.dtype
    return torch.float32


def _toy_max_violation(problem, x_value):
    if x_value is None:
        return None
    x = torch.as_tensor(
        np.asarray(x_value, dtype=float).reshape(1, -1),
        dtype=_toy_problem_tensor_dtype(problem),
        device=problem.device,
    )
    with torch.no_grad():
        residual = problem.constraint_x(x, clip=True)
    return float(residual.max().detach().cpu().item()) if residual.numel() else 0.0


def _toy_grid_reference(problem, *, grid_size=801):
    """Dense-grid reference for nonconvex two-dimensional toy problems."""

    if int(getattr(problem, "nvar", 0)) != 2:
        return None
    if hasattr(problem, "L") and hasattr(problem, "U"):
        lower = np.asarray(problem.L.detach().cpu().numpy(), dtype=float).reshape(-1)
        upper = np.asarray(problem.U.detach().cpu().numpy(), dtype=float).reshape(-1)
    elif hasattr(problem, "poly_problem"):
        lower = np.asarray(problem.poly_problem.L.detach().cpu().numpy(), dtype=float).reshape(-1)
        upper = np.asarray(problem.poly_problem.U.detach().cpu().numpy(), dtype=float).reshape(-1)
    else:
        radius = 1.0 + abs(float(getattr(problem, "alpha", 0.0)))
        lower = np.asarray([-radius, -radius], dtype=float)
        upper = np.asarray([radius, radius], dtype=float)

    axes = [np.linspace(float(lower[i]), float(upper[i]), int(grid_size)) for i in range(2)]
    mesh = np.stack(np.meshgrid(*axes, indexing="xy"), axis=-1).reshape(-1, 2)
    x = torch.as_tensor(mesh, dtype=_toy_problem_tensor_dtype(problem), device=problem.device)
    best_x = None
    best_obj = np.inf
    batch_size = 200000
    with torch.no_grad():
        for start in range(0, x.shape[0], batch_size):
            xb = x[start : start + batch_size]
            residual = problem.constraint_x(xb, clip=False)
            residual = torch.nan_to_num(residual, nan=np.inf, posinf=np.inf, neginf=-np.inf)
            feasible = (residual <= 1e-8).all(dim=1)
            if not feasible.any():
                continue
            obj = problem.objective_x(xb).reshape(-1)
            obj = torch.nan_to_num(obj, nan=np.inf, posinf=np.inf, neginf=np.inf)
            feasible_obj = torch.where(feasible, obj, torch.full_like(obj, np.inf))
            value, idx = torch.min(feasible_obj, dim=0)
            if float(value.item()) < best_obj:
                best_obj = float(value.item())
                best_x = xb[int(idx.item())].detach().cpu().numpy()
    if best_x is None:
        return None
    return {
        "label": "GridSearch",
        "objective": best_obj,
        "solution": np.asarray(best_x, dtype=float),
        "violation": _toy_max_violation(problem, best_x),
        "status": "grid_reference",
        "runtime": None,
    }


def _toy_ipopt_default_options():
    return {
        "max_iter": 3000,
        "tol": 1e-8,
        "print_level": 0,
        "sb": "yes",
        "acceptable_tol": 1e-6,
        "acceptable_iter": 15,
        "mu_strategy": "adaptive",
        "nlp_scaling_method": "gradient-based",
    }


def _toy_ipopt_starts(problem, *, num_starts):
    alpha = abs(float(getattr(problem, "alpha", 0.0)))
    radius = max(0.25, 0.8 * (1.0 + alpha))
    angles = np.linspace(-np.pi, np.pi, int(num_starts), endpoint=False)
    return [(radius, float(theta)) for theta in angles]


def _pyomo_value_or_none(expr):
    try:
        return float(pyo.value(expr))
    except Exception:
        return None


def _toy_ipopt_reference(problem, *, solver=PYOMO_NLP_SOLVER, options=None, num_starts=16, reference_label=None):
    """IPOPT reference for the nonconvex two-dimensional star toy problems."""

    if not PYOMO_AVAILABLE or pyo is None:
        raise ImportError("Pyomo is required for toy IPOPT references. Install with: pip install -r requirements.txt")
    if int(getattr(problem, "nvar", 0)) != 2:
        raise ValueError("Toy IPOPT reference currently supports only two-dimensional problems.")

    opt = pyo.SolverFactory(solver)
    if not opt.available():
        raise RuntimeError(f"Solver {solver} is not available for toy reference solve.")
    solver_options = _toy_ipopt_default_options()
    if options:
        solver_options.update(options)
    for key, value in solver_options.items():
        opt.options[key] = value

    star_problem = getattr(problem, "star_problem", problem)
    poly_problem = getattr(problem, "poly_problem", None)
    if poly_problem is not None and (poly_problem.Qq is not None or poly_problem.G is not None):
        raise ValueError("Toy IPOPT poly-star reference supports linear/box polytope constraints only.")

    alpha = float(star_problem.alpha)
    num_star = int(star_problem.num_star)
    center = np.asarray(star_problem.obj_center.detach().cpu().numpy(), dtype=float).reshape(-1)
    weights = np.asarray(star_problem.w.detach().cpu().numpy(), dtype=float).reshape(-1)
    radius_upper = max(1e-3, 1.0 + abs(alpha))
    starts = _toy_ipopt_starts(problem, num_starts=max(1, int(num_starts)))

    lower = upper = a_matrix = b_vector = None
    if poly_problem is not None:
        lower = np.asarray(poly_problem.L.detach().cpu().numpy(), dtype=float).reshape(-1)
        upper = np.asarray(poly_problem.U.detach().cpu().numpy(), dtype=float).reshape(-1)
        if poly_problem.A is not None:
            a_matrix = np.asarray(poly_problem.A.detach().cpu().numpy(), dtype=float)
            b_vector = np.asarray(poly_problem.b.detach().cpu().numpy(), dtype=float).reshape(-1)

    best = None
    status_log = []
    start_time = perf_counter()
    for r0, theta0 in starts:
        model = pyo.ConcreteModel()
        model.r = pyo.Var(bounds=(0.0, radius_upper), initialize=float(np.clip(r0, 1e-8, radius_upper)))
        model.theta = pyo.Var(bounds=(-np.pi, np.pi), initialize=theta0)
        x0 = model.r * pyo.cos(model.theta)
        x1 = model.r * pyo.sin(model.theta)
        model.objective = pyo.Objective(
            expr=weights[0] * (x0 - center[0]) ** 2 + weights[1] * (x1 - center[1]) ** 2,
            sense=pyo.minimize,
        )
        model.star_constraint = pyo.Constraint(expr=model.r <= 1.0 + alpha * pyo.sin(num_star * model.theta))
        if lower is not None and upper is not None:
            model.box_constraints = pyo.ConstraintList()
            model.box_constraints.add(x0 >= lower[0])
            model.box_constraints.add(x0 <= upper[0])
            model.box_constraints.add(x1 >= lower[1])
            model.box_constraints.add(x1 <= upper[1])
        if a_matrix is not None:
            model.linear_constraints = pyo.ConstraintList()
            for row, rhs in zip(a_matrix, b_vector):
                model.linear_constraints.add(row[0] * x0 + row[1] * x1 <= rhs)

        try:
            results = opt.solve(model, tee=False)
            status = str(results.solver.status)
            termination = str(results.solver.termination_condition)
            status_log.append(f"{status}:{termination}")
            x_candidate = np.asarray([pyo.value(x0), pyo.value(x1)], dtype=float)
            objective = _pyomo_value_or_none(model.objective)
        except Exception as exc:
            status_log.append(f"error:{exc}")
            continue
        if objective is None or not np.isfinite(objective) or not np.all(np.isfinite(x_candidate)):
            continue
        violation = _toy_max_violation(problem, x_candidate)
        is_optimal = (
            results.solver.status == SolverStatus.ok
            and results.solver.termination_condition == TerminationCondition.optimal
        )
        if violation is not None and violation <= 1e-5:
            candidate = {
                "label": reference_label or "IPOPT",
                "objective": objective,
                "solution": x_candidate,
                "violation": violation,
                "status": "optimal" if is_optimal else f"{status}:{termination}",
                "runtime": perf_counter() - start_time,
            }
            if best is None or candidate["objective"] < best["objective"]:
                best = candidate

    if best is None:
        raise RuntimeError(
            "IPOPT did not produce a feasible toy reference solution. "
            f"Observed solver outcomes: {status_log[:5]}"
        )
    return best


def _toy_reference_solution(
    problem_type,
    problem,
    *,
    reference_solver="auto",
    reference_label=None,
    grid_size=801,
    ipopt_solver=PYOMO_NLP_SOLVER,
    ipopt_options=None,
    ipopt_num_starts=16,
):
    solver_name = str(reference_solver or "none").lower()
    if solver_name == "none":
        return None
    if solver_name == "auto":
        solver_name = "convex" if problem_type == "poly" else "ipopt"
    if solver_name in {"convex", "cvxpy", "mosek"}:
        if problem_type != "poly":
            raise ValueError("Convex reference solver is only valid for problem_type='poly'.")
        requested_cvxpy_solver = "MOSEK" if solver_name == "mosek" else None
        result = ConvexSolver(problem.prob_para).solve_result(
            "opt",
            solver_name=requested_cvxpy_solver,
        )
        extras = dict(result.get("extras") or {})
        if result.get("solution") is None or result.get("status") in {"error", "failed"}:
            requested = extras.get("solver_requested") or requested_cvxpy_solver or "auto"
            detail = extras.get("error")
            message = f"Toy convex reference solve failed for solver request {requested!r}."
            if detail:
                message = f"{message} Backend error: {detail}"
            raise RuntimeError(message)
        solver_provenance = {
            "solver_requested": extras.get("solver_requested") or requested_cvxpy_solver or "auto",
            "solver_used": extras.get("solver_used"),
            "solver_attempts": extras.get("solver_attempts"),
            "solver_fallback_used": extras.get("solver_fallback_used"),
            "solver_candidates": extras.get("solver_candidates"),
            "cvxpy_status": extras.get("cvxpy_status"),
        }
        return {
            "label": resolve_convex_reference_label(reference_label, solver_provenance),
            "objective": result.get("objective"),
            "solution": result.get("solution"),
            "violation": result.get("violation"),
            "status": result.get("status"),
            "runtime": result.get("runtime_total"),
            "solver_requested": solver_provenance["solver_requested"],
            "solver_used": solver_provenance["solver_used"],
            "solver_attempts": solver_provenance["solver_attempts"],
            "solver_fallback_used": solver_provenance["solver_fallback_used"],
            "solver_provenance": solver_provenance,
        }
    if solver_name in {"ipopt", "pyomo-ipopt", "pyomo_ipopt"}:
        if problem_type == "poly":
            raise ValueError("Use reference_solver='convex' for problem_type='poly'.")
        return _toy_ipopt_reference(
            problem,
            solver=ipopt_solver,
            options=ipopt_options,
            num_starts=ipopt_num_starts,
            reference_label=reference_label,
        )
    if solver_name in {"grid", "grid_search", "gridsearch"}:
        result = _toy_grid_reference(problem, grid_size=grid_size)
        if result is not None and reference_label is not None:
            result["label"] = reference_label
        return result
    raise ValueError("reference_solver must be 'auto', 'none', 'convex', 'mosek', 'ipopt', or 'grid'.")


def build_poly_star_toy_context(
    *,
    alpha=0.3,
    num_star=4,
    problem_type="star",
    poly_config=None,
    seed=2025,
    device=None,
    dtype=None,
    mapping_config=None,
):
    """Construct a two-dimensional toy problem and its matching homeomorphic map.

    This is the shared construction boundary for runnable toy benchmarks and
    tutorials. ``mapping_config`` uses the same type-specific map controls as
    :func:`poly_star_benchmark`; it intentionally does not choose or run a
    reference solver.
    """

    set_global_seed(seed)
    runtime_device, runtime_dtype = resolve_runtime(device, dtype, default_device="cpu")
    problem_type = str(problem_type).lower()
    if problem_type not in {"poly", "star", "poly_star"}:
        raise ValueError("problem_type must be 'poly', 'star', or 'poly_star'")
    mapping_config = _normalize_poly_star_context_mapping_config(
        problem_type=problem_type,
        mapping_config=mapping_config,
    )
    hom_p_norm = mapping_config["hom_p_norm"]

    if problem_type == "star":
        problem = cast_tensors_to_dtype(
            ToyStarOpt(alpha=alpha, num_star=num_star).to_device(runtime_device),
            runtime_dtype,
        )
        hom_map = cast_tensors_to_dtype(StarMap(problem, p_norm=hom_p_norm).to_device(runtime_device), runtime_dtype)
    elif problem_type == "poly_star":
        poly_problem = cast_tensors_to_dtype(
            ConvexOpt(_origin_polytope_config(poly_config, seed=seed)).to_device(runtime_device),
            runtime_dtype,
        )
        star_problem = cast_tensors_to_dtype(
            ToyStarOpt(alpha=alpha, num_star=num_star).to_device(runtime_device),
            runtime_dtype,
        )
        problem = cast_tensors_to_dtype(PolyStarOpt(poly_problem, star_problem).to_device(runtime_device), runtime_dtype)
        poly_map = cast_tensors_to_dtype(
            GaugeMap(poly_problem, p_norm=hom_p_norm, x_origin=np.zeros(2)).to_device(runtime_device),
            runtime_dtype,
        )
        star_map = cast_tensors_to_dtype(
            StarMap(star_problem, p_norm=hom_p_norm).to_device(runtime_device),
            runtime_dtype,
        )
        hom_map = cast_tensors_to_dtype(
            PolyStarMap(poly_map, star_map, p_norm=hom_p_norm).to_device(runtime_device),
            runtime_dtype,
        )
    else:
        default_poly_config = {
            "obj": "quad",
            "seed": seed,
            "n_var": 2,
            "n_linear_cons": 4,
            "n_soc_cons": 0,
            "n_qua_cons": 0,
            "x_lower": -2.0,
            "x_upper": 2.0,
            "margin_scale": 0.2,
        }
        config = create_test_problem(merged(default_poly_config, poly_config or {}))
        problem = cast_tensors_to_dtype(ConvexOpt(config).to_device(runtime_device), runtime_dtype)
        x_origin = ConvexSolver(problem.prob_para).solve("central_ip")
        hom_map = cast_tensors_to_dtype(
            GaugeMap(
                problem,
                p_norm=hom_p_norm,
                x_origin=x_origin,
                general_bisection_epsilon=mapping_config["general_bisection_epsilon"],
                general_bisection_max_iterations=mapping_config["general_bisection_max_iterations"],
            ).to_device(runtime_device),
            runtime_dtype,
        )
    return problem, hom_map


def solve_poly_star_toy_reference(
    problem_type,
    problem,
    *,
    reference_solver="auto",
    reference_label=None,
    reference_grid_size=801,
    reference_ipopt_solver=PYOMO_NLP_SOLVER,
    reference_ipopt_options=None,
    reference_ipopt_num_starts=16,
):
    """Solve one toy instance with the explicitly requested reference method."""

    return _toy_reference_solution(
        problem_type,
        problem,
        reference_solver=reference_solver,
        reference_label=reference_label,
        grid_size=reference_grid_size,
        ipopt_solver=reference_ipopt_solver,
        ipopt_options=reference_ipopt_options,
        ipopt_num_starts=reference_ipopt_num_starts,
    )


def _resolve_toy_initial_point(problem, hom_map, mode, *, seed):
    """Build one shared decision-space start for a toy comparison."""

    normalized = str(mode or "gauge_center").lower()
    if normalized == "gauge_center":
        return hom_map.center.detach().cpu().numpy()
    if normalized == "random":
        rng = np.random.default_rng(seed)
        direction = rng.standard_normal(int(problem.nvar))
        direction /= max(float(np.linalg.norm(direction)), 1e-12)
        z = torch.as_tensor(
            (0.2 + 0.6 * float(rng.random())) * direction.reshape(1, -1),
            dtype=_toy_problem_tensor_dtype(problem),
            device=problem.device,
        )
        with torch.no_grad():
            return hom_map.forward(z, method="autograd").detach().cpu().numpy()
    raise ValueError("initial_point_mode must be 'gauge_center' or 'random'.")


def poly_star_benchmark(
    algorithms=None,
    common_config=None,
    algorithm_config=None,
    mapping_config=None,
    alpha=0.3,
    num_star=4,
    problem_type="star",
    poly_config=None,
    max_iterations=25,
    max_running_time=5,
    learning_rate=1e-2,
    stepsize_rule="constant",
    lr_decay=0.999,
    min_lr=1e-6,
    seed=2025,
    output_dir=None,
    device=None,
    dtype=None,
    visualize=True,
    visualize_only=False,
    show_constraint_notation=False,
    reference_solver="auto",
    reference_label=None,
    reference_grid_size=801,
    reference_ipopt_solver=PYOMO_NLP_SOLVER,
    reference_ipopt_options=None,
    reference_ipopt_num_starts=16,
    return_context=False,
):
    """Small package-native toy benchmark for polytope, star, or intersection sets.

    ``return_context=True`` is intended for in-process instructional use. It
    returns the normal serializable payload together with the exact problem,
    map, reference, and records used during the run.
    """

    reject_algorithm_iteration_budget_keys(algorithm_config, context="algorithm_config")
    problem_type = str(problem_type).lower()
    if problem_type not in {"poly", "star", "poly_star"}:
        raise ValueError("problem_type must be 'poly', 'star', or 'poly_star'")
    algorithms = list(algorithms or ["Hom-PGD"])
    runtime_device, runtime_dtype = resolve_runtime(device, dtype, default_device="cpu")
    mapping_resolution = _resolve_poly_star_mapping_config_groups(
        algorithms=algorithms,
        common_config=common_config,
        algorithm_config=algorithm_config,
        mapping_config=mapping_config,
        problem_type=problem_type,
    )
    effective_common_config = normalize_single_common_config(
        common_config=mapping_resolution["common_config"],
    )
    params = _ineq_algorithm_params(
        seed,
        max_iterations,
        max_running_time,
        learning_rate,
        stepsize_rule,
        lr_decay,
        min_lr,
        common_config=effective_common_config,
    )
    params = apply_config_groups(
        params,
        algorithm_config=mapping_resolution["algorithm_config"],
    )
    params["mapping_config"] = mapping_resolution["mapping_config"]
    effective_max_iterations = int(params["common"]["max_iterations"])
    params = enforce_alm_outer_iteration_budget(params, max_iterations=effective_max_iterations)
    initialization_mapping_algorithm = _initialization_mapping_algorithm(algorithms)
    initialization_mapping_config = copy.deepcopy(
        params["mapping_config"].get(
            initialization_mapping_algorithm,
            _poly_star_mapping_defaults(
                problem_type=problem_type,
                convergence_threshold=params["common"]["convergence_threshold"],
            ),
        )
    )
    run_identity = {
        "config_schema": _POLY_STAR_MAPPING_CONFIG_SCHEMA,
        "benchmark": "poly_star_benchmark",
        "problem": {
            "type": problem_type,
            "alpha": alpha,
            "num_star": num_star,
            "poly_config": poly_config,
            "seed": seed,
        },
        "common_config": params["common"],
        "runtime": {"device": str(runtime_device), "dtype": str(runtime_dtype)},
        "initialization": _poly_star_initialization_identity(
            initial_point_mode=params["common"].get("initial_point_mode", "gauge_center"),
            mapping_algorithm=initialization_mapping_algorithm,
            mapping_config=initialization_mapping_config,
            seed=seed,
        ),
        "reference": {
            "solver": reference_solver,
            "label": reference_label,
            "grid_size": reference_grid_size,
            "ipopt_solver": reference_ipopt_solver,
            "ipopt_options": reference_ipopt_options,
            "ipopt_num_starts": reference_ipopt_num_starts,
        },
    }
    visual_state = None
    if visualize_only:
        visual_state = load_visualize_only_comparison_artifacts(
            output_dir,
            algorithms=algorithms,
            expected_run_identity=run_identity,
        )
    else:
        validate_incremental_comparison_artifacts(output_dir, run_identity=run_identity)
    problem, initial_hom_map = build_poly_star_toy_context(
        alpha=alpha,
        num_star=num_star,
        problem_type=problem_type,
        poly_config=poly_config,
        seed=seed,
        device=runtime_device,
        dtype=runtime_dtype,
        mapping_config=initialization_mapping_config,
    )
    hom_maps = _build_active_poly_star_maps(
        problem,
        problem_type=problem_type,
        mapping_configs={
            algorithm: params["mapping_config"][algorithm]
            for algorithm in algorithms
            if algorithm in _POLY_STAR_MAPPING_ALGORITHMS
        },
        runtime_device=runtime_device,
        runtime_dtype=runtime_dtype,
        template_hom_map=initial_hom_map,
    )
    if initialization_mapping_algorithm is not None:
        # The initialization map is built once at the old construction
        # boundary.  Reuse it only for its owner; every other method gets an
        # independent map so post-run telemetry cannot leak across methods.
        hom_maps[initialization_mapping_algorithm] = initial_hom_map

    reference = None
    reference_payload = {}
    init_point = None
    active_mapping_configs = {}
    visualization_hom_map = None
    if visualize_only:
        records = visual_state["records"]
        summaries = visual_state["summaries"]
        previous_metrics = visual_state["metrics"]
        stored_metadata = dict(visual_state["manifest"].get("metadata", {}) or {})
        stored_reference_objective = previous_metrics.get(
            "reference_objective",
            stored_metadata.get("reference_objective"),
        )
        if stored_reference_objective is not None:
            reference_payload = {
                "reference_label": previous_metrics.get(
                    "reference_label",
                    stored_metadata.get("reference_label"),
                ),
                "reference_objective": stored_reference_objective,
            }
        primary_summary = summaries[algorithms[0]]
        previous_result = visual_state["previous_result"]
        previous_objective = previous_result.get("objective")
        if previous_objective is None:
            previous_objective = primary_summary.get("final_objective")
        previous_feasible = previous_result.get("feasible")
        if previous_feasible is None:
            final_violation = primary_summary.get("final_violation")
            previous_feasible = final_violation is not None and final_violation <= 1e-5
        replay_metrics = {
            "nvar": int(problem.nvar),
            "problem": f"toy_{problem_type}",
            "seed": seed,
            **reference_payload,
            **previous_metrics,
        }
        previous_result = {
            **previous_result,
            "objective": previous_objective,
            "feasible": previous_feasible,
            "metrics": replay_metrics,
        }
        artifacts = visual_state["artifacts"]
        try:
            active_mapping_configs = read_method_mapping_configs(
                visual_state["manifest"],
                visual_state["stored_algorithms"],
                mapping_algorithms=_POLY_STAR_MAPPING_ALGORITHMS,
            )
        except RuntimeError:
            # Pre-schema records may be replayed for their x-space plots, but
            # their z-space map cannot be inferred safely.
            active_mapping_configs = {}
        active_hom_maps = _build_active_poly_star_maps(
            problem,
            problem_type=problem_type,
            mapping_configs=active_mapping_configs,
            runtime_device=runtime_device,
            runtime_dtype=runtime_dtype,
            template_hom_map=initial_hom_map,
        )
        visualization_hom_map = _select_poly_star_visualization_map(
            records,
            active_hom_maps,
            active_mapping_configs,
        )
    else:
        reference = solve_poly_star_toy_reference(
            problem_type,
            problem,
            reference_solver=reference_solver,
            reference_label=reference_label,
            reference_grid_size=reference_grid_size,
            reference_ipopt_solver=reference_ipopt_solver,
            reference_ipopt_options=reference_ipopt_options,
            reference_ipopt_num_starts=reference_ipopt_num_starts,
        )
        if reference is not None and reference.get("objective") is not None:
            reference_payload = {
                "reference_label": reference.get("label"),
                "reference_objective": float(reference["objective"]),
                "reference_solution": np.asarray(reference.get("solution"), dtype=float).reshape(-1).tolist(),
                "reference_violation": reference.get("violation"),
                "reference_status": reference.get("status"),
                "reference_runtime": reference.get("runtime"),
                "reference_solver_requested": reference.get("solver_requested"),
                "reference_solver_used": reference.get("solver_used"),
                "reference_solver_attempts": reference.get("solver_attempts"),
                "reference_solver_fallback_used": reference.get("solver_fallback_used"),
                "reference_solver_provenance": reference.get("solver_provenance"),
            }
        init_point = _resolve_toy_initial_point(
            problem,
            initial_hom_map,
            params["common"].get("initial_point_mode", "gauge_center"),
            seed=seed,
        )
        records = {}
        summaries = {}
        for algorithm in algorithms:
            hom_map = hom_maps.get(algorithm) if requires_hom_map(algorithm) else None
            result = run_algorithm(algorithm, problem, params, hom_map=hom_map, init_point=init_point)
            records[algorithm] = result
            summaries[algorithm] = summarize_run_record(
                result,
                reference_objective=reference_payload.get("reference_objective"),
                include_total_iter_time=True,
            )

        artifacts, _, records, summaries = save_incremental_comparison_artifacts(
            output_dir,
            records=records,
            summaries=summaries,
            algorithm_order=algorithms,
            run_identity=run_identity,
            algorithm_configs={
                algorithm: _active_poly_star_algorithm_config(params, algorithm)
                for algorithm in algorithms
            },
            manifest_metadata={
                "config_schema": _POLY_STAR_MAPPING_CONFIG_SCHEMA,
                "problem_family": f"toy_{problem_type}",
                "reference_label": reference_payload.get("reference_label"),
                "reference_objective": reference_payload.get("reference_objective"),
            },
        )
        active_algorithms = list(records)
        if output_dir is None:
            active_mapping_configs = {
                algorithm: copy.deepcopy(params["mapping_config"][algorithm])
                for algorithm in active_algorithms
                if algorithm in _POLY_STAR_MAPPING_ALGORITHMS
            }
        else:
            active_manifest = load_incremental_comparison_manifest(
                output_dir,
                expected_run_identity=run_identity,
            )
            active_mapping_configs = read_method_mapping_configs(
                active_manifest,
                active_algorithms,
                mapping_algorithms=_POLY_STAR_MAPPING_ALGORITHMS,
            )
        active_hom_maps = {
            algorithm: hom_maps[algorithm]
            for algorithm in active_mapping_configs
            if algorithm in hom_maps
            and params["mapping_config"].get(algorithm) == active_mapping_configs[algorithm]
        }
        active_hom_maps.update(
            _build_active_poly_star_maps(
                problem,
                problem_type=problem_type,
                mapping_configs={
                    algorithm: mapping
                    for algorithm, mapping in active_mapping_configs.items()
                    if algorithm not in active_hom_maps
                },
                runtime_device=runtime_device,
                runtime_dtype=runtime_dtype,
                template_hom_map=initial_hom_map,
            )
        )
        visualization_hom_map = _select_poly_star_visualization_map(
            records,
            active_hom_maps,
            active_mapping_configs,
        )
    if visualize and output_dir is not None:
        viz_artifacts = save_convex_2d_visualizations(
            problem=problem,
            records=records,
            algorithms=list(records),
            output_dir=output_dir,
            hom_map=visualization_hom_map,
            payload=reference_payload,
            prefix=f"toy_{problem_type}",
            include_individual=True,
            show_constraint_notation=show_constraint_notation,
            reference_label=reference_payload.get("reference_label"),
            violation_y_min=float(params["common"]["convergence_threshold"]),
        )
        artifacts = {**artifacts, **viz_artifacts}

    if visualize_only:
        payload = build_visualize_only_benchmark_payload(
            previous_result=previous_result,
            summaries=summaries,
            artifacts=artifacts,
            requested_algorithms=algorithms,
            algorithms=visual_state["stored_algorithms"],
            results_key="benchmarks",
        )
    else:
        primary = algorithms[0]
        payload = build_benchmark_payload(
            objective=summaries[primary]["final_objective"],
            feasible=summaries[primary]["final_violation"] <= 1e-5,
            artifacts=artifacts,
            algorithms=list(records.keys()),
            benchmarks=summaries,
            mapping_configs=active_mapping_configs,
            **reference_payload,
            nvar=int(problem.nvar),
            problem=f"toy_{problem_type}",
            seed=seed,
        )
    if return_context:
        return payload, {
            "problem": problem,
            "hom_map": initial_hom_map,
            "hom_maps": hom_maps,
            "reference": reference,
            "records": records,
            "summaries": summaries,
            "params": params,
            "initial_point": init_point,
        }
    return payload


__all__ = ["build_poly_star_toy_context", "poly_star_benchmark", "solve_poly_star_toy_reference"]

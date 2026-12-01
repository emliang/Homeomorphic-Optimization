"""Problem-specific oracle adapters used by first-order optimizers."""

from __future__ import annotations

from copy import deepcopy

from homopt.optim.alm.lagrangian import LagrangianOptimizer
from homopt.optim.core.tensors import _as_numpy_vector, _as_torch_row
from homopt.optim.solver_cache import _cached_exact_solver, _extract_exact_solution
from homopt.problems import ConvexOpt, LinearProblem, MaxCutSDP, PolyStarOpt, ProjProblem, ToyStarOpt
from homopt.solvers import solve_exact_result


def _resolve_oracle_configs(problem, params, *, oracle):
    """Keep iterative controls and CVXPY options specific to their routes."""

    subproblem_key = f"{oracle}_subproblem"
    solver_key = f"{oracle}_solver_config"
    convex = isinstance(problem, ConvexOpt)
    exact = convex or (oracle == "projection" and isinstance(problem, MaxCutSDP))
    if not exact and subproblem_key not in params:
        raise KeyError(f"The iterative oracle requires explicit {subproblem_key} config.")

    solver_config = params.get(solver_key)
    if solver_config is not None:
        if not convex:
            raise ValueError(f"{solver_key} is only supported for ConvexOpt problems.")
        if not isinstance(solver_config, dict):
            raise TypeError(f"{solver_key} must be a dictionary.")
        unknown = sorted(solver_config.keys() - {"solver_name", "solver_options", "time_limit_sec", "verbose"})
        if unknown:
            raise ValueError(f"Unsupported {solver_key} settings: {unknown}")
    return deepcopy(params.get(subproblem_key)), deepcopy(solver_config or {})


def _project_problem_point(owner, x_init, *, subproblem_params, device, dtype=None):
    """Project ``x_init`` onto ``owner.problem`` using the problem's registered oracle."""

    problem = owner.problem
    if isinstance(problem, ConvexOpt):
        solver = _cached_exact_solver(owner, "convex")
        x_proj = _extract_exact_solution(
            solve_exact_result(
                solver,
                "proj",
                _as_numpy_vector(x_init),
                **owner.projection_solver_config,
            )
        )
    elif isinstance(problem, MaxCutSDP):
        solver = _cached_exact_solver(owner, "maxcut")
        x_proj = _extract_exact_solution(
            solve_exact_result(solver, "proj", _as_numpy_vector(x_init))
        )
    elif isinstance(problem, (ToyStarOpt, PolyStarOpt)):
        proj_problem = ProjProblem(x_init, problem).to_device(x_init.device)
        lag_optimizer = LagrangianOptimizer(proj_problem, subproblem_params)
        x_proj = lag_optimizer.optimize(initial_point=x_init, verbose=False).final_decision
    else:
        raise ValueError(f"Projection is not implemented for {type(problem).__name__}")
    return _as_torch_row(x_proj, device=device, dtype=dtype or x_init.dtype)


def _linear_oracle_point(owner, x, grad, *, subproblem_params):
    """Return the linear minimization oracle point for ``owner.problem``."""

    problem = owner.problem
    if isinstance(problem, ConvexOpt):
        solver = _cached_exact_solver(owner, "convex")
        s = _extract_exact_solution(
            solve_exact_result(
                solver,
                "linear",
                _as_numpy_vector(x),
                _as_numpy_vector(grad),
                **owner.linearization_solver_config,
            )
        )
        return _as_torch_row(s, device=x.device, dtype=x.dtype)
    if isinstance(problem, ToyStarOpt):
        linearization_problem = LinearProblem(x, problem).to_device(x.device)
        lag_optimizer = LagrangianOptimizer(linearization_problem, subproblem_params)
        s = lag_optimizer.optimize(initial_point=x, verbose=False).final_decision
        return s
    raise ValueError(f"Linear oracle is not implemented for {type(problem).__name__}")


__all__ = ["_linear_oracle_point", "_project_problem_point"]

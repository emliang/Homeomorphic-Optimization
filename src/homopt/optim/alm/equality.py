"""Equality-constrained ALM wrapper around exact convex subproblem solves."""

from __future__ import annotations

import torch

from homopt.optim.base import FixedOptimizerBase
from homopt.optim.core.constraints import _constraint_residual, _constraint_violation_split, _is_better_candidate
from homopt.optim.core.penalty import (
    _dual_update_scale,
    _init_penalty_family_controls,
    _maybe_update_penalty,
)
from homopt.optim.core.result import OptimizerRunResult
from homopt.optim.core.tensors import (
    _as_numpy_vector,
    _as_problem_row,
    _problem_tensor_kwargs,
    _randn_problem_row,
)
from homopt.optim.core.verbose import write_iteration_row as _write_verbose_iteration_row
from homopt.optim.solver_cache import _cached_exact_solver, _extract_exact_solution
from homopt.solvers import solve_exact_result
from homopt.utils import synchronized_perf_counter


class EqualityConstrainedALMOptimizer(FixedOptimizerBase):
    """Outer ALM loop for equality constraints with exact convex subproblem solves."""

    def __init__(self, problem, params):
        super().__init__(problem=problem, params=params)
        self.max_running_time = params["max_running_time"]
        self.outer_iterations = params["outer_iterations"]
        self.convergence_threshold = params["convergence_threshold"]
        dual_dim = int(getattr(self.problem, "n_eq", 0))
        if dual_dim == 0:
            eq_cons = getattr(self.problem, "eq_cons", None)
            dual_dim = 0 if eq_cons is None else len(list(eq_cons))
        self.dual_var = torch.zeros(1, dual_dim, **_problem_tensor_kwargs(self.problem))
        _init_penalty_family_controls(self, params, proximal_coef_default=0.0)
        self.check_outer_objective_change = bool(params.get("check_outer_objective_change", True))
        self.verbose_interval = int(params.get("verbose_interval", 50))
        self.opt_type = params.get("opt_type", "ALM-EQ")
        # The equality baselines delegate their primal subproblem to CVXPY.
        # Keep those controls on the optimizer instance so every outer
        # iteration receives the same explicit solver contract.
        self.solver_options = dict(params.get("solver_options") or {})
        self.subproblem_time_limit_sec = params.get("subproblem_time_limit_sec")
        self.solver_verbose = bool(params.get("solver_verbose", False))

    def _eq_violation(self, x):
        residual = _constraint_residual(self.problem, x, equality_only=True)
        if residual.numel() == 0:
            return torch.zeros(1, 1, device=x.device, dtype=x.dtype)
        return residual.abs().max().view(1, -1)

    def _solve_subproblem(self, x, dual_state):
        solver = _cached_exact_solver(self, "convex")
        solve_config = {
            "solve_type": "eq_alm",
            "x_init": _as_numpy_vector(x),
            # ``ConvexSolver.solve_result`` owns the eq-ALM subproblem
            # semantics.  Express disabled outer controls as absent solver
            # terms instead of forwarding optimizer-only flags that it cannot
            # consume (and must not silently ignore).
            "dual_var": _as_numpy_vector(dual_state) if self.use_lagrangian else None,
            "penalty_coef": self.penalty_coef if self.use_penalty else None,
            "proximal_coef": self.proximal_coef if self.use_proximal else None,
            "solver_options": dict(self.solver_options),
            "time_limit_sec": self.subproblem_time_limit_sec,
            "verbose": self.solver_verbose,
        }
        result = solve_exact_result(solver, solve_config=solve_config)
        solution = _extract_exact_solution(result)
        return _as_problem_row(self.problem, solution), float(result.get("runtime_total", 0.0))

    def optimize(self, initial_point=None, verbose=False, seed=2025):
        if initial_point is None:
            x = _randn_problem_row(self.problem, self.problem.nvar, seed=seed)
        else:
            x = _as_problem_row(self.problem, initial_point)
        dual_state = self.dual_var
        objective = self.problem.objective_x(x)
        violation = self._eq_violation(x)
        decision_rows = [x.detach().clone()]
        objective_rows = [objective.detach().view(1, -1)]
        violation_rows = [violation.detach().view(1, -1)]
        per_iter_time = []
        solver_iter_time = []
        penalty_violation = violation.detach()
        previous_objective = objective.detach()
        best_x = x.detach().clone()
        best_objective = float(objective.detach().reshape(-1).mean().item())
        best_violation = float(violation.detach().reshape(-1).max().item())
        best_iteration = 0
        printed_verbose_header = False
        start_time = synchronized_perf_counter(self.device)

        for outer_iter in range(self.outer_iterations):
            if synchronized_perf_counter(self.device) - start_time > self.max_running_time:
                break
            iter_start = synchronized_perf_counter(self.device)
            x_next, solver_time = self._solve_subproblem(x, dual_state)
            solver_iter_time.append(solver_time)
            objective_next = self.problem.objective_x(x_next)
            violation_next = self._eq_violation(x_next)
            decision_rows.append(x_next.detach().clone())
            objective_rows.append(objective_next.detach().view(1, -1))
            violation_rows.append(violation_next.detach().view(1, -1))
            if self.use_lagrangian:
                residual = _constraint_residual(self.problem, x_next, equality_only=True)
                dual_state = dual_state + _dual_update_scale(self) * residual
            penalty_violation = _maybe_update_penalty(self, penalty_violation, violation_next)
            dual_state = torch.clamp(dual_state, min=-self.max_dual, max=self.max_dual)
            iter_time = synchronized_perf_counter(self.device) - iter_start
            per_iter_time.append(iter_time)
            split_next = _constraint_violation_split(self.problem, x_next)
            printed_verbose_header = _write_verbose_iteration_row(
                print,
                enabled=verbose,
                printed_header=printed_verbose_header,
                iteration=outer_iter,
                interval=self.verbose_interval,
                eval_payload={
                    "objective": objective_next,
                    **split_next,
                },
                learning_rate=None,
                dual_state=dual_state,
                penalty=self.penalty_coef,
                iter_time=iter_time,
            )
            objective_change = torch.abs(objective_next - previous_objective).max()
            previous_objective = objective_next.detach()
            x = x_next
            candidate_objective = float(objective_next.detach().reshape(-1).mean().item())
            candidate_violation = float(violation_next.detach().reshape(-1).max().item())
            if _is_better_candidate(candidate_violation, candidate_objective, best_violation, best_objective):
                best_x = x_next.detach().clone()
                best_objective = candidate_objective
                best_violation = candidate_violation
                best_iteration = len(objective_rows) - 1
            objective_ready = (not self.check_outer_objective_change) or objective_change < self.convergence_threshold
            if violation_next < self.convergence_threshold and objective_ready:
                break

        returned_best_point = bool(self.return_best_violation)
        x_returned = best_x if returned_best_point else x
        return OptimizerRunResult(
            final_decision=x_returned,
            decision_trajectory=torch.cat(decision_rows, dim=0),
            objective_trajectory=torch.cat(objective_rows, dim=0).view(-1),
            violation_trajectory=torch.cat(violation_rows, dim=0).view(-1),
            per_iter_time=per_iter_time,
            extra_metrics={
                "solver_iter_time": list(solver_iter_time),
                "eq_violation_traj": torch.cat(violation_rows, dim=0).view(-1).detach().cpu().numpy(),
                "ineq_violation_traj": torch.zeros_like(
                    torch.cat(violation_rows, dim=0).view(-1)
                ).detach().cpu().numpy(),
                "returned_point_kind": "best_canonical_violation" if returned_best_point else "final",
                "returned_point_selection_metric": (
                    "canonical_equality_violation_then_objective" if returned_best_point else None
                ),
                "returned_point_iteration": (
                    int(best_iteration) if returned_best_point else int(len(objective_rows) - 1)
                ),
            },
        )


__all__ = ["EqualityConstrainedALMOptimizer"]

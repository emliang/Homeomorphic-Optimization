"""Exact NLP reference solvers for SOS-polynomial convex benchmarks."""

from __future__ import annotations

from time import perf_counter

import numpy as np
import torch

from homopt.solvers.common import _normalized_exact_solver_result
from homopt.solvers.pyomo import PYOMO_AVAILABLE, PYOMO_NLP_SOLVER, pyo


DEFAULT_SOS_POLYNOMIAL_IPOPT_OPTIONS = {
    "tol": 1e-9,
    "acceptable_tol": 1e-8,
    "max_iter": 1000,
    "print_level": 0,
    "sb": "yes",
    "mu_strategy": "adaptive",
    "nlp_scaling_method": "gradient-based",
}


class SOSPolynomialIPOPTSolver:
    """IPOPT reference for fixed SOS-polynomial gauge benchmarks.

    The source problem deliberately keeps its constraint in a matrix-free
    form for scalable gauge evaluations.  This solver materializes the two
    positive-definite quadratic forms only for a small exact-reference solve.
    It accepts the inequality-only Hom-PGD instance and its linear-equality
    Hom-ALM counterpart; the latter adds every declared equality directly to
    the Pyomo model.
    """

    def __init__(self, problem):
        family = getattr(problem, "prob_para", {}).get("family")
        variant = getattr(problem, "prob_para", {}).get("variant")
        if family != "convex_sos_polynomial_gauge" or variant not in {"inequality", "equality"}:
            raise TypeError(
                "SOSPolynomialIPOPTSolver requires a ConvexSOSPolynomialGaugeProblem "
                "or ConvexSOSPolynomialGaugeEqProblem."
            )
        if not callable(getattr(problem, "quadratic_form_matrix", None)):
            raise TypeError("SOS polynomial problem must expose quadratic_form_matrix(degree).")
        self.problem = problem

    def _initial_point(self, x_init):
        if x_init is None:
            x_init = self.problem.x_center
        point = np.asarray(torch.as_tensor(x_init).detach().cpu(), dtype=float).reshape(-1)
        if point.size != int(self.problem.nvar):
            raise ValueError(
                f"x_init must contain {self.problem.nvar} entries, got shape {np.asarray(x_init).shape}."
            )
        return point

    def _build_model(self, x_init=None):
        if not PYOMO_AVAILABLE or pyo is None:
            raise RuntimeError("Pyomo is required for SOSPolynomialIPOPTSolver.")

        problem = self.problem
        nvar = int(problem.nvar)
        h4 = problem.quadratic_form_matrix(4).detach().cpu().numpy()
        h6 = problem.quadratic_form_matrix(6).detach().cpu().numpy()
        target = problem.target.detach().cpu().numpy()
        initial = self._initial_point(x_init)

        model = pyo.ConcreteModel()
        model.indices = pyo.RangeSet(0, nvar - 1)
        model.x = pyo.Var(model.indices, domain=pyo.Reals)
        for index, value in enumerate(initial):
            model.x[index].set_value(float(value))

        model.objective = pyo.Objective(
            expr=0.5 * sum((model.x[index] - float(target[index])) ** 2 for index in range(nvar)),
            sense=pyo.minimize,
        )
        n_sos_constraints = int(getattr(problem, "n_sos_constraints", getattr(problem, "ncon", 1)))
        centers = problem.constraint_centers.detach().cpu().numpy()
        levels = problem.constraint_levels.detach().cpu().numpy().reshape(-1)
        if centers.shape != (n_sos_constraints, nvar) or levels.shape != (n_sos_constraints,):
            raise ValueError(
                "SOS polynomial constraint data must have shapes "
                f"constraint_centers=({n_sos_constraints}, {nvar}) and "
                f"constraint_levels=({n_sos_constraints},), got {centers.shape} and {levels.shape}."
            )
        model.sos_polynomial_constraints = pyo.ConstraintList()
        for constraint_index in range(n_sos_constraints):
            shifted = {
                index: model.x[index] - float(centers[constraint_index, index])
                for index in range(nvar)
            }
            q4 = sum(
                float(h4[row, col]) * shifted[row] * shifted[col]
                for row in range(nvar)
                for col in range(nvar)
            )
            q6 = sum(
                float(h6[row, col]) * shifted[row] * shifted[col]
                for row in range(nvar)
                for col in range(nvar)
            )
            model.sos_polynomial_constraints.add(
                float(problem.quadratic_weight) * sum(shifted[index] ** 2 for index in range(nvar))
                + float(problem.quartic_weight) * q4**2
                + float(problem.sextic_weight) * q6**3
                <= float(levels[constraint_index])
            )
        n_eq = int(getattr(problem, "n_eq", 0))
        if n_eq:
            a_eq = problem.A_eq.detach().cpu().numpy()
            b_eq = problem.b_eq.detach().cpu().numpy().reshape(-1)
            if a_eq.shape != (n_eq, nvar) or b_eq.shape != (n_eq,):
                raise ValueError(
                    "SOS polynomial equality data must have shapes "
                    f"A_eq=({n_eq}, {nvar}) and b_eq=({n_eq},), got "
                    f"{a_eq.shape} and {b_eq.shape}."
                )
            model.equality_constraints = pyo.ConstraintList()
            for row in range(n_eq):
                model.equality_constraints.add(
                    sum(float(a_eq[row, index]) * model.x[index] for index in range(nvar)) == float(b_eq[row])
                )
        return model

    def solve_result(
        self,
        x_init=None,
        *,
        solver=PYOMO_NLP_SOLVER,
        solver_options=None,
        tee=False,
        feasibility_tol=1e-6,
    ):
        """Solve the benchmark NLP and return the common exact-solver schema."""

        start = perf_counter()
        solver_name = str(solver)
        feasibility_tol = float(feasibility_tol)
        if feasibility_tol < 0:
            raise ValueError("feasibility_tol must be nonnegative.")
        if not PYOMO_AVAILABLE or pyo is None:
            return _normalized_exact_solver_result(
                status=f"{solver_name}_unavailable",
                runtime_total=perf_counter() - start,
                feasible=False,
                extras={"solver": solver_name, "reason": "pyomo_unavailable"},
            )

        optimizer = pyo.SolverFactory(solver_name)
        if not optimizer.available(exception_flag=False):
            return _normalized_exact_solver_result(
                status=f"{solver_name}_unavailable",
                runtime_total=perf_counter() - start,
                feasible=False,
                extras={"solver": solver_name, "reason": "solver_unavailable"},
            )

        options = dict(DEFAULT_SOS_POLYNOMIAL_IPOPT_OPTIONS)
        options.update(dict(solver_options or {}))
        for key, value in options.items():
            optimizer.options[key] = value

        try:
            model = self._build_model(x_init=x_init)
            result = optimizer.solve(model, tee=bool(tee))
            solution = np.asarray(
                [[pyo.value(model.x[index]) for index in range(int(self.problem.nvar))]],
                dtype=float,
            )
        except Exception as exc:  # Solver backends expose heterogeneous exception types.
            return _normalized_exact_solver_result(
                status=f"{solver_name}_error",
                runtime_total=perf_counter() - start,
                feasible=False,
                extras={
                    "solver": solver_name,
                    "solver_options": options,
                    "error": f"{type(exc).__name__}: {exc}",
                },
            )

        x_tensor = torch.as_tensor(solution, device=self.problem.device, dtype=self.problem.dtype)
        objective = float(self.problem.objective_x(x_tensor).detach().reshape(-1)[0].cpu().item())
        inequality_residual = self.problem.general_convex_constraint_x(x_tensor)
        inequality_violation = float(torch.clamp(inequality_residual, min=0.0).max().detach().cpu().item())
        if int(getattr(self.problem, "n_eq", 0)):
            equality_residual = self.problem.eq_constraint_x(x_tensor)
            equality_violation = float(equality_residual.abs().max().detach().cpu().item())
        else:
            equality_violation = 0.0
        violation = max(inequality_violation, equality_violation)
        pyomo_status = str(result.solver.status)
        termination_condition = str(result.solver.termination_condition)
        is_optimal = pyomo_status.lower() == "ok" and termination_condition.lower() == "optimal"
        status = "optimal" if is_optimal else f"{pyomo_status}:{termination_condition}"
        return _normalized_exact_solver_result(
            solution=solution,
            status=status,
            objective=objective,
            runtime_total=perf_counter() - start,
            violation=violation,
            feasible=violation <= feasibility_tol,
            extras={
                "solver": solver_name,
                "solver_options": options,
                "pyomo_status": pyomo_status,
                "termination_condition": termination_condition,
                "optimal_termination": is_optimal,
                "inequality_violation": inequality_violation,
                "equality_violation": equality_violation,
            },
        )


__all__ = ["DEFAULT_SOS_POLYNOMIAL_IPOPT_OPTIONS", "SOSPolynomialIPOPTSolver"]

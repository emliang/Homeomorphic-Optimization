"""INN latent-space optimization routines."""

from __future__ import annotations

import torch

from homopt.learning.bisection import homeomorphic_bisection
from homopt.models.inn import (
    _embed_condition_if_available,
    _forward_with_condition,
)
from homopt.optim.base import ParametricOptimizerBase
from homopt.optim.core.config import _build_update_backend, _validate_stepsize_rule
from homopt.optim.core.result import ParametricOptimizerRunResult
from homopt.optim.first_order.loop import run_first_order_loop


def _row_max_violation(value, *, batch_size, device, dtype):
    """Normalize a per-constraint residual tensor to one value per row."""

    if not torch.is_tensor(value):
        value = torch.as_tensor(value, device=device, dtype=dtype)
    else:
        value = value.to(device=device, dtype=dtype)
    if value.ndim == 0:
        return value.expand(batch_size)
    if value.shape[0] != batch_size:
        raise ValueError(
            "Expected one feasibility value per input row; "
            f"got leading dimension {value.shape[0]} for batch size {batch_size}."
        )
    return value.reshape(batch_size, -1).amax(dim=1)


def _check_feasibility_violation(data, input_params, y):
    """Return the maximum checked constraint residual for every batch row."""

    check_feasibility = getattr(data, "check_feasibility", None)
    if callable(check_feasibility):
        residual = check_feasibility(input_params, y)
    else:
        residual = data.violations(input_params, y)
    violation = _row_max_violation(
        residual,
        batch_size=y.shape[0],
        device=y.device,
        dtype=y.dtype,
    )
    return torch.clamp(violation, min=0.0)


def _needs_feasibility_repair(violation, tolerance):
    return ~torch.isfinite(violation) | (violation > float(tolerance))


def _retain_lower_violation_state(current_state, candidate_state, current_violation, candidate_violation):
    """Keep the lower-violation state when no verified bisection bracket exists."""

    keep_candidate = torch.isfinite(candidate_violation) & (
        ~torch.isfinite(current_violation) | (candidate_violation < current_violation)
    )
    return torch.where(keep_candidate.view(-1, 1), candidate_state, current_state)


class INNPGDOptimizer(ParametricOptimizerBase):
    """Latent-space PGD for batches from a parametric problem family."""

    name = "INN-PGD"

    def __init__(self, problem, params=None, model=None):
        if params is None:
            raise TypeError("INNPGDOptimizer requires explicit optimizer params.")
        super().__init__(problem=problem, params=params, model=model)
        self._init_optimization_params(self.params)
        model_param = next(self.model.parameters(), None) if self.model is not None else None
        self.device = self.problem.device if hasattr(self.problem, 'device') else (
            model_param.device if model_param is not None else torch.device('cpu')
        )
        self.dtype = getattr(self.problem, 'dtype', None)
        if self.dtype is None:
            self.dtype = model_param.dtype if model_param is not None else torch.get_default_dtype()

    def _init_optimization_params(self, params):
        retired_keys = sorted(set(params).intersection({'feasibility_eps', 'proj_eps'}))
        if retired_keys:
            raise ValueError(
                "Retired INN-PGD projection key(s) "
                f"{retired_keys}: use projection_convergence_tol and "
                "projection_feasibility_tol."
            )
        self.learning_rate = params.get('learning_rate', 0.001)
        self.max_iterations = params.get('max_iterations', 200)
        self.max_running_time = params.get('max_running_time', 300)
        self.convergence_threshold = params.get('convergence_threshold', 1e-6)
        self.lr_decay = params.get('lr_decay', 0.9)
        self.min_lr = params['min_lr']
        self.verbose_interval = int(params.get('verbose_interval', 50))
        self.projection_convergence_tol = params.get('projection_convergence_tol', 1e-5)
        self.proj_max_steps = params.get('proj_max_steps', 20)
        self.proj_step_size = params.get('step_size', 0.5)
        self.projection_feasibility_tol = params.get('projection_feasibility_tol', 1e-5)
        self.opt_type = str(params.get('opt', 'gd')).strip().lower()
        self.momentum = params.get('momentum', 0.0)
        # Validate the requested optimizer at construction time.  Previously
        # every value other than exactly ``"gd"`` silently selected Adam.
        _build_update_backend(self.opt_type, momentum=self.momentum)
        self.stepsize_rule = _validate_stepsize_rule(params.get('stepsize_rule', 'constant'))
        self.convergence_metric = params.get('convergence_metric', 'objective_change')
        self.objective_change_threshold = params.get(
            'objective_change_threshold',
            self.convergence_threshold,
        )
        self.min_iterations = int(params.get('min_iterations', 1))
        self.track_decisions = bool(params.get("track_decisions", self.problem.nvar == 2))

    def optimize(self, initial_point=None, verbose=False, seed=2025, input_params=None, objective_params=None):
        del seed
        if self.model is None:
            raise ValueError('INN model must be provided for INNPGDOptimizer')
        if input_params is None:
            raise ValueError('input_params must be provided for INN optimization')
        self.model.eval()
        input_params = input_params.to(device=self.device, dtype=self.dtype)
        if objective_params is not None:
            objective_params = objective_params.to(device=self.device, dtype=self.dtype)
        opt = _build_update_backend(self.opt_type, momentum=self.momentum)
        learning_rate = self.learning_rate
        batch_size = input_params.shape[0]
        should_track_traj = self.track_decisions
        model_forward = self.model
        scale = self.problem.scale
        complete_partial = self.problem.complete_partial
        violations_fn = self.problem.violations
        condition_emb = _embed_condition_if_available(model_forward, input_params, batch_size, detach=True)

        def _forward_to_full(z_tensor):
            u_tensor = _forward_with_condition(model_forward, z_tensor, input_params, condition_emb)
            y_partial_tensor = scale(input_params, u_tensor)
            return complete_partial(input_params, y_partial_tensor)

        def _objective_value(y_full):
            return self.problem.objective_xy(
                input_params,
                y_full,
                objective_batch=objective_params,
            ).reshape(-1)

        if initial_point is None:
            z = torch.zeros(batch_size, self.problem.nvar, device=self.device, dtype=self.dtype)
        else:
            z = torch.as_tensor(initial_point, dtype=self.dtype, device=self.device).view(batch_size, -1)
        z.requires_grad_(True)
        with torch.inference_mode():
            y_current = _forward_to_full(z)
            initial_violation = _check_feasibility_violation(self.problem, input_params, y_current)
            initial_eval = {
                "objective": _objective_value(y_current),
                "violation": initial_violation,
                "eq_violation": torch.zeros(batch_size, device=self.device, dtype=self.dtype),
                "ineq_violation": initial_violation,
                "decision": y_current,
                "latent_trajectory": z,
            }

        def _compute_gradient(z_state, prev_state, iteration):
            del prev_state, iteration
            z_state = z_state.detach().requires_grad_(True)
            u_mapped = _forward_with_condition(model_forward, z_state, input_params, condition_emb)
            y_partial = scale(input_params, u_mapped)
            y_full = complete_partial(input_params, y_partial)
            objective = _objective_value(y_full)
            grad = torch.autograd.grad(objective.sum(), z_state)[0]
            return grad

        def _apply_step(z_state, update, lr, prev_state, iteration):
            del prev_state, iteration
            z_update = z_state - lr * update
            with torch.inference_mode():
                y_update = _forward_to_full(z_update)
                check_feasibility = getattr(self.problem, "check_feasibility", None)
                if callable(check_feasibility):
                    candidate_violation = _check_feasibility_violation(self.problem, input_params, y_update)
                else:
                    candidate_violation = _row_max_violation(
                        violations_fn(input_params, y_update),
                        batch_size=batch_size,
                        device=z_update.device,
                        dtype=z_update.dtype,
                    )
                repair_mask = _needs_feasibility_repair(candidate_violation, self.projection_feasibility_tol)
                if not bool(torch.any(repair_mask)):
                    z_proj = z_update
                else:
                    y_current = _forward_to_full(z_state)
                    if callable(check_feasibility):
                        current_violation = _check_feasibility_violation(self.problem, input_params, y_current)
                        current_feasible = ~_needs_feasibility_repair(
                            current_violation,
                            self.projection_feasibility_tol,
                        )
                    else:
                        current_violation = _row_max_violation(
                            violations_fn(input_params, y_current),
                            batch_size=batch_size,
                            device=z_state.device,
                            dtype=z_state.dtype,
                        )
                        # Without check_feasibility, no anchor is verified for
                        # homeomorphic_bisection, so retain the lower-violation state.
                        current_feasible = torch.zeros_like(repair_mask)
                    z_proj = z_update.detach().clone()
                    project_mask = repair_mask & current_feasible
                    if bool(torch.any(project_mask)):
                        # Recompute the condition embedding for the selected rows;
                        # a full-batch embedding cannot be reused after masking.
                        z_projected, _ = self._homeomorphic_bisection(
                            z_update[project_mask],
                            input_params[project_mask],
                            feasible_anchor=z_state[project_mask],
                        )
                        z_proj[project_mask] = z_projected
                    unbracketed_mask = repair_mask & ~current_feasible
                    if bool(torch.any(unbracketed_mask)):
                        z_proj[unbracketed_mask] = _retain_lower_violation_state(
                            z_state[unbracketed_mask],
                            z_update[unbracketed_mask],
                            current_violation[unbracketed_mask],
                            candidate_violation[unbracketed_mask],
                        )
            return z_proj.detach().clone()

        def _evaluate_state(z_state):
            with torch.inference_mode():
                y_eval = _forward_to_full(z_state)
                violation = _check_feasibility_violation(self.problem, input_params, y_eval)
                return {
                    "objective": _objective_value(y_eval),
                    "violation": violation,
                    "eq_violation": torch.zeros_like(violation),
                    "ineq_violation": violation,
                    "decision": y_eval,
                    "latent_trajectory": z_state,
                }

        z, payload, learning_rate = run_first_order_loop(
            initial_state=z,
            initial_eval=initial_eval,
            update_backend=opt,
            compute_gradient=_compute_gradient,
            apply_step=_apply_step,
            evaluate_state=_evaluate_state,
            max_iterations=self.max_iterations,
            max_running_time=self.max_running_time,
            initial_learning_rate=learning_rate,
            stepsize_rule=self.stepsize_rule,
            lr_decay=self.lr_decay,
            min_lr=self.min_lr,
            convergence_threshold=self.convergence_threshold,
            verbose=verbose,
            verbose_interval=self.verbose_interval,
            progress_disable=not verbose,
            track_decisions=should_track_traj,
            extra_track_names=("latent_trajectory",),
            convergence_metric=self.convergence_metric,
            objective_change_threshold=self.objective_change_threshold,
            min_iterations=self.min_iterations,
            require_feasible_for_objective_change=True,
        )
        with torch.inference_mode():
            y_opt = _forward_to_full(z)
        return ParametricOptimizerRunResult(
            final_decision=y_opt,
            decision_trajectory=payload["decision_trajectory"],
            latent_trajectory=payload["latent_trajectory"],
            objective_trajectory=payload["objective_traj"],
            violation_trajectory=payload["violation_traj"],
            per_iter_time=payload["per_iter_time"],
        )

    def _homeomorphic_bisection(self, z_infeasible, input_params, condition_emb=None, feasible_anchor=None):
        args = {
            'proj_max_steps': self.proj_max_steps,
            'proj_eps': self.projection_feasibility_tol,
            'step_size': self.proj_step_size,
        }
        return homeomorphic_bisection(
            self.model,
            self.problem,
            z_infeasible,
            input_params,
            args,
            self.projection_convergence_tol,
            condition_emb=condition_emb,
            feasible_anchor=feasible_anchor,
        )


__all__ = ["INNPGDOptimizer"]

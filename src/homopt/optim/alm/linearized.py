"""One-step proximal linearized augmented-Lagrangian optimizer.

This module deliberately implements the project-specific ``Linearized-ALM``
variant, rather than the LALM algorithm of Xu (2021).  It retains HomOPT's
existing augmented-Lagrangian gradient kernel and its penalty/dual-update
semantics, while replacing the ALM inner solve with exactly one proximal
gradient primal update per outer iteration.
"""

from __future__ import annotations

import math
from functools import partial

import torch

from homopt.optim.alm.penalty_loop import run_penalty_outer_loop
from homopt.optim.base import FixedOptimizerBase
from homopt.optim.core.config import (
    _resolve_penalty_lr_decays,
    _resolve_penalty_min_lrs,
    _resolve_penalty_stepsize_rules,
)
from homopt.optim.core.constraints import (
    _CONSTRAINT_SPLIT_TRACK_NAMES,
    _constraint_layout,
    _constraint_residual,
    _constraint_violation,
    _constraint_violation_split,
    _evaluate_fixed_problem_state,
    resolve_lagrangian_constraint_channel,
)
from homopt.optim.core.penalty import (
    _build_penalty_outer_learning_rate_callback,
    _clamp_dual_state,
    _dual_update_scale,
    _init_penalty_family_controls,
    _maybe_update_penalty,
)
from homopt.optim.core.result import (
    OptimizerRunResult,
    payload_trajectory_metrics,
)
from homopt.optim.core.tensors import _as_problem_row, _problem_tensor_kwargs, _randn_problem_row
from homopt.problems import LinearProblem, ProjProblem
from homopt.utils import supports_keyword


class LinearizedALMOptimizer(FixedOptimizerBase):
    """ALM with one raw-gradient proximal primal update per outer iteration.

    The problem contract adds a primal proximal oracle::

        proximal_x(candidate, step_size=None) -> torch.Tensor

    ``candidate`` is the raw-gradient point ``x - step_size * grad``.  The
    oracle must return a tensor with the same shape, device, and dtype.  The
    optional ``step_size`` keyword lets a general proximal operator implement
    ``prox_{step_size h}``; a one-argument projection oracle is also accepted.

    In the initial convex benchmarks, ``proximal_x`` is the box projection.
    Bound residuals remain in the inherited ALM kernel intentionally, so this
    is a primal safeguard and not a change to the project's constraint model.
    """

    name = "linearized-alm"

    def __init__(self, problem, params):
        normalized_params = self._validate_linearized_params(params)
        super().__init__(problem=problem, params=normalized_params)
        self._proximal_x, self._proximal_x_supports_step_size = self._resolve_proximal_x(self.problem)
        self._init_optimization_params(normalized_params)

        # A raw Lagrangian-gradient gap is not a valid stationarity measure at
        # a hard-prox boundary.  The loop records and tests the proximal-gradient
        # mapping instead, without an additional proximal-oracle call.
        self._current_proximal_gradient_mapping = None

    def _init_optimization_params(self, params):
        """Initialize only the ALM controls used by this one-step method."""

        self.max_running_time = params["max_running_time"]
        self.learning_rate = params["learning_rate"]
        self.outer_iterations = params["outer_iterations"]
        self.convergence_threshold = params["convergence_threshold"]
        self.outer_lr_decay, _ = _resolve_penalty_lr_decays(params)
        self.min_lr, _ = _resolve_penalty_min_lrs(params)
        self.outer_stepsize_rule, _ = _resolve_penalty_stepsize_rules(params)
        dual_dim, self.dual_ineq_cons, self.dual_eq_cons = _constraint_layout(self.problem)
        self.dual_var = torch.zeros(1, dual_dim, **_problem_tensor_kwargs(self.problem))
        _init_penalty_family_controls(self, params, proximal_coef_default=0.0)

        lagrangian_channel = resolve_lagrangian_constraint_channel(self.problem, params)
        self._lagrangian_constraint_x = lagrangian_channel["residual_fn"]
        self.lagrangian_constraint_surrogate = lagrangian_channel["name"]
        self.lagrangian_constraint_metadata = lagrangian_channel["metadata"]

        self._gradient_lagrangian_x = getattr(self.problem, "gradient_lagrangian_x", None)
        if not callable(self._gradient_lagrangian_x):
            raise TypeError(
                "LinearizedALMOptimizer requires problem.gradient_lagrangian_x(x, dual_var, ...)."
            )
        self._grad_supports_penalty = supports_keyword(self._gradient_lagrangian_x, "penalty_coef")
        self._grad_supports_proximal = supports_keyword(self._gradient_lagrangian_x, "proximal_coef")
        self._grad_supports_x_outer = supports_keyword(self._gradient_lagrangian_x, "x_outer")
        self._grad_supports_lagrangian_constraint = supports_keyword(
            self._gradient_lagrangian_x,
            "lagrangian_constraint",
        )

    def _lagrangian_residual(self, x):
        return _constraint_residual(
            self.problem,
            x,
            residual_fn=self._lagrangian_constraint_x,
        )

    def _lagrangian_violation(self, x):
        return _constraint_violation(
            self.problem,
            x,
            residual_fn=self._lagrangian_constraint_x,
        )

    def _lagrangian_violation_split(self, x):
        return _constraint_violation_split(
            self.problem,
            x,
            residual_fn=self._lagrangian_constraint_x,
        )

    def gradient_lagrangian(self, x, dual_var):
        """Evaluate HomOPT's existing x-space augmented-Lagrangian gradient."""

        kwargs = {}
        if self._grad_supports_penalty:
            kwargs["penalty_coef"] = self.penalty_coef
        if self._grad_supports_proximal:
            kwargs["proximal_coef"] = None
        if self._grad_supports_x_outer:
            kwargs["x_outer"] = None
        if self._grad_supports_lagrangian_constraint:
            kwargs["lagrangian_constraint"] = self._lagrangian_constraint_x
        return self._gradient_lagrangian_x(x, dual_var, **kwargs)

    @staticmethod
    def _validate_linearized_params(params):
        """Normalize inherited controls and reject incompatible ALM semantics."""

        normalized = dict(params)

        required_flags = {
            "use_lagrangian": True,
            "use_penalty": True,
            "use_proximal": False,
        }
        for name, expected in required_flags.items():
            actual = bool(normalized.get(name, expected))
            if actual != expected:
                raise ValueError(
                    "LinearizedALMOptimizer requires "
                    f"{name}={expected!r}; its only proximal term is problem.proximal_x."
                )
            normalized[name] = expected

        unsupported_legacy_keys = sorted(
            key
            for key in normalized
            if key.startswith("inner_")
            or key in {
                "proximal_coef",
                "proximal_space",
                "lagrangian_gradient",
                "check_first_order_lagrangian_gap",
                "first_order_lagrangian_gap_threshold",
            }
        )
        if unsupported_legacy_keys:
            raise ValueError(
                "LinearizedALMOptimizer does not accept no-op legacy controls: "
                f"{unsupported_legacy_keys}. It has exactly one problem-owned proximal primal step."
            )

        # This variant is specifically a single raw proximal-gradient step.
        # Reject knobs whose nondefault values would imply a different primal
        # method instead of silently discarding them.
        if normalized.get("opt", "gd") != "gd":
            raise ValueError("LinearizedALMOptimizer requires opt='gd' for a raw gradient direction.")
        normalized["opt"] = "gd"

        if float(normalized.get("momentum", 0.0)) != 0.0:
            raise ValueError("LinearizedALMOptimizer requires momentum=0.0.")
        normalized["momentum"] = 0.0

        acceleration_method = str(normalized.get("acceleration_method", "none")).strip().lower()
        if acceleration_method != "none":
            raise ValueError("LinearizedALMOptimizer requires acceleration_method='none'.")
        normalized["acceleration_method"] = "none"
        if normalized.get("acceleration_space", "x") != "x":
            raise ValueError("LinearizedALMOptimizer requires acceleration_space='x'.")
        normalized["acceleration_space"] = "x"

        return normalized

    @staticmethod
    def _resolve_proximal_x(problem):
        proximal_x = getattr(problem, "proximal_x", None)
        if not callable(proximal_x):
            raise TypeError(
                "LinearizedALMOptimizer requires problem.proximal_x(candidate, step_size=None). "
                "Implement a same-shape x-space proximal/projection oracle on the problem."
            )
        return proximal_x, supports_keyword(proximal_x, "step_size")

    def _apply_proximal_x(self, candidate, *, step_size):
        if self._proximal_x_supports_step_size:
            next_x = self._proximal_x(candidate, step_size=step_size)
        else:
            next_x = self._proximal_x(candidate)

        if not torch.is_tensor(next_x):
            raise TypeError(
                "problem.proximal_x must return a torch.Tensor with the same shape, device, and dtype as candidate."
            )
        if next_x.shape != candidate.shape:
            raise ValueError(
                "problem.proximal_x returned shape "
                f"{tuple(next_x.shape)}, expected {tuple(candidate.shape)}."
            )
        if next_x.device != candidate.device:
            raise ValueError(
                "problem.proximal_x must preserve the candidate device "
                f"({candidate.device}), got {next_x.device}."
            )
        if next_x.dtype != candidate.dtype:
            raise TypeError(
                "problem.proximal_x must preserve the candidate dtype "
                f"({candidate.dtype}), got {next_x.dtype}."
            )
        if not torch.isfinite(next_x).all():
            raise FloatingPointError("problem.proximal_x returned a non-finite primal point.")
        return next_x.detach()

    @staticmethod
    def _validated_step_size(value):
        step_size = float(value)
        if not math.isfinite(step_size) or step_size <= 0.0:
            raise ValueError(
                "LinearizedALMOptimizer requires a finite positive effective learning_rate for each proximal step."
            )
        return step_size

    def optimize(self, initial_point=None, verbose=False, seed=2025):
        if initial_point is None:
            x = _randn_problem_row(self.problem, self.problem.nvar, seed=seed)
        else:
            x = _as_problem_row(self.problem, initial_point)

        dual_state = self.dual_var
        penalty_violation = self._lagrangian_violation(x)
        initial_split = self._lagrangian_violation_split(x)
        initial_eval = {
            "objective": self.problem.objective_x(x),
            "violation": self._lagrangian_violation(x),
            "decision": x,
            **initial_split,
        }

        def _run_one_proximal_step(x_current, dual_state, outer_lr, outer_iter):
            del outer_iter
            step_size = self._validated_step_size(outer_lr)
            gradient = self.gradient_lagrangian(x_current, dual_state)
            candidate = x_current - step_size * gradient
            x_next = self._apply_proximal_x(candidate, step_size=step_size)
            proximal_gradient_mapping = torch.linalg.vector_norm(
                x_next - x_current,
                ord=2,
                dim=-1,
            ) / step_size
            self._current_proximal_gradient_mapping = proximal_gradient_mapping
            return x_next, proximal_gradient_mapping, 1

        evaluate_state = partial(
            _evaluate_fixed_problem_state,
            self.problem,
            residual_fn=self._lagrangian_constraint_x,
        )
        canonical_selection_eval = partial(_evaluate_fixed_problem_state, self.problem)

        def _augment_eval_payload(x_state, dual_state, eval_payload):
            del x_state, dual_state, eval_payload
            return {"proximal_gradient_mapping": self._current_proximal_gradient_mapping}

        def _should_stop(eval_payload, error, outer_iter):
            del outer_iter
            return eval_payload["violation"] < self.convergence_threshold and error < self.convergence_threshold

        def _update_dual_state(dual_state, x_state, outer_iter):
            nonlocal penalty_violation
            del outer_iter
            residual = self._lagrangian_residual(x_state)
            dual_state = dual_state + _dual_update_scale(self) * residual
            current_penalty_violation = self._lagrangian_violation(x_state)
            penalty_violation = _maybe_update_penalty(self, penalty_violation, current_penalty_violation)
            return _clamp_dual_state(
                dual_state,
                max_dual=self.max_dual,
                eq_cons=self.dual_eq_cons,
                ineq_cons=self.dual_ineq_cons,
            )

        x, dual_state, payload, self.learning_rate, _ = run_penalty_outer_loop(
            initial_state=x,
            initial_eval=initial_eval,
            initial_dual_state=dual_state,
            run_inner_loop=_run_one_proximal_step,
            evaluate_state=evaluate_state,
            update_dual_state=_update_dual_state,
            update_learning_rate=_build_penalty_outer_learning_rate_callback(self),
            should_stop=_should_stop,
            augment_eval_payload=_augment_eval_payload,
            outer_iterations=self.outer_iterations,
            max_running_time=self.max_running_time,
            initial_learning_rate=self.learning_rate,
            outer_stepsize_rule=self.outer_stepsize_rule,
            verbose=verbose,
            progress_disable=isinstance(self.problem, (ProjProblem, LinearProblem)),
            track_decisions=bool(self.params.get("track_decisions", self.problem.nvar == 2)),
            record_best_decision=self.return_best_violation,
            selection_eval=canonical_selection_eval if self.return_best_violation else None,
            extra_track_names=_CONSTRAINT_SPLIT_TRACK_NAMES + ("proximal_gradient_mapping",),
            verbose_metrics=lambda current_state, current_dual: {
                "prox_grad": self._current_proximal_gradient_mapping,
                "penalty": self.penalty_coef,
                "dual_lr": self.dual_learning_rate,
            },
            verbose_interval=self.params.get("verbose_interval", 50),
        )
        del dual_state

        returned_best_point = bool(self.return_best_violation and payload.get("best_decision") is not None)
        if returned_best_point:
            x = payload["best_decision"].to(self.problem.device)
        else:
            x = x.to(self.problem.device)

        if "outer_iter_time" not in payload:
            raise KeyError("Penalty/ALM payload must include explicit outer_iter_time.")
        proximal_gradient_mapping_traj = payload.get("proximal_gradient_mapping")
        final_proximal_gradient_mapping = None
        if torch.is_tensor(proximal_gradient_mapping_traj) and proximal_gradient_mapping_traj.numel():
            final_proximal_gradient_mapping = float(
                proximal_gradient_mapping_traj.reshape(-1)[-1].detach().cpu().item()
            )

        extra_metrics = payload_trajectory_metrics(payload)
        if torch.is_tensor(proximal_gradient_mapping_traj):
            extra_metrics["proximal_gradient_mapping_traj"] = (
                proximal_gradient_mapping_traj.detach().cpu().numpy()
            )
        if final_proximal_gradient_mapping is not None:
            extra_metrics["final_proximal_gradient_mapping"] = final_proximal_gradient_mapping
        final_lagrangian_violation = self._lagrangian_violation(x)
        final_evaluation_violation = _constraint_violation(self.problem, x)
        extra_metrics.update(
            {
                **self.lagrangian_constraint_metadata,
                "lagrangian_constraint_surrogate": self.lagrangian_constraint_surrogate,
                "lagrangian_gradient": self.params.get("lagrangian_gradient"),
                "final_lagrangian_violation": float(final_lagrangian_violation.detach().max().item()),
                "final_evaluation_violation": float(final_evaluation_violation.detach().max().item()),
                "returned_point_kind": "best_canonical_violation" if returned_best_point else "final",
                "returned_point_selection_metric": (
                    "canonical_full_violation_then_objective" if returned_best_point else None
                ),
                "returned_point_iteration": (
                    int(payload["best_iteration"])
                    if returned_best_point
                    else int(len(payload["objective_traj"]) - 1)
                ),
            }
        )

        return OptimizerRunResult(
            final_decision=x,
            decision_trajectory=payload["decision_trajectory"],
            objective_trajectory=payload["objective_traj"],
            violation_trajectory=payload["violation_traj"],
            per_iter_time=payload["per_iter_time"],
            extra_metrics=extra_metrics or None,
        )


__all__ = ["LinearizedALMOptimizer"]

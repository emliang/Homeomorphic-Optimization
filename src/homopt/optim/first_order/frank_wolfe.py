"""First-order optimizer implementations."""

from __future__ import annotations

import torch
from tqdm import tqdm

from homopt.optim.base import FixedOptimizerBase
from homopt.optim.core.config import _validate_stepsize_rule
from homopt.optim.core.constraints import _CONSTRAINT_SPLIT_TRACK_NAMES, _constraint_violation_split
from homopt.optim.core.recording import IterationRecorder
from homopt.optim.core.result import OptimizerRunResult, payload_trajectory_metrics
from homopt.optim.core.tensors import _as_problem_row, _randn_problem_row
from homopt.optim.core.verbose import write_iteration_row as _write_verbose_iteration_row
from homopt.utils import synchronized_perf_counter
from homopt.optim.first_order.oracles import _linear_oracle_point, _resolve_oracle_configs

class FrankWolfeOptimizer(FixedOptimizerBase):
    """Implements Frank-Wolfe optimization."""
    def __init__(self, problem, params):
        super().__init__(problem=problem, params=params, hom_map=None)
        self._init_optimization_params(params)

    def _init_optimization_params(self, params):
        """Initialize all optimization-related parameters"""
        # Base parameters
        self.learning_rate = params['learning_rate']
        self.max_iterations = params['max_iterations']
        self.max_running_time = params['max_running_time']
        self.convergence_threshold = params['convergence_threshold']
        self.stepsize_rule = _validate_stepsize_rule(params['stepsize_rule'])
        self.lr_decay = params['lr_decay']
        self.min_lr = params['min_lr']
        self.verbose_interval = int(params.get("verbose_interval", 50))
        self.fw_gap_threshold = params.get('fw_gap_threshold', self.convergence_threshold)
        self.linearization_subproblem_params, self.linearization_solver_config = _resolve_oracle_configs(
            self.problem, params, oracle="linearization"
        )

    def optimize(self, initial_point=None, verbose=False, seed=2025):
        # High-dimensional records intentionally omit x trajectories.  Retain
        # split residual trajectories instead so mixed equality/inequality
        # comparisons remain auditable and plottable without guessing a scope.
        recorder = IterationRecorder(
            track_decisions=self.problem.nvar == 2,
            extra_track_names=_CONSTRAINT_SPLIT_TRACK_NAMES,
        )
        prob_dim = self.problem.nvar

        if initial_point is None:
            x = _randn_problem_row(self.problem, prob_dim, seed=seed)
        else:
            x = _as_problem_row(self.problem, initial_point)
        initial_split = _constraint_violation_split(self.problem, x)
        # FW maintains feasibility only once its current iterate is feasible.
        # When an externally supplied (or random) start violates the full
        # constraint set, make iteration zero a genuine full FW step with
        # gamma_0 = 1.  Its LMO point is feasible, so every later standard FW
        # convex-combination update remains feasible as well.
        force_feasible_first_step = bool(
            initial_split["full_violation"].detach().max().item()
            > float(self.convergence_threshold)
        )
        recorder.record_state(
            self.problem.objective_x(x),
            initial_split["full_violation"],
            decision=x,
            **initial_split,
        )

        point = x
        elapsed_time = 0.0
        printed_verbose_header = False
        runtime_device = getattr(x, "device", None)
        for iter in tqdm(range(self.max_iterations), disable=not verbose):
            st = synchronized_perf_counter(runtime_device)
            grad = self.problem.gradient_objective_x(x)
            s = _linear_oracle_point(
                self,
                x,
                grad,
                subproblem_params=self.linearization_subproblem_params,
            )
            update = x - s
            fw_gap = torch.sum(grad * update, dim=-1).abs().max()
            is_forced_feasible_first_step = iter == 0 and force_feasible_first_step
            if not is_forced_feasible_first_step and fw_gap <= float(self.fw_gap_threshold):
                break
            if is_forced_feasible_first_step:
                lr = 1.0
            else:
                lr = self.learning_rate
            if not is_forced_feasible_first_step and self.stepsize_rule == 'diminish':
                lr = max(lr / (iter + 1) ** 0.5, self.min_lr)
            point_proj = (x - lr * update).detach()

            obj_value = self.problem.objective_x(point_proj)
            split = _constraint_violation_split(self.problem, point_proj)
            iter_time = synchronized_perf_counter(runtime_device) - st
            recorder.append_iter_time(iter_time)
            elapsed_time += iter_time
            recorder.record_state(
                obj_value,
                split["full_violation"],
                decision=point_proj,
                **split,
            )
            x = point_proj

            printed_verbose_header = _write_verbose_iteration_row(
                tqdm.write,
                enabled=verbose,
                printed_header=printed_verbose_header,
                iteration=iter,
                interval=self.verbose_interval,
                eval_payload={
                    "objective": obj_value,
                    **split,
                },
                learning_rate=lr,
                iter_time=iter_time,
            )
            point = point_proj.detach()

            if self.stepsize_rule == 'adaptive':
                if recorder.objective_traj[-1] > recorder.objective_traj[-2]:
                    self.learning_rate = max(self.learning_rate * self.lr_decay, self.min_lr)

            if elapsed_time > self.max_running_time:
                break

        payload = recorder.finalize()
        return OptimizerRunResult(
            final_decision=point,
            decision_trajectory=payload["decision_trajectory"],
            objective_trajectory=payload["objective_traj"],
            violation_trajectory=payload["violation_traj"],
            per_iter_time=payload["per_iter_time"],
            extra_metrics=payload_trajectory_metrics(payload),
        )

    




__all__ = ["FrankWolfeOptimizer"]

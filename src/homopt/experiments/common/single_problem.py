"""Shared helpers for single-problem benchmark workflows."""

from __future__ import annotations

from .config import merged
from homopt.experiments.method_specs.common import (
    base_common_params,
    build_convex_penalty_method_kwargs,
    build_first_order_method_params,
    build_penalty_method_params,
)


def _ineq_algorithm_params(
    seed,
    max_iterations,
    max_running_time,
    learning_rate,
    stepsize_rule,
    lr_decay,
    min_lr,
    common_config=None,
):
    common = base_common_params(seed, max_iterations, max_running_time, learning_rate, stepsize_rule, lr_decay, min_lr)
    common = merged(common, common_config)
    effective_max_iterations = int(common["max_iterations"])
    # This legacy single-problem helper has no public ALM config group.  Keep
    # its ALM defaults local so a first-order ``common_config`` override does
    # not silently retune the ALM baseline it happens to construct.
    alm_common = {
        **common,
        "learning_rate": learning_rate,
        "outer_stepsize_rule": stepsize_rule,
        "outer_lr_decay": lr_decay,
        "min_lr": min_lr,
        "inner_lr_decay": lr_decay,
        "inner_min_lr": min_lr,
    }
    return {
        "common": common,
        **build_first_order_method_params(
            common,
            projection_outer_iterations=5,
            projection_inner_iterations=10,
            linearization_outer_iterations=5,
            linearization_inner_iterations=10,
        ),
        "ALM": build_penalty_method_params(
            alm_common,
            **build_convex_penalty_method_kwargs(
                alm_common,
                outer_iterations=effective_max_iterations,
                inner_iterations=10,
                dual_learning_rate=5e-3,
                proximal_space="x",
            ),
        ),
    }

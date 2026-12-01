"""Shared first-order iteration loop used by multiple optimizers."""

from __future__ import annotations

import math

from tqdm import tqdm

from homopt.optim.core.recording import IterationRecorder
from homopt.optim.core.verbose import write_iteration_row as _write_verbose_iteration_row
from homopt.utils import synchronized_perf_counter


def _scalar_max(value):
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "max"):
        value = value.max()
    if hasattr(value, "item"):
        return float(value.item())
    return float(value)


def _scalar_max_abs_difference(current, previous):
    current = current.detach() if hasattr(current, "detach") else current
    previous = previous.detach() if hasattr(previous, "detach") else previous
    difference = current - previous
    if hasattr(difference, "abs"):
        difference = difference.abs()
    else:
        difference = abs(difference)
    return _scalar_max(difference)


def run_first_order_loop(
    *,
    initial_state,
    initial_eval,
    update_backend,
    compute_gradient,
    apply_step,
    evaluate_state,
    max_iterations,
    max_running_time,
    initial_learning_rate,
    stepsize_rule,
    lr_decay,
    min_lr,
    convergence_threshold,
    verbose=False,
    verbose_interval=50,
    progress_disable=False,
    track_decisions=False,
    extra_track_names=(),
    convergence_metric=None,
    objective_change_threshold=None,
    min_iterations=1,
    require_feasible_for_objective_change=False,
):
    """Run a shared first-order loop while preserving optimizer-specific hooks."""

    recorder = IterationRecorder(track_decisions=track_decisions, extra_track_names=extra_track_names)
    recorder.record_state(
        initial_eval["objective"],
        initial_eval["violation"],
        decision=initial_eval.get("decision"),
        **{name: initial_eval.get(name) for name in extra_track_names},
    )

    state = initial_state
    prev_state = initial_state
    learning_rate = initial_learning_rate
    elapsed_time = 0.0
    printed_verbose_header = False
    runtime_device = getattr(initial_state, "device", None)

    for iteration in tqdm(range(max_iterations), disable=progress_disable):
        start_time = synchronized_perf_counter(runtime_device)
        grad = compute_gradient(state, prev_state, iteration)
        update = update_backend.step(grad)
        lr = learning_rate
        if stepsize_rule == "diminish":
            lr = max(lr / (iteration + 1) ** 0.5, min_lr)
        next_state = apply_step(state, update, lr, prev_state, iteration).detach()

        eval_payload = evaluate_state(next_state)
        iter_time = synchronized_perf_counter(runtime_device) - start_time
        recorder.append_iter_time(iter_time)
        elapsed_time += iter_time
        recorder.record_state(
            eval_payload["objective"],
            eval_payload["violation"],
            decision=eval_payload.get("decision"),
            **{name: eval_payload.get(name) for name in extra_track_names},
        )

        printed_verbose_header = _write_verbose_iteration_row(
            tqdm.write,
            enabled=verbose,
            printed_header=printed_verbose_header,
            iteration=iteration,
            interval=verbose_interval,
            eval_payload=eval_payload,
            learning_rate=lr,
            iter_time=iter_time,
        )

        if stepsize_rule == "adaptive" and recorder.objective_traj[-1].mean() > recorder.objective_traj[-2].mean():
            learning_rate = max(learning_rate * lr_decay, min_lr)

        prev_state = state.detach()
        state = next_state
        if elapsed_time > max_running_time:
            break
        if convergence_metric is None:
            continue
        if str(convergence_metric).lower() == "objective_change":
            if iteration + 1 < int(min_iterations):
                continue
            # Feasibility is an all-instances requirement.  A batch mean can
            # hide one violated problem behind many feasible problems and stop
            # the optimizer early.
            if require_feasible_for_objective_change:
                max_violation = _scalar_max(eval_payload["violation"])
                if not math.isfinite(max_violation) or max_violation > convergence_threshold:
                    continue
            threshold = convergence_threshold if objective_change_threshold is None else objective_change_threshold
            objective_change = _scalar_max_abs_difference(
                recorder.objective_traj[-1],
                recorder.objective_traj[-2],
            )
            if math.isfinite(objective_change) and objective_change <= float(threshold):
                break
            continue
        raise ValueError(f"Unsupported convergence_metric: {convergence_metric}")

    return state, recorder.finalize(), learning_rate


__all__ = ["run_first_order_loop"]

"""General convex gauge boundary search helpers."""

from __future__ import annotations

import torch

from homopt.utils import synchronized_perf_counter

from .math import _safe_denominator


def _as_constraint_matrix(values, *, batch_size):
    if values.ndim == 1:
        values = values.view(batch_size, 1)
    if values.ndim != 2 or values.shape[0] != batch_size:
        raise ValueError("General convex constraint values must have shape (batch, n_constraints).")
    return values


def _as_constraint_gradient_tensor(values, *, batch_size, n_constraints, nvar):
    if values.ndim == 2:
        values = values.view(batch_size, 1, nvar)
    if values.shape != (batch_size, n_constraints, nvar):
        raise ValueError("General convex constraint gradients must have shape (batch, n_constraints, nvar).")
    return values


def _as_selected_constraint_values(values, *, batch_size):
    """Normalize matched general-constraint values to one scalar per point."""

    if values.ndim == 1:
        values = values.view(batch_size, 1)
    if values.shape != (batch_size, 1):
        raise ValueError(
            "Matched general convex constraint values must have shape (batch,) or (batch, 1)."
        )
    return values


def _as_selected_constraint_gradients(values, *, batch_size, nvar):
    """Normalize matched general-constraint gradients to one vector per point."""

    if values.ndim == 3 and values.shape[1] == 1:
        values = values[:, 0, :]
    if values.shape != (batch_size, nvar):
        raise ValueError(
            "Matched general convex constraint gradients must have shape (batch, nvar) "
            "or (batch, 1, nvar)."
        )
    return values


def general_boundary_candidates(
    u,
    *,
    center,
    constraint_fn,
    gradient_fn=None,
    selected_constraint_fn=None,
    selected_gradient_fn=None,
    eps,
    initial_radius=1.0,
    max_radius=1e6,
    expand_steps=40,
    iterations=60,
    bisection_epsilon=None,
    need_gradient=True,
    return_stats=False,
):
    """Return beta and optional d beta / d u for general convex constraints.

    Each constraint is searched independently along ``center + rho * u``.
    ``selected_constraint_fn(points, indices)`` and its gradient counterpart
    are optional matched evaluators: they return only constraint ``indices[i]``
    at ``points[i]``.  They keep a multi-constraint boundary search O(B M)
    rather than evaluating all M residuals at each of B M candidate points.
    ``iterations`` is a safety cap. When ``bisection_epsilon`` is provided,
    a candidate stops when consecutive bisection midpoints are at most that
    Euclidean distance apart. The returned radius is always the inner bracket
    endpoint, so a latent-ball boundary point remains feasible at finite
    precision.

    Invalid or unbounded candidates are returned as ``-inf`` beta values.
    """

    start_time = synchronized_perf_counter(u.device)
    if int(iterations) <= 0:
        raise ValueError("General-convex bisection requires iterations > 0.")
    if bisection_epsilon is not None:
        bisection_epsilon = float(bisection_epsilon)
        if not (0.0 < bisection_epsilon < float("inf")):
            raise ValueError("general_bisection_epsilon must be finite and positive when provided.")

    batch_size, nvar = u.shape
    device, dtype = u.device, u.dtype
    center = center.to(device=device, dtype=dtype)
    center_batch = center.expand(batch_size, -1)
    center_values = _as_constraint_matrix(constraint_fn(center_batch), batch_size=batch_size).to(
        device=device, dtype=dtype
    )
    membership_queries = int(center_values.numel())
    if (center_values >= -eps).any():
        raise ValueError("GaugeMap general convex constraints require a strictly feasible center.")

    n_constraints = center_values.shape[1]
    constraint_index = torch.arange(n_constraints, device=device).view(1, -1).expand(batch_size, -1).reshape(-1)

    def _selected_values(radius):
        nonlocal membership_queries
        points = center.view(1, 1, nvar) + radius.unsqueeze(-1) * u.view(batch_size, 1, nvar)
        flat_points = points.reshape(batch_size * n_constraints, nvar)
        if selected_constraint_fn is not None:
            matched_values = _as_selected_constraint_values(
                selected_constraint_fn(flat_points, constraint_index),
                batch_size=batch_size * n_constraints,
            ).to(device=device, dtype=dtype)
            membership_queries += int(matched_values.numel())
            return matched_values.view(batch_size, n_constraints)
        flat_values = _as_constraint_matrix(
            constraint_fn(flat_points),
            batch_size=batch_size * n_constraints,
        ).to(device=device, dtype=dtype)
        membership_queries += int(flat_values.numel())
        return flat_values.gather(1, constraint_index.view(-1, 1)).view(batch_size, n_constraints)

    lower = torch.zeros(batch_size, n_constraints, device=device, dtype=dtype)
    lower_values = center_values.clone()
    upper = torch.full_like(lower, float(initial_radius))
    upper_values = _selected_values(upper)
    hit = upper_values >= 0

    for _ in range(int(expand_steps)):
        unresolved = (~hit) & (upper < float(max_radius))
        if not unresolved.any():
            break
        # Every unresolved upper endpoint is strictly interior. Retain it as
        # the new feasible lower bracket endpoint before expanding outward.
        lower = torch.where(unresolved, upper, lower)
        lower_values = torch.where(unresolved, upper_values, lower_values)
        upper = torch.where(unresolved, (2.0 * upper).clamp_max(float(max_radius)), upper)
        expanded_values = _selected_values(upper)
        upper_values = torch.where(unresolved, expanded_values, upper_values)
        hit = hit | (upper_values >= 0)

    midpoint = torch.zeros_like(lower)
    previous_midpoint = None
    midpoint_delta = torch.full_like(lower, float("inf"))
    iterations_used = torch.zeros_like(lower, dtype=torch.int64)
    converged = torch.zeros_like(hit)
    direction_norm = torch.norm(u, p=2, dim=-1, keepdim=True)

    for _ in range(int(iterations)):
        active = hit & (~converged)
        if not active.any():
            break
        mid = 0.5 * (lower + upper)
        mid_values = _selected_values(mid)
        inside = mid_values <= 0
        lower = torch.where(active & inside, mid, lower)
        lower_values = torch.where(active & inside, mid_values, lower_values)
        upper = torch.where(active & (~inside), mid, upper)
        upper_values = torch.where(active & (~inside), mid_values, upper_values)
        iterations_used = iterations_used + active.to(dtype=iterations_used.dtype)

        if previous_midpoint is not None and bisection_epsilon is not None:
            current_delta = (mid - previous_midpoint).abs() * direction_norm
            midpoint_delta = torch.where(active, current_delta, midpoint_delta)
            converged = converged | (active & (current_delta <= bisection_epsilon))
        midpoint = torch.where(active, mid, midpoint)
        if previous_midpoint is None:
            previous_midpoint = mid
        else:
            previous_midpoint = torch.where(active, mid, previous_midpoint)

    neg_inf = torch.tensor(float("-inf"), device=device, dtype=dtype)
    boundary_radius = lower
    beta = torch.where(hit, torch.ones_like(boundary_radius) / boundary_radius.clamp_min(eps), neg_inf)
    stats = {
        "iterations": iterations_used,
        "converged": converged,
        "midpoint": midpoint,
        "midpoint_delta": midpoint_delta,
        "inner_radius": lower,
        "outer_radius": upper,
        "inner_value": lower_values,
        "outer_value": upper_values,
        "hit": hit,
        "membership_queries": membership_queries,
        "elapsed_time": synchronized_perf_counter(u.device) - start_time,
    }
    if not need_gradient:
        return (beta, None, stats) if return_stats else (beta, None)
    if gradient_fn is None:
        raise ValueError("General convex explicit gauge gradients require a gradient function.")

    boundary_points = center.view(1, 1, nvar) + boundary_radius.unsqueeze(-1) * u.view(batch_size, 1, nvar)
    flat_boundary = boundary_points.reshape(batch_size * n_constraints, nvar)
    if selected_gradient_fn is not None:
        grad_x = _as_selected_constraint_gradients(
            selected_gradient_fn(flat_boundary, constraint_index),
            batch_size=batch_size * n_constraints,
            nvar=nvar,
        ).to(device=device, dtype=dtype).view(batch_size, n_constraints, nvar)
    else:
        flat_gradients = _as_constraint_gradient_tensor(
            gradient_fn(flat_boundary),
            batch_size=batch_size * n_constraints,
            n_constraints=n_constraints,
            nvar=nvar,
        ).to(device=device, dtype=dtype)
        gather_shape = (batch_size * n_constraints, 1, 1)
        gather_index = constraint_index.view(*gather_shape).expand(-1, 1, nvar)
        grad_x = flat_gradients.gather(1, gather_index).view(batch_size, n_constraints, nvar)
    radial_dot = (grad_x * u.view(batch_size, 1, nvar)).sum(dim=-1, keepdim=True)
    grad_u = beta.unsqueeze(-1) * grad_x / _safe_denominator(radial_dot, eps=eps)
    grad_u = torch.where(hit.unsqueeze(-1), grad_u, torch.zeros_like(grad_u))
    return (beta, grad_u, stats) if return_stats else (beta, grad_u)

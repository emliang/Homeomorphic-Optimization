"""Shared autograd and homeomorphism calculus for problem implementations."""

import torch


def autograd_penalty_gradient(problem, x):
    """Differentiate the squared positive constraint violation."""
    x_detached = x.detach().requires_grad_(True)
    violation = 0.5 * problem.constraint_x(x_detached, clip=True).square().sum(-1)
    return torch.autograd.grad(violation, x_detached, create_graph=False)[0]


def explicit_lagrangian_gradient(
    problem,
    x,
    dual_var,
    penalty_coef=None,
    proximal_coef=None,
    x_outer=None,
):
    """Assemble the common explicit augmented-Lagrangian gradient."""
    residual = problem.constraint_x(x, clip=False)
    weights = dual_var
    if penalty_coef is not None:
        weights = weights + penalty_coef * torch.clamp(residual, min=0)
    gradient = problem.gradient_objective_x(x)
    gradient = gradient + problem.gradient_constraint_x(
        x,
        clip=False,
        dual_var=weights,
    )
    if proximal_coef is not None and x_outer is not None:
        gradient = gradient + proximal_coef * (x - x_outer)
    return gradient


def transformed_objective(problem, z, hom_map, hom_map_method="autograd"):
    """Evaluate a problem objective after mapping from latent space."""
    if hom_map is None:
        raise ValueError("hom_map is required for z-space objective evaluation.")
    return problem.objective_x(hom_map.forward(z, method=hom_map_method))


def transformed_objective_gradient(
    problem,
    z,
    hom_map,
    *,
    method="autograd",
    hom_map_method="autograd",
    x=None,
    hom_state=None,
):
    """Differentiate a transformed objective by autograd or the map VJP."""
    if hom_map is None:
        raise ValueError("hom_map is required for z-space objective gradients.")
    if method == "autograd":
        z_detached = z.detach().requires_grad_(True)
        objective = transformed_objective(
            problem,
            z_detached,
            hom_map,
            hom_map_method=hom_map_method,
        )
        return torch.autograd.grad(objective.sum(), z_detached, create_graph=False)[0]
    if method == "explicit":
        if x is None:
            x, hom_state = hom_map.forward(
                z,
                method=hom_map_method,
                return_state=True,
            )
        return hom_map.vjp(
            z,
            problem.gradient_objective_x(x),
            method=hom_map_method,
            state=hom_state,
        )
    raise ValueError(f"Unsupported z-objective gradient method: {method}")


def radial_primal_payoff(problem, x, hom_map):
    """Return the positive radial-primal payoff about a map center."""
    if hom_map is None:
        raise ValueError("hom_map is required for radial-primal evaluation.")
    center = hom_map.center.to(device=x.device, dtype=x.dtype)
    return 1 + problem.objective_x(center) - problem.objective_x(x)


def autograd_radial_dual_gradient(problem, x, hom_map, method="autograd"):
    """Differentiate a problem's radial-dual objective."""
    if hom_map is None:
        raise ValueError("hom_map is required for radial-dual gradients.")
    if method != "autograd":
        raise NotImplementedError
    x_detached = x.detach().requires_grad_(True)
    objective = problem.radial_dual_objective(x_detached, hom_map)
    return torch.autograd.grad(objective, x_detached, create_graph=False)[0]


__all__ = [
    "autograd_penalty_gradient",
    "autograd_radial_dual_gradient",
    "explicit_lagrangian_gradient",
    "radial_primal_payoff",
    "transformed_objective",
    "transformed_objective_gradient",
]

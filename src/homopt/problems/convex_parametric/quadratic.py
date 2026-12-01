"""Parametric convex quadratic problem families."""

from __future__ import annotations

import torch

from .common import ConvexParametricProblemBase, _make_generator, _randn


class ParametricQP(ConvexParametricProblemBase):
    """Convex quadratic programs with parametric equality right-hand sides."""

    name = "parametric_qp"

    def __init__(
        self,
        *,
        n_var: int,
        n_eq: int,
        n_ineq: int,
        seed: int = 2025,
        device=None,
        dtype=None,
        **kwargs,
    ):
        super().__init__(n_var=n_var, n_eq=n_eq, seed=seed, device=device, dtype=dtype, **kwargs)
        self.n_ineq = int(n_ineq)
        generator = _make_generator(seed + 101, self.device)

        raw_q = _randn((self.nvar, self.nvar), generator, self.device, self.dtype)
        self.Q = raw_q.T @ raw_q / max(float(self.nvar), 1.0) + 1e-3 * torch.eye(
            self.nvar, device=self.device, dtype=self.dtype
        )
        self.p = _randn((self.nvar,), generator, self.device, self.dtype) / max(float(self.nvar), 1.0)
        self.G = _randn((self.n_ineq, self.nvar), generator, self.device, self.dtype) / max(
            float(self.nvar) ** 0.5,
            1.0,
        )
        self.h = _linear_ineq_safe_rhs(
            self.G,
            self.feasible_sampling_lower,
            self.feasible_sampling_upper,
            margin=self.feasible_constraint_margin,
        )
        self.n_constraints = self.n_eq + self.n_ineq + 2 * self.nvar

    def instance_identity_payload(self):
        payload = super().instance_identity_payload()
        payload.update(
            {
                "n_ineq": self.n_ineq,
                "objective_quadratic": self.Q,
                "objective_linear": self.p,
                "inequality_matrix": self.G,
                "inequality_rhs": self.h,
            }
        )
        return payload

    def objective_xy(self, input_params, y, objective_batch=None):
        del input_params, objective_batch
        y = self._as_batch_tensor(y)
        quad = 0.5 * torch.sum((y @ self.Q) * y, dim=1, keepdim=True)
        lin = y @ self.p.view(-1, 1)
        return (quad + lin) / max(float(self.nvar), 1.0)

    def ineq_resid(self, input_params, y, clip=True):
        del input_params
        y = self._as_batch_tensor(y)
        if self.n_ineq == 0:
            residual = y.new_zeros((y.shape[0], 0))
        else:
            residual = y @ self.G.T - self.h
        residual = torch.cat([residual, self.box_resid(y, clip=False)], dim=1)
        return torch.clamp(residual, min=0.0) if clip else residual


class ParametricConvexQCQP(ParametricQP):
    """Convex QCQPs with positive-semidefinite quadratic constraints."""

    name = "parametric_convex_qcqp"

    def __init__(self, *, seed: int = 2025, **kwargs):
        super().__init__(seed=seed, **kwargs)
        generator = _make_generator(seed + 211, self.device)
        if self.n_ineq == 0:
            self.H = torch.empty(0, self.nvar, self.nvar, device=self.device, dtype=self.dtype)
        else:
            diagonal = torch.rand(
                self.n_ineq,
                self.nvar,
                generator=generator,
                device=self.device,
                dtype=self.dtype,
            ) / max(float(self.nvar), 1.0)
            self.H = torch.diag_embed(diagonal)
            self.h = _diagonal_quadratic_safe_rhs(
                self.H,
                self.G,
                self.feasible_sampling_lower,
                self.feasible_sampling_upper,
                margin=self.feasible_constraint_margin,
            )

    def instance_identity_payload(self):
        payload = super().instance_identity_payload()
        payload["constraint_quadratic"] = self.H
        return payload

    def ineq_resid(self, input_params, y, clip=True):
        del input_params
        y = self._as_batch_tensor(y)
        if self.n_ineq == 0:
            residual = y.new_zeros((y.shape[0], 0))
        else:
            hy = torch.einsum("mij,bj->bmi", self.H, y)
            quad = 0.5 * torch.sum(hy * y.unsqueeze(1), dim=2)
            residual = quad + y @ self.G.T - self.h
        residual = torch.cat([residual, self.box_resid(y, clip=False)], dim=1)
        return torch.clamp(residual, min=0.0) if clip else residual


def _linear_ineq_safe_rhs(G, lower, upper, *, margin):
    """Upper-bound every linear residual on the feasible sampling box."""

    if G.numel() == 0:
        return G.new_empty((0,))
    endpoint_max = torch.maximum(G * lower.unsqueeze(0), G * upper.unsqueeze(0))
    return endpoint_max.sum(dim=1) + float(margin)


def _diagonal_quadratic_safe_rhs(H, G, lower, upper, *, margin):
    """Upper-bound separable convex quadratic residuals on a box.

    ``ParametricConvexQCQP`` deliberately samples diagonal positive-semidefinite
    constraint matrices, so the maximum of each coordinate term is attained at
    one of its two interval endpoints.
    """

    if G.numel() == 0:
        return G.new_empty((0,))
    diagonal = torch.diagonal(H, dim1=1, dim2=2)
    lower_value = 0.5 * diagonal * lower.square().unsqueeze(0) + G * lower.unsqueeze(0)
    upper_value = 0.5 * diagonal * upper.square().unsqueeze(0) + G * upper.unsqueeze(0)
    return torch.maximum(lower_value, upper_value).sum(dim=1) + float(margin)

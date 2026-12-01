"""Parametric conic convex problem families."""

from __future__ import annotations

import torch

from .common import ConvexParametricProblemBase, _make_generator, _randn
from .quadratic import ParametricQP


class ParametricSOCP(ParametricQP):
    """Second-order cone programs with parametric equality right-hand sides."""

    name = "parametric_socp"

    def __init__(
        self,
        *,
        n_var: int,
        n_eq: int,
        n_ineq: int,
        cone_dim: int | None = None,
        seed: int = 2025,
        device=None,
        dtype=None,
        **kwargs,
    ):
        super().__init__(
            n_var=n_var,
            n_eq=n_eq,
            n_ineq=n_ineq,
            seed=seed,
            device=device,
            dtype=dtype,
            **kwargs,
        )
        self.cone_dim = max(2, min(5, self.nvar)) if cone_dim is None else int(cone_dim)
        if self.cone_dim <= 0:
            raise ValueError("cone_dim must be positive when explicitly configured.")
        generator = _make_generator(seed + 307, self.device)
        self.G_soc = _randn((self.n_ineq, self.cone_dim, self.nvar), generator, self.device, self.dtype) / max(
            float(self.nvar) ** 0.5,
            1.0,
        )
        self.h_soc = _randn((self.n_ineq, self.cone_dim), generator, self.device, self.dtype) / max(
            float(self.cone_dim) ** 0.5,
            1.0,
        )
        self.C_soc = _randn((self.n_ineq, self.nvar), generator, self.device, self.dtype) / max(
            float(self.nvar) ** 0.5,
            1.0,
        )
        self.d_soc = _soc_safe_rhs(
            self.G_soc,
            self.h_soc,
            self.C_soc,
            self.feasible_sampling_center,
            self.feasible_sampling_radius,
            margin=self.feasible_constraint_margin,
        )
        self.n_constraints = self.n_eq + self.n_ineq + 2 * self.nvar

    def instance_identity_payload(self):
        payload = super().instance_identity_payload()
        payload.update(
            {
                "cone_dim": self.cone_dim,
                "soc_G": self.G_soc,
                "soc_h": self.h_soc,
                "soc_C": self.C_soc,
                "soc_d": self.d_soc,
            }
        )
        return payload

    def ineq_resid(self, input_params, y, clip=True):
        del input_params
        y = self._as_batch_tensor(y)
        if self.n_ineq == 0:
            residual = y.new_zeros((y.shape[0], 0))
        else:
            cone_left = torch.einsum("mkn,bn->bmk", self.G_soc, y) + self.h_soc.unsqueeze(0)
            residual = torch.linalg.norm(cone_left, dim=2) - (y @ self.C_soc.T + self.d_soc)
        residual = torch.cat([residual, self.box_resid(y, clip=False)], dim=1)
        return torch.clamp(residual, min=0.0) if clip else residual


class ParametricSDP(ConvexParametricProblemBase):
    """Semidefinite programs over symmetric matrix decisions.

    The decision variable is the lower-triangular vector of a symmetric matrix.
    """

    name = "parametric_sdp"
    instance_sampling_policy = "psd_anchor_pushforward_v1"
    psd_sampling_spectral_fraction = 0.5
    psd_sampling_bound_fraction = 0.9

    def __init__(
        self,
        *,
        matrix_dim: int,
        n_eq: int,
        seed: int = 2025,
        device=None,
        dtype=None,
        y_lower: float = -1.0,
        y_upper: float = 1.0,
        **kwargs,
    ):
        self.matrix_dim = int(matrix_dim)
        if self.matrix_dim <= 0:
            raise ValueError("matrix_dim must be positive.")
        n_var = self.matrix_dim * (self.matrix_dim + 1) // 2
        super().__init__(
            n_var=n_var,
            n_eq=n_eq,
            y_lower=y_lower,
            y_upper=y_upper,
            seed=seed,
            device=device,
            dtype=dtype,
            **kwargs,
        )
        generator = _make_generator(seed + 401, self.device)
        self.tril_idx = torch.tril_indices(self.matrix_dim, self.matrix_dim, device=self.device)
        lower_value = float(y_lower)
        upper_value = float(y_upper)
        if self.matrix_dim > 1 and not (lower_value <= 0.0 <= upper_value):
            raise ValueError(
                "ParametricSDP feasible sampling requires off-diagonal bounds containing zero."
            )
        diagonal_floor = max(lower_value, 0.0)
        if upper_value <= diagonal_floor:
            raise ValueError(
                "ParametricSDP feasible sampling requires a strictly positive diagonal value "
                "inside the decision bounds."
            )
        diagonal_anchor = diagonal_floor + 0.25 * (upper_value - diagonal_floor)
        diagonal_mask = self.tril_idx[0] == self.tril_idx[1]
        self.psd_sampling_anchor = torch.zeros(self.nvar, device=self.device, dtype=self.dtype)
        self.psd_sampling_anchor[diagonal_mask] = diagonal_anchor
        self.psd_sampling_coordinate_slack = torch.full(
            (self.nvar,),
            min(-lower_value, upper_value),
            device=self.device,
            dtype=self.dtype,
        )
        self.psd_sampling_coordinate_slack[diagonal_mask] = min(
            diagonal_anchor - lower_value,
            upper_value - diagonal_anchor,
        )
        self.psd_sampling_min_eigenvalue = float(diagonal_anchor)
        self.feasible_sampling_center = self.psd_sampling_anchor
        self.feasible_sampling_radius = (
            float(self.psd_sampling_bound_fraction) * self.psd_sampling_coordinate_slack
        )
        self.feasible_sampling_lower = self.feasible_sampling_center - self.feasible_sampling_radius
        self.feasible_sampling_upper = self.feasible_sampling_center + self.feasible_sampling_radius
        raw_q = _randn((self.matrix_dim, self.matrix_dim), generator, self.device, self.dtype)
        self.Q = 0.5 * (raw_q + raw_q.T)
        self.matrix_lower = torch.full(
            (self.matrix_dim, self.matrix_dim),
            float(y_lower),
            device=self.device,
            dtype=self.dtype,
        )
        self.matrix_upper = torch.full(
            (self.matrix_dim, self.matrix_dim),
            float(y_upper),
            device=self.device,
            dtype=self.dtype,
        )
        self.n_constraints = self.n_eq + 2 * self.matrix_dim * self.matrix_dim + self.matrix_dim

    def instance_identity_payload(self):
        payload = super().instance_identity_payload()
        payload.update(
            {
                "matrix_dim": self.matrix_dim,
                "objective_matrix": self.Q,
            }
        )
        payload["instance_sampling"] = {
            "policy": self.instance_sampling_policy,
            "anchor": self.psd_sampling_anchor,
            "coordinate_slack": self.psd_sampling_coordinate_slack,
            "spectral_fraction": float(self.psd_sampling_spectral_fraction),
            "bound_fraction": float(self.psd_sampling_bound_fraction),
            "input_lower": self.input_lower,
            "input_upper": self.input_upper,
        }
        return payload

    def _sample_candidate_feasible_decisions(self, n_samples, generator):
        """Sample bounded perturbations of a positive-definite diagonal anchor."""

        n_samples = int(n_samples)
        perturbation = 2.0 * torch.rand(
            n_samples,
            self.nvar,
            generator=generator,
            device=self.device,
            dtype=self.dtype,
        ) - 1.0
        movable = self.psd_sampling_coordinate_slack > 0
        perturbation[:, ~movable] = 0.0

        normalized_coordinate_size = torch.where(
            movable.unsqueeze(0),
            perturbation.abs() / torch.clamp(
                self.psd_sampling_coordinate_slack.unsqueeze(0),
                min=torch.finfo(self.dtype).eps,
            ),
            torch.zeros_like(perturbation),
        ).amax(dim=1)
        coordinate_scale = torch.where(
            normalized_coordinate_size > 0,
            float(self.psd_sampling_bound_fraction) / normalized_coordinate_size,
            torch.ones_like(normalized_coordinate_size),
        )

        perturbation_matrix = self.lower_vector_to_matrix(perturbation)
        spectral_size = torch.linalg.matrix_norm(perturbation_matrix, ord=2)
        spectral_scale = torch.where(
            spectral_size > 0,
            (
                float(self.psd_sampling_spectral_fraction)
                * self.psd_sampling_min_eigenvalue
                / spectral_size
            ),
            torch.ones_like(spectral_size),
        )
        scale = torch.minimum(
            torch.ones_like(coordinate_scale),
            torch.minimum(coordinate_scale, spectral_scale),
        )
        return self.psd_sampling_anchor.unsqueeze(0) + scale.unsqueeze(1) * perturbation

    def to_device(self, device):
        super().to_device(device)
        self.tril_idx = torch.tril_indices(self.matrix_dim, self.matrix_dim, device=self.device)
        return self

    def lower_vector_to_matrix(self, y):
        y = self._as_batch_tensor(y)
        matrix = y.new_zeros((y.shape[0], self.matrix_dim, self.matrix_dim))
        matrix[:, self.tril_idx[0], self.tril_idx[1]] = y
        return matrix + matrix.transpose(1, 2) - torch.diag_embed(torch.diagonal(matrix, dim1=1, dim2=2))

    def matrix_to_lower_vector(self, matrix):
        if not torch.is_tensor(matrix):
            matrix = torch.as_tensor(matrix, device=self.device, dtype=self.dtype)
        matrix = matrix.to(device=self.device, dtype=self.dtype)
        if matrix.ndim == 2:
            matrix = matrix.unsqueeze(0)
        return matrix[:, self.tril_idx[0], self.tril_idx[1]]

    def objective_xy(self, input_params, y, objective_batch=None):
        del input_params, objective_batch
        matrix = self.lower_vector_to_matrix(y)
        trace = torch.sum(matrix * self.Q.unsqueeze(0), dim=(1, 2), keepdim=False)
        return trace.view(-1, 1) / max(float(self.nvar), 1.0)

    def ineq_resid(self, input_params, y, clip=True):
        del input_params
        matrix = self.lower_vector_to_matrix(y)
        box = torch.cat(
            [
                (self.matrix_lower.unsqueeze(0) - matrix).flatten(start_dim=1),
                (matrix - self.matrix_upper.unsqueeze(0)).flatten(start_dim=1),
            ],
            dim=1,
        )
        psd = -torch.linalg.eigvalsh(matrix)
        residual = torch.cat([box, psd], dim=1)
        return torch.clamp(residual, min=0.0) if clip else residual


def _soc_safe_rhs(G, h, C, center, radius, *, margin):
    """Conservatively contain the feasible sampling box in every SOC set."""

    if G.shape[0] == 0:
        return C.new_empty((0,))
    center_left = torch.einsum("mkn,n->mk", G, center) + h
    center_residual = torch.linalg.vector_norm(center_left, dim=1) - C @ center
    matrix_radius = (
        torch.linalg.vector_norm(G, dim=1) * radius.unsqueeze(0)
    ).sum(dim=1)
    linear_radius = (C.abs() * radius.unsqueeze(0)).sum(dim=1)
    return center_residual + matrix_radius + linear_radius + float(margin)

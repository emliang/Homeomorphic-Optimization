"""Small fixed convex-polynomial instances for gauge-map validation.

The two public entry points deliberately have separate semantics:

``ConvexPolynomialGaugeProblem``
    A polynomial-inequality-only problem for Hom-PGD.

``ConvexPolynomialGaugeEqProblem``
    The same inequality geometry plus one linear equality for Hom-ALM.

The shared inequality is represented only through the general-convex gauge
hooks.  It is therefore not accidentally treated as a quadratic/SOC
constraint by the closed-form gauge routines.
"""

from __future__ import annotations

import torch

from homopt.problems.base import BaseProblem, TensorRuntimeMixin
from homopt.problems.calculus import (
    transformed_objective,
    transformed_objective_gradient,
)
from homopt.utils import cast_tensors_to_dtype


class _PolynomialGaugeCoreBase(BaseProblem, TensorRuntimeMixin):
    """Shared objective and transformed-space API for polynomial gauge sets."""

    def objective_x(self, x):
        delta = x - self.target.to(device=x.device, dtype=x.dtype)
        q = self.Q.to(device=x.device, dtype=x.dtype)
        return 0.5 * torch.sum((delta @ q) * delta, dim=-1, keepdim=True)

    def gradient_objective_x(self, x):
        delta = x - self.target.to(device=x.device, dtype=x.dtype)
        return delta @ self.Q.to(device=x.device, dtype=x.dtype)

    def _inequality_constraint_x(self, x, *, clip):
        residual = self.general_convex_constraint_x(x)
        return torch.clamp(residual, min=0.0) if clip else residual

    def constraint_x(self, x, clip=True, eq_cons=True):
        del eq_cons
        return self._inequality_constraint_x(x, clip=clip)

    def objective_z(self, z, hom_map=None, hom_map_method="autograd"):
        return transformed_objective(self, z, hom_map, hom_map_method)

    def gradient_objective_z(
        self,
        z,
        hom_map=None,
        method="autograd",
        hom_map_method="autograd",
        x=None,
        hom_state=None,
    ):
        return transformed_objective_gradient(
            self,
            z,
            hom_map,
            method=method,
            hom_map_method=hom_map_method,
            x=x,
            hom_state=hom_state,
        )


class _ConvexPolynomialGaugeCore(_PolynomialGaugeCoreBase):
    """Shared two-dimensional polynomial geometry for fixed validation problems."""

    nvar = 2
    ncon = 1
    n_constraints = 1
    ineq_cons = range(1)
    has_eq = False
    is_parametric = False

    def instance_identity_payload(self):
        return {"Q": self.Q, "target": self.target}

    def __init__(self, *, dtype=torch.float64, device="cpu"):
        self.device = torch.device(device)
        self.dtype = dtype
        tensor_kwargs = {"dtype": dtype, "device": self.device}

        # f(x) = 1/2 (x - target)^T Q (x - target).
        self.Q = torch.eye(self.nvar, **tensor_kwargs)
        self.target = torch.tensor([1.5, -1.5], **tensor_kwargs)

        #
        # g(x) = x_1^4 + x_2^4 - 1 <= 0.
        #
        # Equivalently, g(x) + 1 = (x_1^2)^2 + (x_2^2)^2.  It is a convex
        # SOS polynomial, its level set is bounded, and x=0 has a strict
        # Slater margin as required by the general-convex gauge search.

        # GaugeMap inspects these attributes to identify closed-form families.
        # Keeping them absent from this instance is intentional: the polynomial
        # constraint must go through general-convex bisection.
        self.A = self.b = None
        self.L = self.U = None
        self.G = self.h = self.C = self.d = None
        self.Qq = self.pq = self.bq = None

    def general_convex_constraint_x(self, x):
        return torch.sum(x.pow(4), dim=-1, keepdim=True) - 1.0

    def general_convex_constraint_gradient_x(self, x):
        return (4.0 * x.pow(3)).unsqueeze(1)

class ConvexPolynomialGaugeProblem(_ConvexPolynomialGaugeCore):
    """Two-dimensional convex polynomial inequality instance for Hom-PGD."""

    name = "convex_polynomial_gauge"
    n_eq = 0
    eq_cons = None
    has_eq = False


class _PolynomialGaugeEqualityMixin:
    """Shared equality mechanics for fixed polynomial gauge problems.

    The mapped inequality remains the responsibility of the concrete problem;
    this mixin only supplies the linear-equality ALM route.  Keeping it private
    avoids giving the inequality-only entry points equality semantics.
    """

    def instance_identity_payload(self):
        return {**super().instance_identity_payload(), "A_eq": self.A_eq, "b_eq": self.b_eq}

    def eq_constraint_x(self, x):
        a_eq = self.A_eq.to(device=x.device, dtype=x.dtype)
        b_eq = self.b_eq.to(device=x.device, dtype=x.dtype)
        return x @ a_eq.T - b_eq

    def constraint_x(self, x, clip=True, eq_cons=True):
        inequality = self._inequality_constraint_x(x, clip=clip)
        if not eq_cons:
            return inequality
        return torch.cat((inequality, self.eq_constraint_x(x)), dim=1)

    def is_feasible(self, x, tol=1e-6):
        inequality = self.general_convex_constraint_x(x)
        equality = self.eq_constraint_x(x)
        inequality_ok = torch.all(torch.clamp(inequality, min=0.0) <= tol)
        equality_ok = torch.all(equality.abs() <= tol)
        return bool(inequality_ok.item() and equality_ok.item())

    def _lagrangian_constraint_residual_x(self, x):
        """Return the ordered inequality/equality residual vector for x-space ALM."""

        return self.constraint_x(x, clip=False, eq_cons=True)

    def lagrangian_x(self, x, dual_var, penalty_coef=None, proximal_coef=None, x_outer=None):
        """Augmented Lagrangian for the full fixed SOS-polynomial problem.

        Unlike the Hom-ALM kernel, this x-space form dualizes the polynomial
        inequality as well as the linear equality.  It is consequently the
        shared kernel for Penalty, ALM, and their proximal variants.
        """

        residual = self._lagrangian_constraint_residual_x(x)
        ineq_residual = residual[:, self.ineq_cons]
        equality_residual = residual[:, self.eq_cons]
        dual_term = torch.sum(dual_var * residual, dim=-1, keepdim=True)
        penalty = 0.0
        if penalty_coef is not None:
            penalty = 0.5 * float(penalty_coef) * torch.sum(
                torch.clamp(ineq_residual, min=0.0).square(),
                dim=-1,
                keepdim=True,
            )
            penalty = penalty + 0.5 * float(penalty_coef) * torch.sum(
                equality_residual.square(),
                dim=-1,
                keepdim=True,
            )
        proximal = 0.0
        if proximal_coef is not None:
            if x_outer is None:
                raise ValueError("x_outer is required when proximal_coef is set.")
            proximal = 0.5 * float(proximal_coef) * torch.sum(
                (x - x_outer).square(),
                dim=-1,
                keepdim=True,
            )
        return self.objective_x(x) + dual_term + penalty + proximal

    def _explicit_lagrangian_x_gradient(self, x, dual_var, penalty_coef=None, proximal_coef=None, x_outer=None):
        """Analytic x-gradient of :meth:`lagrangian_x` for the SOS family."""

        residual = self._lagrangian_constraint_residual_x(x)
        ineq_weights = dual_var[:, self.ineq_cons]
        if penalty_coef is not None:
            ineq_weights = ineq_weights + float(penalty_coef) * torch.clamp(
                residual[:, self.ineq_cons],
                min=0.0,
            )
        gradient = self.gradient_objective_x(x) + torch.einsum(
            "bi,bin->bn",
            ineq_weights,
            self.general_convex_constraint_gradient_x(x),
        )
        equality_weights = dual_var[:, self.eq_cons]
        if penalty_coef is not None:
            equality_weights = equality_weights + float(penalty_coef) * residual[:, self.eq_cons]
        gradient = gradient + equality_weights @ self.A_eq.to(device=x.device, dtype=x.dtype)
        if proximal_coef is not None:
            if x_outer is None:
                raise ValueError("x_outer is required when proximal_coef is set.")
            gradient = gradient + float(proximal_coef) * (x - x_outer)
        return gradient

    def gradient_lagrangian_x(
        self,
        x,
        dual_var,
        penalty_coef=None,
        proximal_coef=None,
        x_outer=None,
        method="explicit",
    ):
        """Differentiate the full x-space augmented Lagrangian.

        ``explicit`` is the benchmark default and uses the analytic SOS
        gradient. ``autograd`` remains available as an independent check.
        """

        if method == "explicit":
            return self._explicit_lagrangian_x_gradient(
                x,
                dual_var,
                penalty_coef=penalty_coef,
                proximal_coef=proximal_coef,
                x_outer=x_outer,
            )
        if method == "autograd":
            x_detached = x.detach().requires_grad_(True)
            value = self.lagrangian_x(
                x_detached,
                dual_var,
                penalty_coef=penalty_coef,
                proximal_coef=proximal_coef,
                x_outer=x_outer,
            )
            return torch.autograd.grad(value.sum(), x_detached, create_graph=False)[0]
        raise ValueError(f"Unsupported SOS-polynomial Lagrangian gradient method: {method!r}.")

    def lagrangian_z(
        self,
        z,
        dual_var,
        penalty_coef=None,
        proximal_coef=None,
        hom_map=None,
        z_outer=None,
        x_outer=None,
        proximal_space="z",
        hom_map_method="autograd",
    ):
        if hom_map is None:
            raise ValueError("hom_map is required for z-space Lagrangian evaluation.")
        x = hom_map.forward(z, method=hom_map_method)
        equality = self.eq_constraint_x(x)
        value = self.objective_x(x) + torch.sum(dual_var * equality, dim=-1, keepdim=True)
        if penalty_coef is not None:
            value = value + 0.5 * penalty_coef * equality.square().sum(dim=-1, keepdim=True)
        if proximal_coef is not None:
            if proximal_space == "z":
                if z_outer is None:
                    raise ValueError("z_outer is required for z-space proximal terms.")
                value = value + 0.5 * proximal_coef * (z - z_outer).square().sum(dim=-1, keepdim=True)
            elif proximal_space == "x":
                if x_outer is None:
                    raise ValueError("x_outer is required for x-space proximal terms.")
                value = value + 0.5 * proximal_coef * (x - x_outer).square().sum(dim=-1, keepdim=True)
            else:
                raise ValueError(f"Unsupported proximal_space: {proximal_space}")
        return value

    def gradient_lagrangian_z(
        self,
        z,
        dual_var,
        penalty_coef=None,
        proximal_coef=None,
        hom_map=None,
        z_outer=None,
        x_outer=None,
        proximal_space="z",
        method="autograd",
        hom_map_method="autograd",
        x=None,
        hom_state=None,
        outer_cache=None,
    ):
        if hom_map is None:
            raise ValueError("hom_map is required for z-space Lagrangian gradients.")
        if method == "autograd":
            z_detached = z.detach().requires_grad_(True)
            value = self.lagrangian_z(
                z_detached,
                dual_var,
                penalty_coef=penalty_coef,
                proximal_coef=proximal_coef,
                hom_map=hom_map,
                z_outer=z_outer,
                x_outer=x_outer,
                proximal_space=proximal_space,
                hom_map_method=hom_map_method,
            )
            return torch.autograd.grad(value, z_detached, create_graph=False)[0]
        if method != "explicit":
            raise ValueError(f"Unsupported z-Lagrangian gradient method: {method}")
        if x is None:
            x, hom_state = hom_map.forward(z, method=hom_map_method, return_state=True)
        if outer_cache is None:
            equality = self.eq_constraint_x(x)
            equality_weights = dual_var
            if penalty_coef is not None:
                equality_weights = equality_weights + penalty_coef * equality
            gradient_x = self.gradient_objective_x(x) + equality_weights @ self.A_eq.to(
                device=x.device,
                dtype=x.dtype,
            )
            if proximal_coef is not None and proximal_space == "x":
                if x_outer is None:
                    raise ValueError("x_outer is required for x-space proximal terms.")
                gradient_x = gradient_x + proximal_coef * (x - x_outer)
        else:
            gradient_x = x @ outer_cache["q_eff"] + outer_cache["p_eff"]
        gradient_z = hom_map.vjp(z, gradient_x, method=hom_map_method, state=hom_state)
        if proximal_coef is not None and proximal_space == "z":
            if z_outer is None:
                raise ValueError("z_outer is required for z-space proximal terms.")
            gradient_z = gradient_z + proximal_coef * (z - z_outer)
        return gradient_z

    def build_explicit_lagrangian_z_outer_cache(
        self,
        dual_var,
        penalty_coef=None,
        proximal_coef=None,
        x_outer=None,
        proximal_space="z",
    ):
        q_eff = self.Q
        p_eff = -self.target @ self.Q + dual_var @ self.A_eq
        if penalty_coef is not None:
            q_eff = q_eff + penalty_coef * (self.A_eq.T @ self.A_eq)
            p_eff = p_eff - penalty_coef * (self.b_eq.view(1, -1) @ self.A_eq)
        if proximal_coef is not None and proximal_space == "x":
            if x_outer is None:
                raise ValueError("x_outer is required for x-space proximal terms.")
            q_eff = q_eff + proximal_coef * torch.eye(
                self.nvar,
                dtype=self.Q.dtype,
                device=self.Q.device,
            )
            p_eff = p_eff - proximal_coef * x_outer
        return {"q_eff": q_eff, "p_eff": p_eff}


class ConvexPolynomialGaugeEqProblem(_PolynomialGaugeEqualityMixin, _ConvexPolynomialGaugeCore):
    """Polynomial gauge instance plus one linear equality for Hom-ALM."""

    name = "convex_polynomial_gauge_eq"
    n_eq = 1
    n_constraints = 2
    eq_cons = range(1, 2)
    has_eq = True

    def __init__(self, *, dtype=torch.float64, device="cpu"):
        super().__init__(dtype=dtype, device=device)
        tensor_kwargs = {"dtype": dtype, "device": self.device}
        # (0.2, 0) is a strict relative Slater point.  A nonzero right-hand
        # side makes the equality route genuinely exercise ALM dual updates.
        self.A_eq = torch.tensor([[1.0, 0.0]], **tensor_kwargs)
        self.b_eq = torch.tensor([0.20], **tensor_kwargs)


def _seeded_unit_vector(nvar, seed, *, dtype, device):
    """Return a deterministic unit vector without changing the global RNG state."""

    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    vector = torch.randn(nvar, generator=generator, dtype=torch.float64)
    return (vector / vector.norm().clamp_min(1e-12)).to(device=device, dtype=dtype)


def _seeded_orthogonal_unit_vector(nvar, seed, *, orthogonal_to, dtype, device):
    """Return a deterministic unit vector orthogonal to ``orthogonal_to``."""

    candidate = _seeded_unit_vector(nvar, seed, dtype=dtype, device=device)
    direction = orthogonal_to.to(device=device, dtype=dtype)
    candidate = candidate - torch.dot(candidate, direction) * direction
    if candidate.norm() <= 1e-10:
        # The random construction is almost surely nondegenerate.  Retain a
        # deterministic fallback so the fixed benchmark remains well-defined.
        basis = torch.eye(nvar, dtype=dtype, device=device)
        scores = torch.abs(basis @ direction)
        candidate = basis[int(torch.argmin(scores).item())]
        candidate = candidate - torch.dot(candidate, direction) * direction
    return candidate / candidate.norm().clamp_min(1e-12)


def _seeded_mixing_data(nvar, seed, *, spectral_min, dtype, device):
    """Construct an O(n) orthogonal mixing operator for one SOS quadratic form."""

    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    pair_count = nvar // 2

    def _matching():
        order = torch.randperm(nvar, generator=generator)
        left = order[: 2 * pair_count : 2]
        right = order[1 : 2 * pair_count : 2]
        angles = 0.15 + 0.45 * torch.rand(pair_count, generator=generator, dtype=torch.float64)
        signs = torch.where(
            torch.rand(pair_count, generator=generator, dtype=torch.float64) >= 0.5,
            torch.ones(pair_count, dtype=torch.float64),
            -torch.ones(pair_count, dtype=torch.float64),
        )
        angles = signs * angles
        return left, right, torch.cos(angles), torch.sin(angles)

    permutation = torch.randperm(nvar, generator=generator)
    layer_1_left, layer_1_right, layer_1_cos, layer_1_sin = _matching()
    layer_2_left, layer_2_right, layer_2_cos, layer_2_sin = _matching()
    eigenvalues = torch.linspace(spectral_min, 1.0, nvar, dtype=torch.float64)
    eigenvalues = eigenvalues[torch.randperm(nvar, generator=generator)]
    return {
        "permutation": permutation.to(device=device),
        "inverse_permutation": torch.argsort(permutation).to(device=device),
        "layer_1_left": layer_1_left.to(device=device),
        "layer_1_right": layer_1_right.to(device=device),
        "layer_1_cos": layer_1_cos.to(device=device, dtype=dtype),
        "layer_1_sin": layer_1_sin.to(device=device, dtype=dtype),
        "layer_2_left": layer_2_left.to(device=device),
        "layer_2_right": layer_2_right.to(device=device),
        "layer_2_cos": layer_2_cos.to(device=device, dtype=dtype),
        "layer_2_sin": layer_2_sin.to(device=device, dtype=dtype),
        "eigenvalues": eigenvalues.to(device=device, dtype=dtype),
    }


class _ConvexSOSPolynomialGaugeCore(_PolynomialGaugeCoreBase):
    r"""Deterministic high-dimensional SOS-convex polynomial gauge geometry.

    The standard profile is

    .. math::

       g_j(x)=p(x-c_j)-\tau_j \leq 0,

    where ``p(s)=0.25\|s\|_2^2+0.45(s^T H_4s)^2+0.20(s^T H_6s)^3`` and
    ``tau_j=p(-c_j)+margin``.  Thus the common gauge center ``x=0`` has the
    certified residual ``g_j(0)=-margin`` for every constraint.  The first
    center is zero, so the one-constraint case is exactly the original
    benchmark.  Additional centers are small, deterministic translations of
    the same SOS kernel; their intersection makes different constraints
    active in different directions without storing M dense matrices.

    ``0.35 I <= H_4, H_6 <= I``. Each nonnegative quadratic form is
    represented by a seeded diagonal spectrum and two pairwise Givens layers,
    so evaluating all M constraints costs O(B M n), rather than materializing
    dense matrices. The terms are convex SOS polynomials: ``q_4^2`` is a
    square and ``q_6^3 = sum_i (ell_i q_6)^2`` when ``q_6=sum_i ell_i^2``.
    """

    name = "convex_sos_polynomial_gauge"
    has_eq = False
    is_parametric = False
    quadratic_weight = 0.25
    quartic_weight = 0.45
    sextic_weight = 0.20
    spectral_min = 0.35
    target_radius = 3.0
    constraint_center_seed_stride = 1009
    default_constraint_center_radius = 0.25
    default_strict_slater_margin = 1.0
    general_bisection_initial_radius = 1.0
    general_bisection_max_radius = 2.0
    general_bisection_expand_steps = 1

    def __init__(
        self,
        *,
        nvar=8,
        seed=0,
        n_sos_constraints=1,
        constraint_center_radius=default_constraint_center_radius,
        strict_slater_margin=default_strict_slater_margin,
        dtype=torch.float64,
        device="cpu",
    ):
        nvar = int(nvar)
        if nvar < 2:
            raise ValueError("ConvexSOSPolynomialGaugeProblem requires nvar >= 2.")
        n_sos_constraints = int(n_sos_constraints)
        if n_sos_constraints <= 0:
            raise ValueError("n_sos_constraints must be positive.")
        constraint_center_radius = float(constraint_center_radius)
        if constraint_center_radius < 0:
            raise ValueError("constraint_center_radius must be nonnegative.")
        strict_slater_margin = float(strict_slater_margin)
        if strict_slater_margin <= 0:
            raise ValueError("strict_slater_margin must be positive.")
        self.nvar = nvar
        self.seed = int(seed)
        self.n_sos_constraints = n_sos_constraints
        self.constraint_center_radius = constraint_center_radius
        self.strict_slater_margin = strict_slater_margin
        self.device = torch.device(device)
        self.dtype = dtype
        self.ncon = self.n_sos_constraints
        self.n_constraints = self.ncon
        self.ineq_cons = range(self.ncon)
        self.n_eq = 0
        self.eq_cons = None
        self.has_eq = False
        tensor_kwargs = {"dtype": dtype, "device": self.device}

        self.x_center = torch.zeros(self.nvar, **tensor_kwargs)
        self.Q = torch.eye(self.nvar, **tensor_kwargs)
        target_direction = _seeded_unit_vector(
            self.nvar,
            self.seed + 101,
            dtype=dtype,
            device=self.device,
        )
        self.target_direction = target_direction
        self.target = self.target_radius * target_direction

        # GaugeMap uses these fields to identify its closed-form families.
        # Leave all of them unset so this instance necessarily uses the
        # general bisection boundary search and implicit VJP.
        self.A = self.b = None
        self.L = self.U = None
        self.G = self.h = self.C = self.d = None
        self.Qq = self.pq = self.bq = None

        for prefix, offset in (("h4", 211), ("h6", 307)):
            data = _seeded_mixing_data(
                self.nvar,
                self.seed + offset,
                spectral_min=self.spectral_min,
                dtype=dtype,
                device=self.device,
            )
            for field, value in data.items():
                setattr(self, f"{prefix}_{field}", value)
        self.constraint_centers = self._build_constraint_centers()
        center_base, _ = self._base_polynomial_value_and_gradient(-self.constraint_centers)
        self.constraint_levels = center_base.reshape(-1) + self.strict_slater_margin
        self._dense_quadratic_matrix_cache = {}
        self.prob_para = self._base_prob_para()

    def _build_constraint_centers(self):
        """Construct deterministic translated copies with a common Slater center."""

        zero = torch.zeros((1, self.nvar), dtype=self.dtype, device=self.device)
        if self.n_sos_constraints == 1:
            return zero
        directions = torch.stack(
            [
                _seeded_unit_vector(
                    self.nvar,
                    self.seed + self.constraint_center_seed_stride * index,
                    dtype=self.dtype,
                    device=self.device,
                )
                for index in range(1, self.n_sos_constraints)
            ],
            dim=0,
        )
        return torch.cat((zero, self.constraint_center_radius * directions), dim=0)

    def _base_prob_para(self):
        return {
            "family": "convex_sos_polynomial_gauge",
            "variant": "inequality",
            "nvar": self.nvar,
            "seed": self.seed,
            "n_sos_constraints": self.n_sos_constraints,
            "constraint_profile": "shared_kernel_shifted_centers",
            "constraint_center_radius": self.constraint_center_radius,
            "strict_slater_margin": self.strict_slater_margin,
            "constraint_center_seed_stride": self.constraint_center_seed_stride,
            "constraint_degrees": [2, 4, 6],
            "weights": {
                "quadratic": self.quadratic_weight,
                "quartic": self.quartic_weight,
                "sextic": self.sextic_weight,
            },
            "spectral_interval": [self.spectral_min, 1.0],
            "mixing": "seeded_permutation_plus_two_pairwise_givens_layers",
            "target_radius": self.target_radius,
            "target": self.target.detach().cpu().tolist(),
            "gauge_radial_bracket": [
                self.general_bisection_initial_radius,
                self.general_bisection_max_radius,
            ],
        }

    def instance_identity_payload(self):
        # These factors define H4 and H6 without materializing dense matrices.
        factor_fields = (
            "permutation", "inverse_permutation", "eigenvalues",
            "layer_1_left", "layer_1_right", "layer_1_cos", "layer_1_sin",
            "layer_2_left", "layer_2_right", "layer_2_cos", "layer_2_sin",
        )
        return {
            "Q": self.Q, "target": self.target,
            "constraint_centers": self.constraint_centers,
            "constraint_levels": self.constraint_levels,
            "weights": (self.quadratic_weight, self.quartic_weight, self.sextic_weight),
            "quadratic_factors": {
                prefix: {field: getattr(self, f"{prefix}_{field}") for field in factor_fields}
                for prefix in ("h4", "h6")
            },
        }

    def to_device(self, device):
        self._dense_quadratic_matrix_cache.clear()
        return TensorRuntimeMixin.to_device(self, device)

    def to_dtype(self, dtype):
        cast_tensors_to_dtype(self, dtype)
        self._dense_quadratic_matrix_cache.clear()
        self.dtype = dtype
        return self

    def _apply_rotation_layer(self, values, prefix, layer, *, transpose):
        left = getattr(self, f"{prefix}_layer_{layer}_left").to(device=values.device)
        right = getattr(self, f"{prefix}_layer_{layer}_right").to(device=values.device)
        if left.numel() == 0:
            return values
        cosine = getattr(self, f"{prefix}_layer_{layer}_cos").to(
            device=values.device,
            dtype=values.dtype,
        )
        sine = getattr(self, f"{prefix}_layer_{layer}_sin").to(
            device=values.device,
            dtype=values.dtype,
        )
        broadcast_shape = (1,) * (values.ndim - 1) + (-1,)
        cosine = cosine.view(*broadcast_shape)
        sine = sine.view(*broadcast_shape)
        left_values = values.index_select(-1, left)
        right_values = values.index_select(-1, right)
        if transpose:
            next_left = cosine * left_values + sine * right_values
            next_right = -sine * left_values + cosine * right_values
        else:
            next_left = cosine * left_values - sine * right_values
            next_right = sine * left_values + cosine * right_values
        return values.index_copy(-1, left, next_left).index_copy(-1, right, next_right)

    def _apply_mixing(self, values, prefix, *, transpose=False):
        if not transpose:
            permutation = getattr(self, f"{prefix}_permutation").to(device=values.device)
            mixed = values.index_select(-1, permutation)
            mixed = self._apply_rotation_layer(mixed, prefix, 1, transpose=False)
            return self._apply_rotation_layer(mixed, prefix, 2, transpose=False)
        mixed = self._apply_rotation_layer(values, prefix, 2, transpose=True)
        mixed = self._apply_rotation_layer(mixed, prefix, 1, transpose=True)
        inverse = getattr(self, f"{prefix}_inverse_permutation").to(device=values.device)
        return mixed.index_select(-1, inverse)

    def _quadratic_form_and_hx(self, values, prefix):
        mixed = self._apply_mixing(values, prefix)
        eigenvalues = getattr(self, f"{prefix}_eigenvalues").to(
            device=values.device,
            dtype=values.dtype,
        )
        weighted = mixed * eigenvalues.view(*((1,) * (mixed.ndim - 1)), -1)
        quadratic_form = torch.sum(mixed * weighted, dim=-1, keepdim=True)
        return quadratic_form, self._apply_mixing(weighted, prefix, transpose=True)

    def quadratic_form_matrix(self, degree):
        """Materialize ``H_degree`` only for a small external reference solve."""

        prefix = {4: "h4", 6: "h6"}.get(int(degree))
        if prefix is None:
            raise ValueError("degree must be 4 or 6.")
        cache_key = (prefix, self.device, self.dtype)
        matrix = self._dense_quadratic_matrix_cache.get(cache_key)
        if matrix is None:
            basis = torch.eye(self.nvar, dtype=self.Q.dtype, device=self.Q.device)
            mixed_basis = self._apply_mixing(basis, prefix)
            eigenvalues = getattr(self, f"{prefix}_eigenvalues").to(
                device=self.Q.device,
                dtype=self.Q.dtype,
            )
            matrix = (mixed_basis * eigenvalues.unsqueeze(0)) @ mixed_basis.T
            self._dense_quadratic_matrix_cache[cache_key] = matrix
        return matrix

    def _base_polynomial_value_and_gradient(self, centered):
        """Evaluate the shared convex SOS polynomial on ``(..., nvar)`` points."""

        q4, h4x = self._quadratic_form_and_hx(centered, "h4")
        q6, h6x = self._quadratic_form_and_hx(centered, "h6")
        value = (
            self.quadratic_weight * centered.square().sum(dim=-1, keepdim=True)
            + self.quartic_weight * q4.square()
            + self.sextic_weight * q6.pow(3)
        )
        gradient = (
            (2.0 * self.quadratic_weight) * centered
            + (4.0 * self.quartic_weight) * q4 * h4x
            + (6.0 * self.sextic_weight) * q6.square() * h6x
        )
        return value, gradient

    def _matched_constraint_indices(self, constraint_indices, *, batch_size, device):
        indices = torch.as_tensor(constraint_indices, device=device)
        if indices.ndim != 1 or indices.numel() != batch_size:
            raise ValueError("constraint_indices must be a vector with one entry per input point.")
        if indices.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
            raise TypeError("constraint_indices must use an integer dtype.")
        indices = indices.to(dtype=torch.long)
        if (indices < 0).any() or (indices >= self.n_sos_constraints).any():
            raise IndexError("constraint_indices contains an out-of-range SOS constraint index.")
        return indices

    def general_convex_constraint_x(self, x):
        centers = self.constraint_centers.to(device=x.device, dtype=x.dtype)
        levels = self.constraint_levels.to(device=x.device, dtype=x.dtype)
        centered = x.unsqueeze(1) - centers.unsqueeze(0)
        value, _ = self._base_polynomial_value_and_gradient(centered)
        return value.squeeze(-1) - levels.unsqueeze(0)

    def general_convex_constraint_gradient_x(self, x):
        centers = self.constraint_centers.to(device=x.device, dtype=x.dtype)
        centered = x.unsqueeze(1) - centers.unsqueeze(0)
        _, gradient = self._base_polynomial_value_and_gradient(centered)
        return gradient

    def general_convex_constraint_selected_x(self, x, constraint_indices):
        """Evaluate one specified SOS inequality per point for vectorized bisection."""

        indices = self._matched_constraint_indices(
            constraint_indices,
            batch_size=x.shape[0],
            device=x.device,
        )
        centers = self.constraint_centers.to(device=x.device, dtype=x.dtype).index_select(0, indices)
        levels = self.constraint_levels.to(device=x.device, dtype=x.dtype).index_select(0, indices)
        value, _ = self._base_polynomial_value_and_gradient(x - centers)
        return value - levels.unsqueeze(-1)

    def general_convex_constraint_selected_gradient_x(self, x, constraint_indices):
        """Return the gradient of one specified SOS inequality per point."""

        indices = self._matched_constraint_indices(
            constraint_indices,
            batch_size=x.shape[0],
            device=x.device,
        )
        centers = self.constraint_centers.to(device=x.device, dtype=x.dtype).index_select(0, indices)
        _, gradient = self._base_polynomial_value_and_gradient(x - centers)
        return gradient

class ConvexSOSPolynomialGaugeProblem(_ConvexSOSPolynomialGaugeCore):
    """High-dimensional inequality-only SOS polynomial benchmark for Hom-PGD."""

    name = "convex_sos_polynomial_gauge"


class ConvexSOSPolynomialGaugeEqProblem(_PolynomialGaugeEqualityMixin, _ConvexSOSPolynomialGaugeCore):
    """High-dimensional mixed SOS-inequality and linear-equality benchmark for Hom-ALM."""

    name = "convex_sos_polynomial_gauge_eq"
    has_eq = True

    def __init__(
        self,
        *,
        nvar=8,
        seed=0,
        n_sos_constraints=1,
        constraint_center_radius=_ConvexSOSPolynomialGaugeCore.default_constraint_center_radius,
        strict_slater_margin=_ConvexSOSPolynomialGaugeCore.default_strict_slater_margin,
        dtype=torch.float64,
        device="cpu",
    ):
        super().__init__(
            nvar=nvar,
            seed=seed,
            n_sos_constraints=n_sos_constraints,
            constraint_center_radius=constraint_center_radius,
            strict_slater_margin=strict_slater_margin,
            dtype=dtype,
            device=device,
        )
        equality_direction = _seeded_orthogonal_unit_vector(
            self.nvar,
            self.seed + 401,
            orthogonal_to=self.target_direction,
            dtype=dtype,
            device=self.device,
        )
        self.A_eq = equality_direction.unsqueeze(0)
        self.b_eq = torch.tensor([0.20], dtype=dtype, device=self.device)
        self.x_slater = 0.20 * equality_direction
        self.n_eq = 1
        self.n_constraints = self.ncon + self.n_eq
        self.eq_cons = range(self.ncon, self.ncon + self.n_eq)
        self.has_eq = True
        self.prob_para = {
            **self._base_prob_para(),
            "variant": "equality",
            "equality_rhs": float(self.b_eq.item()),
            "equality_direction": self.A_eq.detach().cpu().tolist(),
            "relative_slater_point": self.x_slater.detach().cpu().tolist(),
        }


__all__ = [
    "ConvexPolynomialGaugeEqProblem",
    "ConvexPolynomialGaugeProblem",
    "ConvexSOSPolynomialGaugeEqProblem",
    "ConvexSOSPolynomialGaugeProblem",
]

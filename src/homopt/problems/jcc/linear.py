"""Synthetic joint chance-constrained linear problem family."""

from __future__ import annotations

import copy

import numpy as np
import torch

from homopt.problems.base import (
    BoundProblemBase,
    ParametricProblemBase,
    TensorRuntimeMixin,
)

EPSILON = 1e-6


def _as_tensor(value, *, device=None, dtype=torch.float32):
    if torch.is_tensor(value):
        return value.to(device=device, dtype=dtype)
    return torch.tensor(value, dtype=dtype, device=device)


def _as_numpy(value):
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _vector_config(value, dim, *, default):
    if value is None:
        return np.full(dim, float(default), dtype=np.float32)
    array = np.asarray(value, dtype=np.float32)
    if array.ndim == 0:
        return np.full(dim, float(array.item()), dtype=np.float32)
    if array.shape != (dim,):
        raise ValueError(f"Expected shape {(dim,)}, got {array.shape}")
    return array.astype(np.float32)


def _evaluate_chance_metrics(problem, y_value):
    """Evaluate a bound JCC-linear instance using its fixed x-space API."""

    y_tensor = _as_tensor(
        y_value,
        device=getattr(problem, "device", None),
        dtype=getattr(problem, "dtype", torch.float32),
    ).view(1, -1)
    feasibility = problem.compute_scenario_feasibility(y_tensor)
    feasibility_rate = float(feasibility.mean().item())
    residual = problem.constraint_x(y_tensor, clip=True)
    max_violation = float(residual.max().item())
    return {
        "feasibility_rate": feasibility_rate,
        "chance_constraint_satisfied": bool(
            feasibility_rate >= (1.0 - float(problem.epsilon) - 1e-12) and max_violation <= 1e-6
        ),
        "max_violation": max_violation,
    }


def _coerce_jcc_input_batch(input_batch, *, n_input_dim, dtype, device, batch_size=None):
    input_tensor = _as_tensor(input_batch, device=device, dtype=dtype)
    if input_tensor.ndim == 1:
        input_tensor = input_tensor.view(1, -1)
    if input_tensor.ndim != 2 or input_tensor.shape[1] != n_input_dim:
        raise ValueError(
            f"Expected input batch shape (*, {n_input_dim}), got {tuple(input_tensor.shape)}"
        )
    if batch_size is None or input_tensor.shape[0] == batch_size:
        return input_tensor
    if input_tensor.shape[0] == 1:
        return input_tensor.expand(batch_size, -1)
    raise ValueError(
        f"Input batch size {input_tensor.shape[0]} does not match decision batch size {batch_size}."
    )


def _deterministic_residual(y, *, G, h, L, U, n_ineq):
    pieces = []
    if n_ineq > 0:
        pieces.append(torch.matmul(y, G.T) - h.view(1, -1))
    pieces.append(L.view(1, -1) - y)
    pieces.append(y - U.view(1, -1))
    return torch.cat(pieces, dim=1)


def _scenario_k_residual(input_batch, y, *, W, A, scenario_idx, clip=True):
    residual = input_batch + W[scenario_idx].view(1, -1) - torch.matmul(y, A.T)
    return torch.clamp(residual, min=0.0) if clip else residual


def _scenario_feasibility(input_batch, y, *, W, A, n_scenarios):
    scenario_feasible = torch.zeros(
        (y.shape[0], n_scenarios), dtype=y.dtype, device=y.device
    )
    for scenario_idx in range(n_scenarios):
        residual = _scenario_k_residual(
            input_batch,
            y,
            W=W,
            A=A,
            scenario_idx=scenario_idx,
            clip=True,
        )
        scenario_feasible[:, scenario_idx] = (
            residual.max(dim=1)[0] <= EPSILON
        ).to(dtype=y.dtype)
    return scenario_feasible


def _constraint_residual(
    input_batch,
    y,
    *,
    G,
    h,
    L,
    U,
    W,
    A,
    n_ineq,
    n_scenarios,
    epsilon,
    clip=True,
):
    deterministic = _deterministic_residual(y, G=G, h=h, L=L, U=U, n_ineq=n_ineq)
    feasibility = _scenario_feasibility(
        input_batch,
        y,
        W=W,
        A=A,
        n_scenarios=n_scenarios,
    )
    feasibility_rate = feasibility.mean(dim=1, keepdim=True)
    chance_violation = (1.0 - float(epsilon)) - feasibility_rate
    residual = torch.cat([deterministic, chance_violation], dim=1)
    return torch.clamp(residual, min=0.0) if clip else residual


_BOUND_TENSOR_ATTRIBUTES = (
    "p",
    "A",
    "W",
    "G",
    "h",
    "input_L",
    "input_U",
    "L",
    "U",
    "fixed_x0",
    "fixed_L",
    "fixed_U",
    "fixed_input0",
    "Q",
)

_BOUND_NUMPY_ATTRIBUTES = (
    "p_np",
    "A_np",
    "W_np",
    "G_np",
    "h_np",
    "input_L_np",
    "input_U_np",
    "L_np",
    "U_np",
    "Q_np",
)


class BoundJCCLinearProblem(BoundProblemBase, TensorRuntimeMixin):
    """Fixed x-space view of one sampled :class:`JCCLinearProblem` instance.

    The object intentionally does not implement the parametric ``(input, y)``
    protocol.  It snapshots family data plus one concrete input so exact and
    fixed-optimizer routes cannot accidentally consume an unbound family.
    """

    name = "BoundJCCLinearProblem"

    def __init__(
        self,
        family,
        input_data,
        *,
        objective_data=None,
        instance_id=None,
    ):
        super().__init__(source_family=type(family).__name__, instance_id=instance_id)
        self.config = copy.deepcopy(family.config)
        self.family_name = str(getattr(family, "name", type(family).__name__))
        self.objective_data = objective_data
        self.nvar = int(family.nvar)
        self.n_input_dim = int(family.n_input_dim)
        self.n_ineq = int(family.n_ineq)
        self.n_scenarios = int(family.n_scenarios)
        self.epsilon = float(family.epsilon)
        self.n_constraints = int(family.n_constraints)
        self.has_eq = bool(getattr(family, "has_eq", False))
        if hasattr(family, "n_eq"):
            self.n_eq = int(family.n_eq)
        self.device = torch.device(family.device)
        self.dtype = family.dtype

        for attr_name in _BOUND_TENSOR_ATTRIBUTES:
            if hasattr(family, attr_name):
                value = getattr(family, attr_name)
                setattr(self, attr_name, value.detach().clone())
        for attr_name in _BOUND_NUMPY_ATTRIBUTES:
            if hasattr(family, attr_name):
                setattr(self, attr_name, np.array(getattr(family, attr_name), copy=True))

        current_input = _coerce_jcc_input_batch(
            input_data,
            n_input_dim=self.n_input_dim,
            dtype=self.dtype,
            device=self.device,
            batch_size=None,
        )
        if current_input.shape[0] != 1:
            raise ValueError(
                "A bound JCC linear problem requires exactly one instance input; "
                f"got batch size {current_input.shape[0]}."
            )
        self.current_input = current_input.view(-1).detach().clone()

    def __str__(self):
        return (
            f"{type(self).__name__}-{self.nvar}-{self.n_ineq}-{self.n_input_dim}-"
            f"{self.n_scenarios}-instance-{self.instance_id}"
        )

    def objective_x(self, y):
        return torch.matmul(y, self.p.view(-1, 1))

    def _deterministic_residual(self, y):
        return _deterministic_residual(
            y,
            G=self.G,
            h=self.h,
            L=self.L,
            U=self.U,
            n_ineq=self.n_ineq,
        )

    def compute_scenario_k_residual(self, y, scenario_idx, clip=True):
        input_batch = self.current_input.view(1, -1).expand(y.shape[0], -1)
        return _scenario_k_residual(
            input_batch,
            y,
            W=self.W,
            A=self.A,
            scenario_idx=scenario_idx,
            clip=clip,
        )

    def compute_scenario_feasibility(self, y):
        input_batch = self.current_input.view(1, -1).expand(y.shape[0], -1)
        return _scenario_feasibility(
            input_batch,
            y,
            W=self.W,
            A=self.A,
            n_scenarios=self.n_scenarios,
        )

    def constraint_x(self, y, clip=True):
        input_batch = self.current_input.view(1, -1).expand(y.shape[0], -1)
        return _constraint_residual(
            input_batch,
            y,
            G=self.G,
            h=self.h,
            L=self.L,
            U=self.U,
            W=self.W,
            A=self.A,
            n_ineq=self.n_ineq,
            n_scenarios=self.n_scenarios,
            epsilon=self.epsilon,
            clip=clip,
        )


class BoundJCCIMProblem(BoundJCCLinearProblem):
    """Fixed x-space view of one sampled :class:`JCCIMProblem` instance."""

    name = "BoundJCCIMProblem"


class JCCLinearProblem(TensorRuntimeMixin, ParametricProblemBase):
    """Parametric chance-constrained linear family with synthetic sampled instances."""

    name = "JCCLinearProblem"
    bound_problem_cls = BoundJCCLinearProblem

    def __init__(self, config=None):
        self.config = {
            "n_var": 8,
            "n_input_dim": 4,
            "n_ineq": 4,
            "n_scenarios": 20,
            "epsilon": 0.1,
            "seed": 2025,
            "x_lower": 0.0,
            "x_upper": None,
            "y_lower": 0.0,
            "y_upper": 2.0,
            "scenario_scale": 0.1,
            "input_margin": 0.1,
            "min_input_span": 0.2,
        }
        self.config.update(dict(config or {}))
        self._build_family()
        self.is_parametric = True

    def _build_family(self):
        rng = np.random.RandomState(int(self.config["seed"]))
        self.nvar = int(self.config["n_var"])
        self.n_input_dim = int(self.config["n_input_dim"])
        self.n_ineq = int(self.config["n_ineq"])
        self.n_scenarios = int(self.config["n_scenarios"])
        self.epsilon = float(self.config["epsilon"])
        self.n_constraints = int(self.n_ineq + 2 * self.nvar + 1)

        lower = _vector_config(self.config.get("y_lower"), self.nvar, default=0.0)
        upper = _vector_config(self.config.get("y_upper"), self.nvar, default=2.0)
        span = np.maximum(upper - lower, 1e-3)
        fixed_x0 = lower + 0.65 * span

        A = rng.uniform(0.2, 1.0, size=(self.n_input_dim, self.nvar)).astype(np.float32)
        W = rng.uniform(0.0, float(self.config["scenario_scale"]), size=(self.n_scenarios, self.n_input_dim)).astype(np.float32)
        G = rng.uniform(-0.5, 0.75, size=(self.n_ineq, self.nvar)).astype(np.float32) if self.n_ineq > 0 else np.zeros((0, self.nvar), dtype=np.float32)
        h_margin = rng.uniform(0.1, 0.4, size=(self.n_ineq,)).astype(np.float32) if self.n_ineq > 0 else np.zeros((0,), dtype=np.float32)
        h = (G @ fixed_x0 + h_margin).astype(np.float32)
        p = rng.uniform(-1.0, 1.0, size=(self.nvar,)).astype(np.float32)

        input_lower = _vector_config(self.config.get("x_lower"), self.n_input_dim, default=0.0)
        raw_input_upper = (A @ fixed_x0 - W.max(axis=0) - float(self.config["input_margin"])).astype(np.float32)
        min_input_span = float(self.config["min_input_span"])
        derived_input_upper = np.maximum(raw_input_upper, input_lower + min_input_span)
        input_upper_cfg = self.config.get("x_upper")
        input_upper = (
            derived_input_upper
            if input_upper_cfg is None
            else np.maximum(_vector_config(input_upper_cfg, self.n_input_dim, default=1.0), input_lower + min_input_span)
        )

        self.p_np = p
        self.A_np = A
        self.W_np = W
        self.G_np = G
        self.h_np = h
        self.input_L_np = input_lower
        self.input_U_np = input_upper
        self.L_np = lower
        self.U_np = upper

        self.p = torch.tensor(self.p_np, dtype=torch.float32)
        self.A = torch.tensor(self.A_np, dtype=torch.float32)
        self.W = torch.tensor(self.W_np, dtype=torch.float32)
        self.G = torch.tensor(self.G_np, dtype=torch.float32)
        self.h = torch.tensor(self.h_np, dtype=torch.float32)
        self.input_L = torch.tensor(self.input_L_np, dtype=torch.float32)
        self.input_U = torch.tensor(self.input_U_np, dtype=torch.float32)
        self.L = torch.tensor(self.L_np, dtype=torch.float32)
        self.U = torch.tensor(self.U_np, dtype=torch.float32)
        self.fixed_x0 = torch.tensor(fixed_x0, dtype=torch.float32)
        self.fixed_L = self.L.clone()
        self.fixed_U = self.U.clone()
        self.fixed_input0 = 0.5 * (self.input_L + self.input_U)
        self.device = torch.device("cpu")
        self.dtype = torch.float32

    def __str__(self):
        return (
            f"JCCLinearProblem-{self.nvar}-{self.n_ineq}-{self.n_input_dim}-"
            f"{self.n_scenarios}"
        )

    def sample_instances(self, n_samples, seed=2025, **kwargs):
        del kwargs
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(seed))
        u = torch.rand((int(n_samples), self.n_input_dim), generator=generator, dtype=torch.float32)
        samples = self.input_L.cpu() + u * (self.input_U.cpu() - self.input_L.cpu())
        return samples.to(device=self.device, dtype=self.dtype)

    def instance_batch_metadata(self, *, n_instances, seed):
        del n_instances, seed
        return {
            "n_scenarios": int(self.n_scenarios),
            "n_input_dim": int(self.n_input_dim),
        }

    def _build_bound_instance(self, input_data, objective_data=None, *, instance_id=None):
        """Bind one sampled input to an explicit fixed x-space problem."""

        return self.bound_problem_cls(
            self,
            input_data,
            objective_data=objective_data,
            instance_id=instance_id,
        )

    def _coerce_input_batch(self, input_batch, device, batch_size=None):
        return _coerce_jcc_input_batch(
            input_batch,
            n_input_dim=self.n_input_dim,
            dtype=self.dtype,
            device=device,
            batch_size=batch_size,
        )

    def objective_xy(self, input_params, y, objective_batch=None):
        del input_params, objective_batch
        return torch.matmul(y, self.p.view(-1, 1))

    def _deterministic_residual(self, y):
        return _deterministic_residual(
            y,
            G=self.G,
            h=self.h,
            L=self.L,
            U=self.U,
            n_ineq=self.n_ineq,
        )

    def compute_scenario_k_residual(self, input_params, y, scenario_idx, clip=True):
        input_batch = self._coerce_input_batch(input_params, y.device, batch_size=y.shape[0])
        return _scenario_k_residual(
            input_batch,
            y,
            W=self.W,
            A=self.A,
            scenario_idx=scenario_idx,
            clip=clip,
        )

    def compute_scenario_feasibility(self, input_params, y):
        input_batch = self._coerce_input_batch(input_params, y.device, batch_size=y.shape[0])
        return _scenario_feasibility(
            input_batch,
            y,
            W=self.W,
            A=self.A,
            n_scenarios=self.n_scenarios,
        )

    def constraint_residual_xy(self, input_params, y, clip=True):
        input_batch = self._coerce_input_batch(input_params, y.device, batch_size=y.shape[0])
        return _constraint_residual(
            input_batch,
            y,
            G=self.G,
            h=self.h,
            L=self.L,
            U=self.U,
            W=self.W,
            A=self.A,
            n_ineq=self.n_ineq,
            n_scenarios=self.n_scenarios,
            epsilon=self.epsilon,
            clip=clip,
        )


class JCCIMProblem(JCCLinearProblem):
    """Legacy-style joint chance-constrained inventory/IM linear family.

    This family keeps the same package-native parametric contract as
    ``JCCLinearProblem`` while matching the old Homeomorphic_Projection JCCIM
    structure more closely:

    - linear objective ``p^T y``
    - sampled scenario constraints ``A y >= x + w_i``
    - deterministic side constraints ``G y <= h`` and box bounds

    The current package uses the same exact-solver baselines for both families,
    so this class only owns the family generation logic and legacy-facing shape
    conventions.
    """

    name = "JCCIMProblem"
    bound_problem_cls = BoundJCCIMProblem

    def __init__(self, config=None):
        translated = dict(config or {})
        if "n_eq" in translated and "n_input_dim" not in translated:
            translated["n_input_dim"] = translated.pop("n_eq")
        super().__init__(config=translated)
        self.n_eq = int(self.n_input_dim)

    def _build_family(self):
        rng = np.random.RandomState(int(self.config["seed"]))
        self.nvar = int(self.config["n_var"])
        self.n_input_dim = int(self.config["n_input_dim"])
        self.n_eq = int(self.n_input_dim)
        self.n_ineq = int(self.config["n_ineq"])
        self.n_scenarios = int(self.config["n_scenarios"])
        self.epsilon = float(self.config["epsilon"])
        self.n_constraints = int(self.n_ineq + 2 * self.nvar + 1)

        lower = _vector_config(self.config.get("y_lower"), self.nvar, default=0.0)
        upper = _vector_config(self.config.get("y_upper"), self.nvar, default=2.0)
        span = np.maximum(upper - lower, 1e-3)
        fixed_x0 = lower + 0.55 * span

        Q = np.diag(rng.uniform(0.0, 0.5, size=(self.nvar,)).astype(np.float32))
        p = rng.uniform(-1.0, 1.0, size=(self.nvar,)).astype(np.float32)
        A = rng.uniform(-1.0, 1.0, size=(self.n_input_dim, self.nvar)).astype(np.float32)
        row_norm = np.linalg.norm(A, axis=1, keepdims=True)
        A = A / np.maximum(row_norm, 1e-2)
        W = rng.uniform(0.0, float(self.config["scenario_scale"]), size=(self.n_scenarios, self.n_input_dim)).astype(np.float32)
        G = rng.uniform(-1.0, 1.0, size=(self.n_ineq, self.nvar)).astype(np.float32) if self.n_ineq > 0 else np.zeros((0, self.nvar), dtype=np.float32)
        h_margin = rng.uniform(0.15, 0.45, size=(self.n_ineq,)).astype(np.float32) if self.n_ineq > 0 else np.zeros((0,), dtype=np.float32)
        h = (G @ fixed_x0 + h_margin).astype(np.float32)

        input_margin = float(self.config["input_margin"])
        feasible_ceiling = (A @ fixed_x0 - W.max(axis=0) - input_margin).astype(np.float32)
        input_lower_cfg = self.config.get("x_lower")
        input_upper_cfg = self.config.get("x_upper")
        min_input_span = float(self.config["min_input_span"])
        if input_upper_cfg is None:
            input_upper = feasible_ceiling
        else:
            input_upper = _vector_config(input_upper_cfg, self.n_input_dim, default=1.0)
        if input_lower_cfg is None:
            input_lower = input_upper - np.maximum(np.abs(input_upper) * 0.35, min_input_span)
        else:
            input_lower = _vector_config(input_lower_cfg, self.n_input_dim, default=0.0)
        input_upper = np.maximum(input_upper, input_lower + min_input_span)

        self.Q_np = Q.astype(np.float32)
        self.p_np = p
        self.A_np = A
        self.W_np = W
        self.G_np = G
        self.h_np = h
        self.input_L_np = input_lower.astype(np.float32)
        self.input_U_np = input_upper.astype(np.float32)
        self.L_np = lower
        self.U_np = upper

        self.Q = torch.tensor(self.Q_np, dtype=torch.float32)
        self.p = torch.tensor(self.p_np, dtype=torch.float32)
        self.A = torch.tensor(self.A_np, dtype=torch.float32)
        self.W = torch.tensor(self.W_np, dtype=torch.float32)
        self.G = torch.tensor(self.G_np, dtype=torch.float32)
        self.h = torch.tensor(self.h_np, dtype=torch.float32)
        self.input_L = torch.tensor(self.input_L_np, dtype=torch.float32)
        self.input_U = torch.tensor(self.input_U_np, dtype=torch.float32)
        self.L = torch.tensor(self.L_np, dtype=torch.float32)
        self.U = torch.tensor(self.U_np, dtype=torch.float32)
        self.fixed_x0 = torch.tensor(fixed_x0, dtype=torch.float32)
        self.fixed_L = self.L.clone()
        self.fixed_U = self.U.clone()
        self.fixed_input0 = 0.5 * (self.input_L + self.input_U)
        self.device = torch.device("cpu")
        self.dtype = torch.float32

    def __str__(self):
        return (
            f"JCCIMProblem-{self.nvar}-{self.n_ineq}-{self.n_eq}-"
            f"{self.n_scenarios}"
        )


__all__ = [
    "BoundJCCIMProblem",
    "BoundJCCLinearProblem",
    "JCCIMProblem",
    "JCCLinearProblem",
]

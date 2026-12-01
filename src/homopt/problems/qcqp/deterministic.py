"""Deterministic single-instance QCQP problem."""

import torch

from homopt.problems.base import BaseProblem, TensorRuntimeMixin
from homopt.problems.calculus import (
    autograd_penalty_gradient,
    transformed_objective,
    transformed_objective_gradient,
)
from homopt.utils import resolve_torch_dtype


class QCOpt(BaseProblem, TensorRuntimeMixin):
    def __init__(self, config, *, device=None, dtype=None) -> None:
        self.device = torch.device("cpu" if device is None else device)
        self.dtype = resolve_torch_dtype(dtype, default=torch.float32)

        def _tensor(value):
            return torch.as_tensor(value, device=self.device, dtype=self.dtype)

        self.Q = _tensor(config['Q'])
        self.p = _tensor(config['p'])

        self.U = _tensor(config['U'])
        self.L = _tensor(config['L'])
        # Linear constraints
        self.A = _tensor(config['A']) if config['A'] is not None else None # m * n
        self.b = _tensor(config['b']) if config['b'] is not None else None # m * 1
        # quadratic constraints
        self.Qq = _tensor(config['Qq']) if config['Qq'] is not None else None # m * n * n
        self.pq = _tensor(config['pq']) if config['pq'] is not None else None # m * n
        self.bq = _tensor(config['bq']) if config['bq'] is not None else None # m * 1
        self.R = _tensor(config.get('R', 100)) if config.get('R', 100) is not None else None # 1 * 1
        self._refresh_solver_parameters()

        self.nvar = self.p.shape[0]
        # linear + quadratic + l/u
        self.n_lin = self.A.shape[0] if self.A is not None else 0
        self.n_qua = self.Qq.shape[0] if self.Qq is not None else 0
        self.ncon = self.n_lin + self.n_qua + self.nvar * 2 + 1 # linear + quadratic + box constraints
        self.ineq_cons = range(self.ncon)
        self.eq_cons = None

    def _refresh_solver_parameters(self):
        """Keep the exact-solver payload on CPU without losing numeric precision."""

        def _numpy(value):
            if value is None:
                return None
            return value.detach().cpu().numpy()

        self.prob_para = [
            _numpy(self.Q),
            _numpy(self.p),
            _numpy(self.A),
            _numpy(self.b),
            _numpy(self.Qq),
            _numpy(self.pq),
            _numpy(self.bq),
            _numpy(self.L),
            _numpy(self.U),
            _numpy(self.R),
        ]

    def to_dtype(self, dtype):
        super().to_dtype(dtype)
        self._refresh_solver_parameters()
        return self

    def __str__(self):
        return 'NonConvex_QC_Opt'

    def instance_identity_payload(self):
        return {
            "Q": self.Q, "p": self.p,
            "A": self.A, "b": self.b,
            "Qq": self.Qq, "pq": self.pq, "bq": self.bq,
            "L": self.L, "U": self.U, "R": self.R,
        }

    def ineq_resid(self, input, x, clip=True):
        """Compute inequality residual"""
        """
        Compute constraint violations for:
        - Linear constraints: Ax <= b
        - Quadratic constraints: 1/2 x^T Qq_i x + pq_i^T x <= bq_i
        - Box constraints: L <= x <= U
        """
        resids = []

        # Linear constraints
        if self.A is not None:
            lin_res = torch.matmul(x, self.A.T) - self.b
            resids.append(lin_res)

        # Quadratic constraints
        if self.Qq is not None:
            q = 0.5 * torch.sum(torch.matmul(self.Qq, x.T).permute(2, 0, 1) * x, dim=-1)
            p = torch.matmul(x, self.pq.T)
            quad_red = q + p - self.bq
            resids.append(quad_red)

        # Box constraints
        lbound = self.L - x
        ubound = x - self.U
        r_ball = (x**2).sum(-1, keepdim=True) - self.R**2
        resids += [lbound, ubound, r_ball]

        resids = torch.cat(resids, dim=1)
        if clip:
            return torch.clamp(resids, min=0)
        else:
            return resids

    def objective_x(self, x):
        return torch.sum(0.5 * (x @ self.Q) * x + self.p * x, dim=-1, keepdim=True)

    def gradient_objective_x(self, x):
        """Compute gradient of objective function with respect to x
        Args:
            x: input points (batch_size x n)
        Returns:
            gradient (batch_size x n)
        """
        sym_q = 0.5 * (self.Q + self.Q.T)
        return x @ sym_q + self.p

    def constraint_x(self, x, clip=True):
        """
        Compute constraint violations for:
        - Linear constraints: Ax <= b
        - Quadratic constraints: 1/2 x^T Qq_i x + pq_i^T x <= bq_i
        - Box constraints: L <= x <= U
        - R-ball constraint: x^2 <= R^2
        """
        resids = []

        # Linear constraints
        if self.A is not None:
            lin_res = torch.matmul(x, self.A.T) - self.b
            resids.append(lin_res)

        # Quadratic constraints
        if self.Qq is not None:
            q = 0.5 * torch.sum(torch.matmul(self.Qq, x.T).permute(2, 0, 1) * x, dim=-1)
            p = torch.matmul(x, self.pq.T)
            quad_red = q + p - self.bq
            resids.append(quad_red)

        # Box constraints
        lbound = self.L - x
        ubound = x - self.U
        resids += [lbound, ubound]

        # R-ball constraint
        r_ball_res = (x**2).sum(-1, keepdim=True) - self.R**2
        resids.append(r_ball_res)

        resids = torch.cat(resids, dim=1)
        if clip:
            return torch.clamp(resids, min=0)
        else:
            return resids

    def gradient_penalty_x(self, x):
        return autograd_penalty_gradient(self, x)

    def _constraint_jacobian_x(self, x):
        batch_size, nvar = x.shape
        grad_components = []

        if self.A is not None:
            grad_components.append(self.A.unsqueeze(0).expand(batch_size, -1, -1))

        if self.Qq is not None:
            sym_q = 0.5 * (self.Qq + self.Qq.transpose(-1, -2))
            grad_quad = torch.einsum("bn,mnk->bmk", x, sym_q) + self.pq.unsqueeze(0)
            grad_components.append(grad_quad)

        eye = torch.eye(nvar, device=x.device, dtype=x.dtype).unsqueeze(0).expand(batch_size, -1, -1)
        grad_components.append(-eye)
        grad_components.append(eye)
        grad_components.append(2.0 * x.unsqueeze(1))

        return torch.cat(grad_components, dim=1)

    def gradient_constraint_x(self, x, clip=True, dual_var = None, method = 'autograd'):
        """Compute gradient of constraint function with respect to x
        Args:
            x: input points (batch_size x n)
        Returns:
            gradient (batch_size x num_constraints x n)
        """
        if method == 'autograd':
            x_detached = x.detach().requires_grad_(True)
            if dual_var is None:
                violation = self.constraint_x(x_detached, clip=clip).sum(-1)
            else:
                violation = (self.constraint_x(x_detached, clip=clip) * dual_var).sum(-1)
            grad = torch.autograd.grad(violation, x_detached, create_graph=False)[0]
        elif method == 'explicit':
            grad = self._constraint_jacobian_x(x)
            if clip:
                active = (self.constraint_x(x, clip=False) > 0).to(dtype=x.dtype).unsqueeze(-1)
                grad = grad * active
            if dual_var is None:
                grad = grad.sum(1)
            else:
                grad = (grad * dual_var.unsqueeze(-1)).sum(1)
        else:
            raise ValueError(f"Unsupported QCOpt constraint gradient method: {method}")
        return grad

    def gradient_lagrangian_x(
        self,
        x,
        dual_var,
        *,
        penalty_coef=None,
        proximal_coef=None,
        x_outer=None,
        method="explicit",
    ):
        if method == "autograd":
            x_detached = x.detach().requires_grad_(True)
            residual = self.constraint_x(x_detached, clip=False)
            objective = self.objective_x(x_detached)
            lagrangian = objective
            if dual_var is not None:
                lagrangian = lagrangian + (residual * dual_var).sum(dim=1, keepdim=True)
            if penalty_coef is not None and float(penalty_coef) != 0.0:
                violation = torch.clamp(residual, min=0)
                lagrangian = lagrangian + 0.5 * float(penalty_coef) * (violation * violation).sum(dim=1, keepdim=True)
            if proximal_coef is not None and x_outer is not None and float(proximal_coef) != 0.0:
                lagrangian = lagrangian + 0.5 * float(proximal_coef) * ((x_detached - x_outer) ** 2).sum(dim=1, keepdim=True)
            return torch.autograd.grad(lagrangian.sum(), x_detached, create_graph=False)[0]

        if method != "explicit":
            raise ValueError(f"Unsupported QCOpt lagrangian gradient method: {method}")

        residual = self.constraint_x(x, clip=False)
        jacobian = self._constraint_jacobian_x(x)
        grad = self.gradient_objective_x(x)
        if dual_var is not None:
            grad = grad + torch.einsum("bm,bmn->bn", dual_var, jacobian)
        if penalty_coef is not None and float(penalty_coef) != 0.0:
            violation = torch.clamp(residual, min=0)
            grad = grad + float(penalty_coef) * torch.einsum("bm,bmn->bn", violation, jacobian)
        if proximal_coef is not None and x_outer is not None and float(proximal_coef) != 0.0:
            grad = grad + float(proximal_coef) * (x - x_outer)
        return grad

    def objective_z(self, z, hom_map=None, hom_map_method="autograd"):
        return transformed_objective(self, z, hom_map, hom_map_method)

    def gradient_objective_z(self, z, hom_map=None, method="autograd", hom_map_method="autograd", x=None, hom_state=None):
        """Compute gradient of objective function with respect to z using chain rule
        Args:
            z: input points in unit ball (1 x n)
            gauge_map: homeomorphism mapping from unit ball to feasible set
        Returns:
            gradient (1 x n)
        """
        return transformed_objective_gradient(
            self,
            z,
            hom_map,
            method=method,
            hom_map_method=hom_map_method,
            x=x,
            hom_state=hom_state,
        )

__all__ = ["QCOpt"]

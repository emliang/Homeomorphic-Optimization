"""Joint chance-constrained DC-OPF implementation."""

from __future__ import annotations

from functools import partial

import numpy as np
import torch

from homopt.problems.base import (
    BoundProblemBase,
    ParametricProblemBase,
)
from homopt.problems.opf_cases import load_pglib_opf_case
from homopt.problems.jcc.surrogates import normalize_jcc_lagrangian_surrogate_config
from homopt.utils import resolve_torch_dtype

try:
    from pypower.idx_brch import BR_X, F_BUS, RATE_A, T_BUS
    from pypower.idx_bus import BUS_I, BUS_TYPE, PD, PQ, REF
    from pypower.idx_gen import GEN_BUS, PMAX, PMIN
except ImportError as exc:  # pragma: no cover - dependency availability varies by env
    _PYPOWER_IMPORT_ERROR = exc
else:  # pragma: no cover - simple import branch
    _PYPOWER_IMPORT_ERROR = None

EPSILON = 1e-4
BASEMVA = 100.0


def _require_powerflow_dependencies():
    if _PYPOWER_IMPORT_ERROR is not None:
        raise ImportError(
            "JCC-DC-OPF requires pypower. Install with: pip install pypower"
        ) from _PYPOWER_IMPORT_ERROR


def _as_tensor(value, *, device=None, dtype=None):
    if torch.is_tensor(value):
        kwargs = {}
        if device is not None:
            kwargs["device"] = device
        if dtype is not None:
            kwargs["dtype"] = dtype
        return value.to(**kwargs) if kwargs else value
    return torch.tensor(value, dtype=dtype or torch.float32, device=device)


def _as_numpy(value):
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _sampled_chance_metrics(scenario_feasible, *, epsilon):
    """Evaluate the exact finite-sample chance condition from a feasibility mask.

    This is deliberately an *evaluation* quantity.  The binary feasibility
    mask has no useful autograd path, so fixed-instance ALM uses the separate
    ``lagrangian_constraint_x`` surrogate exposed by the bound problem below.
    """

    epsilon = float(epsilon)
    if not 0.0 <= epsilon <= 1.0:
        raise ValueError(f"JCC epsilon must lie in [0, 1], got {epsilon}.")
    feasibility_rate = scenario_feasible.mean(dim=1, keepdim=True)
    chance_residual = (1.0 - epsilon) - feasibility_rate
    return {
        "scenario_feasibility": scenario_feasible,
        "feasibility_rate": feasibility_rate,
        "chance_residual": chance_residual,
        "chance_violation": torch.clamp(chance_residual, min=0),
    }


class JCCDCOPFProblem(ParametricProblemBase):
    """Parametric joint chance-constrained DC-OPF family.

    This object owns scenario sampling and the batched ``(input_params, y)``
    learning contract only.  A fixed solver must consume the explicit
    :class:`BoundJCCDCOPFProblem` returned by :meth:`bind_instance`, never this
    unbound family.
    """

    name = "JCCDCOPFProblem"

    _RUNTIME_TENSOR_ATTRS = (
        "cost_c2",
        "cost_c1",
        "P_min",
        "P_max",
        "P_demand_nominal",
        "S_max",
        "theta_min",
        "theta_max",
        "B_bus_reduced",
        "B_line_reduced",
        "demand_scenarios",
        "B_bus_reduced_inv_tensor",
        "B_bus_tensor",
        "B_line_tensor",
        "cost_c2_slack",
        "cost_c1_slack",
        "P_slack_min",
        "P_slack_max",
        "gen_to_bus_reduced_matrix",
        "demand_reduced_base",
    )

    def __init__(self, num_bus=30, config=None):
        _require_powerflow_dependencies()
        self.device = torch.device("cpu")
        self.dtype = torch.float32
        self.config = {
            "n_scenarios": 20,
            "epsilon": 0.05,
            "demand_std": 0.1,
            "seed": 2025,
            "pglib_case_name": None,
            "pglib_data_dir": None,
            "download_if_missing": True,
            **(config or {}),
        }
        self.ppc = self._load_case_data(num_bus, self.config)
        self.case_name = f"pglib_opf_case{int(num_bus)}"
        self._extract_case_data()
        self._setup_matrices()
        self._setup_constraints()
        self._generate_scenarios()
        # Keep tensor data ready for sampling and batched parametric evaluation.
        # Fixed x-space objective/constraint methods live on BoundJCCDCOPFProblem.
        self.to_device(self.device)
        self.is_parametric = True

    def instance_identity_payload(self):
        """Describe the immutable JCC family, excluding sampled scenarios.

        ``config["seed"]`` only selects the default scenario draw.  Every
        parametric training or evaluation route binds an explicit sampled
        batch, whose metadata and input fingerprint carry that sampling seed.
        Treating it as family state would make a held-out evaluation-seed
        change invalidate an otherwise identical learned mapping.
        """

        payload = super().instance_identity_payload()
        config = dict(payload.get("config") or {})
        config.pop("seed", None)
        payload["config"] = config
        return payload

    @staticmethod
    def _load_case_data(num_bus, config):
        return load_pglib_opf_case(
            int(num_bus),
            case_name=config.get("pglib_case_name"),
            data_dir=config.get("pglib_data_dir"),
            download_if_missing=bool(config.get("download_if_missing", True)),
        )

    def _extract_case_data(self):
        self.bus = self.ppc["bus"].copy()
        self.gen = self.ppc["gen"].copy()
        self.branch = self.ppc["branch"].copy()
        self.gencost = self.ppc["gencost"].copy()

        self.n_bus = self.bus.shape[0]
        self.n_gen = self.gen.shape[0]
        self.n_branch = self.branch.shape[0]
        self.n_scenarios = self.config["n_scenarios"]
        self.n_angle_vars = self.n_bus - 1
        self.ncon = 1
        self.n_eq = 0
        self.ineq_cons = range(self.ncon)
        self.eq_cons = None

        self.bus_ids = np.asarray(self.bus[:, BUS_I], dtype=int)
        self.bus_id_to_idx = {int(bus_id): idx for idx, bus_id in enumerate(self.bus_ids)}
        if len(self.bus_id_to_idx) != self.n_bus:
            raise ValueError("MATPOWER case contains duplicate bus IDs.")
        ref_buses = np.where(self.bus[:, BUS_TYPE] == REF)[0]
        self.ref_bus = ref_buses[0] if len(ref_buses) > 0 else 0
        self.ref_bus_id = int(self.bus_ids[self.ref_bus])
        self.non_slack_idx = np.where(self.bus[:, BUS_TYPE] != REF)[0]
        slack_generators = np.where(np.asarray(self.gen[:, GEN_BUS], dtype=int) == self.ref_bus_id)[0]
        if len(slack_generators) == 0:
            raise ValueError(
                f"MATPOWER reference bus {self.ref_bus_id} has no associated generator."
            )
        self.slack_gen = int(slack_generators[0])
        self.PQ_bus_flag = (self.bus[:, BUS_TYPE] == PQ).astype(int)
        try:
            self.gen_bus = np.asarray(
                [self.bus_id_to_idx[int(bus_id)] for bus_id in self.gen[:, GEN_BUS]],
                dtype=int,
            )
        except KeyError as exc:
            raise ValueError(f"Generator references unknown MATPOWER bus ID {exc.args[0]}.") from exc

        bus_to_angle_idx = []
        angle_idx = 0
        for bus_idx in range(self.n_bus):
            if bus_idx != self.ref_bus:
                bus_to_angle_idx.append([bus_idx, angle_idx])
                angle_idx += 1
        self.bus_to_angle_idx = np.array(bus_to_angle_idx)

    def _setup_matrices(self):
        self.B_bus = np.zeros((self.n_bus, self.n_bus))
        self.B_line = np.zeros((self.n_branch, self.n_bus))

        self.branch_bus_indices = np.empty((self.n_branch, 2), dtype=int)
        for branch_idx, branch in enumerate(self.branch):
            try:
                from_bus = self.bus_id_to_idx[int(branch[F_BUS])]
                to_bus = self.bus_id_to_idx[int(branch[T_BUS])]
            except KeyError as exc:
                raise ValueError(f"Branch references unknown MATPOWER bus ID {exc.args[0]}.") from exc
            self.branch_bus_indices[branch_idx] = (from_bus, to_bus)
            reactance = branch[BR_X]
            susceptance = 1.0 / reactance if reactance != 0 else 1000.0
            self.B_bus[from_bus, from_bus] += susceptance
            self.B_bus[to_bus, to_bus] += susceptance
            self.B_bus[from_bus, to_bus] -= susceptance
            self.B_bus[to_bus, from_bus] -= susceptance
            self.B_line[branch_idx, from_bus] = susceptance
            self.B_line[branch_idx, to_bus] = -susceptance

        self.B_bus_reduced = np.delete(np.delete(self.B_bus, self.ref_bus, axis=0), self.ref_bus, axis=1)
        self.B_line_reduced = np.delete(self.B_line, self.ref_bus, axis=1)
        self.B_bus_tensor = torch.tensor(self.B_bus, dtype=self.dtype, device=self.device)
        self.B_line_tensor = torch.tensor(self.B_line, dtype=self.dtype, device=self.device)
        try:
            self.B_bus_reduced_inv = np.linalg.inv(self.B_bus_reduced)
        except np.linalg.LinAlgError:
            self.B_bus_reduced_inv = np.linalg.pinv(self.B_bus_reduced)
        self.B_bus_reduced_inv_tensor = torch.tensor(
            self.B_bus_reduced_inv,
            dtype=self.dtype,
            device=self.device,
        )

    def _setup_constraints(self):
        non_slack_gen_pmin = np.delete(self.gen[:, PMIN], self.slack_gen) / BASEMVA
        non_slack_gen_pmax = np.delete(self.gen[:, PMAX], self.slack_gen) / BASEMVA
        non_slack_gen_cost = np.delete(self.gencost, self.slack_gen, axis=0)
        self.non_slack_gen_indices = np.delete(np.arange(self.n_gen), self.slack_gen)

        active_gens = non_slack_gen_pmax > 1e-6
        if not np.any(active_gens):
            active_gens[0] = True

        self.active_gen_mask = active_gens
        self.P_min = non_slack_gen_pmin[active_gens]
        self.P_max = non_slack_gen_pmax[active_gens]
        self.n_gen_vars = len(self.P_min)
        self.nvar = self.n_gen_vars

        self.P_slack_min = self.gen[self.slack_gen, PMIN] / BASEMVA
        self.P_slack_max = self.gen[self.slack_gen, PMAX] / BASEMVA
        self.P_demand_nominal = self.bus[:, PD] / BASEMVA
        self.S_max = self.branch[:, RATE_A] / BASEMVA
        self.S_max[self.S_max == 0] = 2.0
        self.theta_min = np.full(self.n_angle_vars, -np.pi / 3)
        self.theta_max = np.full(self.n_angle_vars, np.pi / 3)

        self.cost_c2 = np.maximum(non_slack_gen_cost[active_gens, 4], 0.1)
        self.cost_c1 = non_slack_gen_cost[active_gens, 5]
        self.cost_c2_slack = np.maximum(self.gencost[self.slack_gen, 4], 0.1)
        self.cost_c1_slack = self.gencost[self.slack_gen, 5]

    def _draw_scenarios(self, *, n_instances=1, seed=None):
        rng = np.random.RandomState(self.config["seed"] if seed is None else seed)
        return rng.normal(
            1,
            self.config["demand_std"],
            (int(n_instances), self.n_scenarios, self.n_bus),
        ).astype(np.float32)

    def _generate_scenarios(self):
        self.demand_scenarios = self._draw_scenarios(n_instances=1, seed=self.config["seed"])[0]
        return self.demand_scenarios

    def sample_instances(self, n_samples, seed=2025, **kwargs):
        del kwargs
        return _as_tensor(
            self._draw_scenarios(n_instances=n_samples, seed=seed),
            device=self.device,
            dtype=self.dtype,
        )

    def instance_batch_metadata(self, *, n_instances, seed):
        del n_instances, seed
        return {
            "n_scenarios": int(self.n_scenarios),
            "num_bus": int(self.n_bus),
            "demand_std": float(self.config["demand_std"]),
        }

    def _build_bound_instance(
        self,
        input_data,
        objective_data=None,
        *,
        instance_id=None,
    ):
        return BoundJCCDCOPFProblem(
            self,
            input_data,
            objective_data=objective_data,
            instance_id=instance_id,
        )

    def _set_runtime(self, *, device, dtype):
        for attr_name in self._RUNTIME_TENSOR_ATTRS:
            if hasattr(self, attr_name):
                setattr(
                    self,
                    attr_name,
                    _as_tensor(getattr(self, attr_name), device=device, dtype=dtype),
                )
        self.device = torch.device(device)
        self.dtype = dtype
        return self

    def to_device(self, device):
        return self._set_runtime(device=torch.device(device), dtype=self.dtype)

    def to_dtype(self, dtype):
        return self._set_runtime(
            device=self.device,
            dtype=resolve_torch_dtype(dtype, default=torch.float32),
        )

    def _precompute_mapping_matrices(self):
        matrix = np.zeros((self.n_bus - 1, self.n_gen_vars))
        gen_col = 0
        for non_slack_idx, gen_idx in enumerate(self.non_slack_gen_indices):
            if not self.active_gen_mask[non_slack_idx]:
                continue
            bus_idx = self.gen_bus[gen_idx]
            if bus_idx != self.ref_bus:
                reduced_bus_idx = bus_idx if bus_idx < self.ref_bus else bus_idx - 1
                matrix[reduced_bus_idx, gen_col] = 1.0
            gen_col += 1
        self.gen_to_bus_reduced_matrix = torch.tensor(matrix, dtype=self.dtype, device=self.device)

        demand_reduced = torch.zeros(self.n_bus - 1, dtype=self.dtype, device=self.device)
        P_demand_tensor = _as_tensor(self.P_demand_nominal, device=self.device, dtype=self.dtype)
        for bus_idx, demand_val in enumerate(P_demand_tensor):
            if bus_idx != self.ref_bus:
                reduced_idx = bus_idx if bus_idx < self.ref_bus else bus_idx - 1
                demand_reduced[reduced_idx] = demand_val
        self.demand_reduced_base = demand_reduced

    def _scenario_tensor(self, scenario_k, device, dtype=None):
        if isinstance(scenario_k, int):
            scenario_tensor = self.demand_scenarios[scenario_k]
        else:
            scenario_tensor = scenario_k
        return _as_tensor(scenario_tensor, device=device, dtype=dtype)

    def _coerce_scenario_batch(self, input_batch, device, batch_size=None, dtype=None):
        if input_batch is None:
            return None
        scenario_batch = _as_tensor(input_batch, device=device, dtype=dtype)
        if scenario_batch.ndim == 2 and tuple(scenario_batch.shape) == (self.n_scenarios, self.n_bus):
            scenario_batch = scenario_batch.unsqueeze(0)
        elif scenario_batch.ndim != 3 or tuple(scenario_batch.shape[1:]) != (self.n_scenarios, self.n_bus):
            return None
        if batch_size is None or scenario_batch.shape[0] == batch_size:
            return scenario_batch
        if scenario_batch.shape[0] == 1:
            return scenario_batch.expand(batch_size, -1, -1)
        raise ValueError(
            f"Scenario batch size {scenario_batch.shape[0]} does not match decision batch size {batch_size}."
        )

    def _compute_slack_generation(self, P_g, scenario_k):
        scenario_tensor = self._scenario_tensor(scenario_k, P_g.device, dtype=P_g.dtype)
        demand_nominal = self.P_demand_nominal.to(device=P_g.device, dtype=P_g.dtype)
        total_demand = (demand_nominal.unsqueeze(0) * scenario_tensor).sum(dim=1, keepdim=True)
        total_non_slack_gen = P_g.sum(dim=1, keepdim=True)
        return total_demand - total_non_slack_gen

    def _compute_theta_from_power_balance(self, P_g, scenario_k):
        scenario_tensor = self._scenario_tensor(scenario_k, P_g.device, dtype=P_g.dtype)
        if not hasattr(self, "gen_to_bus_reduced_matrix"):
            self._precompute_mapping_matrices()
        generator_matrix = self.gen_to_bus_reduced_matrix.to(device=P_g.device, dtype=P_g.dtype)
        bus_inverse = self.B_bus_reduced_inv_tensor.to(device=P_g.device, dtype=P_g.dtype)
        demand_nominal = self.P_demand_nominal.to(device=P_g.device, dtype=P_g.dtype)
        p_reduced = torch.matmul(P_g, generator_matrix.T)
        demand_scenario_k = demand_nominal.unsqueeze(0) * scenario_tensor
        d_reduced = demand_scenario_k[:, self.non_slack_idx]
        net_injection = p_reduced - d_reduced
        return torch.matmul(net_injection, bus_inverse.T)

    def _create_full_theta(self, theta_reduced):
        theta_full = torch.zeros(
            theta_reduced.shape[0],
            self.n_bus,
            device=theta_reduced.device,
            dtype=theta_reduced.dtype,
        )
        theta_full[:, self.bus_to_angle_idx[:, 0]] = theta_reduced[:, self.bus_to_angle_idx[:, 1]]
        return theta_full

    def _objective_for_scenario_batch(self, scenario_batch, y):
        """Evaluate the DC-OPF objective for an explicit scenario batch."""

        P_g = y
        total_cost = torch.zeros(y.shape[0], 1, device=y.device, dtype=y.dtype)
        cost_c2 = self.cost_c2.to(device=y.device, dtype=y.dtype)
        cost_c1 = self.cost_c1.to(device=y.device, dtype=y.dtype)
        cost_c2_slack = self.cost_c2_slack.to(device=y.device, dtype=y.dtype)
        cost_c1_slack = self.cost_c1_slack.to(device=y.device, dtype=y.dtype)
        non_slack_cost = torch.sum(cost_c2 * P_g * P_g, dim=-1, keepdim=True) + torch.sum(
            cost_c1 * P_g, dim=-1, keepdim=True
        )
        for scenario_idx in range(self.n_scenarios):
            P_slack = self._compute_slack_generation(P_g, scenario_batch[:, scenario_idx, :])
            slack_cost = cost_c2_slack * P_slack * P_slack + cost_c1_slack * P_slack
            total_cost += slack_cost / self.n_scenarios
        total_cost += non_slack_cost
        return total_cost / self.n_bus

    def objective_xy(self, input_params, y, objective_batch=None):
        del objective_batch
        scenario_batch = self._coerce_scenario_batch(
            input_params,
            y.device,
            batch_size=y.shape[0],
            dtype=y.dtype,
        )
        if scenario_batch is None:
            raise ValueError(
                "JCCDCOPFProblem.objective_xy requires scenario inputs with shape "
                f"(batch, {self.n_scenarios}, {self.n_bus})."
            )
        return self._objective_for_scenario_batch(scenario_batch, y)

    def _compute_scenario_k_residual(self, scenario, x, clip=True, smooth_abs_smoothing=None):
        P_slack = self._compute_slack_generation(x, scenario)
        theta_reduced = self._compute_theta_from_power_balance(x, scenario)
        theta_full = self._create_full_theta(theta_reduced)
        p_min = self.P_min.to(device=x.device, dtype=x.dtype)
        p_max = self.P_max.to(device=x.device, dtype=x.dtype)
        p_slack_min = self.P_slack_min.to(device=x.device, dtype=x.dtype)
        p_slack_max = self.P_slack_max.to(device=x.device, dtype=x.dtype)
        theta_min = self.theta_min.to(device=x.device, dtype=x.dtype)
        theta_max = self.theta_max.to(device=x.device, dtype=x.dtype)
        line_matrix = self.B_line_tensor.to(device=x.device, dtype=x.dtype)
        s_max = self.S_max.to(device=x.device, dtype=x.dtype)
        line_flow = torch.matmul(theta_full, line_matrix.T)
        if smooth_abs_smoothing is None:
            line_magnitude = torch.abs(line_flow)
        else:
            smoothing = float(smooth_abs_smoothing)
            # This is a C-infinity, conservative upper approximation of abs.
            line_magnitude = torch.sqrt(line_flow.square() + smoothing * smoothing)
        residual = torch.cat(
            [
                p_min.unsqueeze(0) - x,
                x - p_max.unsqueeze(0),
                p_slack_min - P_slack,
                P_slack - p_slack_max,
                theta_min.unsqueeze(0) - theta_reduced,
                theta_reduced - theta_max.unsqueeze(0),
                line_magnitude - s_max.unsqueeze(0),
            ],
            dim=1,
        )
        return torch.clamp(residual, min=0) if clip else residual

    def _compute_scenario_feasibility(self, x, scenario_batch):
        scenario_feasible = torch.zeros(x.shape[0], self.n_scenarios, device=x.device, dtype=x.dtype)
        for scenario_idx in range(self.n_scenarios):
            scenario_input = scenario_batch[:, scenario_idx, :]
            scenario_residual = self._compute_scenario_k_residual(scenario_input, x)
            feasible = scenario_residual.max(dim=1)[0] <= EPSILON
            scenario_feasible[:, scenario_idx] = feasible.to(dtype=x.dtype)
        return scenario_feasible

    def compute_scenario_k_residual_xy(
        self,
        input_params,
        y,
        scenario_idx,
        clip=True,
        smooth_abs_smoothing=None,
    ):
        scenario_batch = self._coerce_scenario_batch(
            input_params,
            y.device,
            batch_size=y.shape[0],
            dtype=y.dtype,
        )
        if scenario_batch is None:
            raise ValueError(
                "JCCDCOPFProblem.compute_scenario_k_residual_xy requires explicit scenario inputs."
            )
        if not 0 <= int(scenario_idx) < self.n_scenarios:
            raise IndexError(f"Scenario index {scenario_idx} is outside [0, {self.n_scenarios}).")
        return self._compute_scenario_k_residual(
            scenario_batch[:, int(scenario_idx), :],
            y,
            clip=clip,
            smooth_abs_smoothing=smooth_abs_smoothing,
        )

    def compute_scenario_feasibility_xy(self, input_params, y):
        scenario_batch = self._coerce_scenario_batch(
            input_params,
            y.device,
            batch_size=y.shape[0],
            dtype=y.dtype,
        )
        if scenario_batch is None:
            raise ValueError(
                "JCCDCOPFProblem.compute_scenario_feasibility_xy requires explicit scenario inputs."
            )
        return self._compute_scenario_feasibility(y, scenario_batch)

    def evaluate_chance_xy(self, input_params, y):
        """Return exact sampled-chance metrics for a parametric JCC batch."""

        scenario_feasible = self.compute_scenario_feasibility_xy(input_params, y)
        return _sampled_chance_metrics(
            scenario_feasible,
            epsilon=self.config["epsilon"],
        )

    def constraint_residual_xy(self, input_params, y, clip=True):
        metrics = self.evaluate_chance_xy(input_params, y)
        return metrics["chance_violation"] if clip else metrics["chance_residual"]


class BoundJCCDCOPFProblem(BoundProblemBase):
    """Fixed x-space snapshot of one sampled :class:`JCCDCOPFProblem` instance.

    The snapshot owns its scenario tensor and cloned runtime data.  It does not
    implement the parametric ``(input_params, y)`` protocol, so fixed solvers
    and Lagrangian baselines cannot accidentally evaluate a moving family
    instance.
    """

    name = "BoundJCCDCOPFProblem"
    # The default preserves the historical fixed first-order baseline.  A
    # per-run ALM configuration may instead select the smooth LSE surrogate via
    # resolve_lagrangian_constraint; exact chance feasibility remains a
    # separate post-run evaluation metric.
    lagrangian_constraint_surrogate = "robust_all_scenarios_v1"
    final_evaluation_metric = "sampled_chance_constraint_v1"
    _RUNTIME_TENSOR_ATTRS = JCCDCOPFProblem._RUNTIME_TENSOR_ATTRS

    # Shared DC-OPF mechanics are deliberately private helpers.  They carry no
    # family/bound route semantics and operate only on the receiving object's
    # snapshotted state.
    _set_runtime = JCCDCOPFProblem._set_runtime
    to_device = JCCDCOPFProblem.to_device
    to_dtype = JCCDCOPFProblem.to_dtype
    _precompute_mapping_matrices = JCCDCOPFProblem._precompute_mapping_matrices
    _scenario_tensor = JCCDCOPFProblem._scenario_tensor
    _coerce_scenario_batch = JCCDCOPFProblem._coerce_scenario_batch
    _compute_slack_generation = JCCDCOPFProblem._compute_slack_generation
    _compute_theta_from_power_balance = JCCDCOPFProblem._compute_theta_from_power_balance
    _create_full_theta = JCCDCOPFProblem._create_full_theta
    _objective_for_scenario_batch = JCCDCOPFProblem._objective_for_scenario_batch
    _compute_scenario_k_residual = JCCDCOPFProblem._compute_scenario_k_residual
    _compute_scenario_feasibility = JCCDCOPFProblem._compute_scenario_feasibility

    def __init__(self, family, input_data, *, objective_data=None, instance_id=None):
        super().__init__(source_family=type(family).__name__, instance_id=instance_id)
        self._snapshot_family_state(family)
        scenarios = _as_tensor(input_data, device=self.device, dtype=self.dtype)
        if scenarios.ndim == 3:
            if scenarios.shape[0] != 1:
                raise ValueError(
                    "A bound JCC DC-OPF problem requires exactly one scenario instance; "
                    f"got batch size {scenarios.shape[0]}."
                )
            scenarios = scenarios[0]
        if scenarios.ndim != 2 or scenarios.shape[1] != self.n_bus:
            raise ValueError(
                "Expected bound JCC DC-OPF scenarios with shape "
                f"(n_scenarios, {self.n_bus}), got {tuple(scenarios.shape)}."
            )
        self.demand_scenarios = scenarios.detach().clone()
        self.n_scenarios = int(scenarios.shape[0])
        self.config = {**dict(family.config), "n_scenarios": self.n_scenarios}
        self.objective_data = objective_data
        self.family_name = str(getattr(family, "name", type(family).__name__))
        # Snapshotting family.__dict__ copies the family marker too; restore the
        # fixed-instance contract explicitly after the copy.
        self.is_parametric = False
        self.is_bound_instance = True

    def _snapshot_family_state(self, family):
        for attr_name, value in family.__dict__.items():
            if torch.is_tensor(value):
                setattr(self, attr_name, value.detach().clone())
            elif isinstance(value, np.ndarray):
                setattr(self, attr_name, np.array(value, copy=True))
            elif isinstance(value, dict):
                setattr(self, attr_name, dict(value))
            else:
                setattr(self, attr_name, value)

    def __str__(self):
        return (
            f"{type(self).__name__}-{self.n_bus}-{self.n_gen_vars}-"
            f"{self.n_scenarios}-instance-{self.instance_id}"
        )

    def _bound_scenario_batch(self, x):
        scenario_batch = self._coerce_scenario_batch(
            self.demand_scenarios,
            x.device,
            batch_size=x.shape[0],
            dtype=x.dtype,
        )
        if scenario_batch is None:  # defensive: constructor validates the stored shape
            raise RuntimeError("Bound JCC DC-OPF scenario state has an invalid shape.")
        return scenario_batch

    def objective_x(self, x):
        return self._objective_for_scenario_batch(self._bound_scenario_batch(x), x)

    def gradient_objective_x(self, x):
        x.requires_grad = True
        return torch.autograd.grad(self.objective_x(x), x)[0]

    def compute_scenario_k_residual(self, scenario, x, clip=True, smooth_abs_smoothing=None):
        return self._compute_scenario_k_residual(
            scenario,
            x,
            clip=clip,
            smooth_abs_smoothing=smooth_abs_smoothing,
        )

    def compute_scenario_feasibility(self, x):
        return self._compute_scenario_feasibility(x, self._bound_scenario_batch(x))

    def evaluate_chance_x(self, x):
        """Return exact finite-sample chance metrics for this bound instance."""

        scenario_feasible = self.compute_scenario_feasibility(x)
        return _sampled_chance_metrics(
            scenario_feasible,
            epsilon=self.config["epsilon"],
        )

    def constraint_x(self, x, clip=True):
        metrics = self.evaluate_chance_x(x)
        return metrics["chance_violation"] if clip else metrics["chance_residual"]

    def _all_scenario_residuals_x(self, x, *, clip, smooth_abs_smoothing=None):
        scenario_batch = self._bound_scenario_batch(x)
        residuals = []
        for scenario_idx in range(self.n_scenarios):
            scenario = scenario_batch[:, scenario_idx, :]
            residual_kwargs = {"clip": clip}
            if smooth_abs_smoothing is not None:
                residual_kwargs["smooth_abs_smoothing"] = smooth_abs_smoothing
            residuals.append(
                self.compute_scenario_k_residual(
                    scenario,
                    x,
                    **residual_kwargs,
                )
            )
        return torch.cat(residuals, dim=1)

    def robust_constraint_x(self, x, clip=True):
        robust_constraint = self._all_scenario_residuals_x(x, clip=clip)
        if clip:
            robust_constraint = robust_constraint.clamp(min=0)
        max_violation = robust_constraint.max(1, keepdim=True)[0]
        return torch.clamp(max_violation, min=0) if clip else max_violation

    def smooth_constraint_x(self, x, *, temperature, abs_smoothing, clip=True):
        """Return a C-infinity conservative LSE surrogate of robust feasibility.

        It replaces line-flow ``abs`` by ``sqrt(flow**2 + delta**2)`` and the
        global hard maximum by ``tau * logsumexp``.  This changes only the
        ALM optimization channel; :meth:`constraint_x` remains the exact
        sampled chance evaluation.
        """

        options = normalize_jcc_lagrangian_surrogate_config(
            {
                "lagrangian_surrogate": "smooth",
                "smooth_surrogate_temperature": temperature,
                "smooth_surrogate_abs_smoothing": abs_smoothing,
            }
        )
        temperature = options["smooth_surrogate_temperature"]
        abs_smoothing = options["smooth_surrogate_abs_smoothing"]
        raw_residuals = self._all_scenario_residuals_x(
            x,
            clip=False,
            smooth_abs_smoothing=abs_smoothing,
        )
        signed_residual = temperature * torch.logsumexp(raw_residuals / temperature, dim=1, keepdim=True)
        # ``clip=True`` preserves the common fixed-problem violation contract.
        # The signed surrogate remains C-infinity; its squared positive-part
        # ALM penalty is continuously differentiable at zero.
        return torch.clamp(signed_residual, min=0) if clip else signed_residual

    def lagrangian_constraint_x(self, x, clip=True):
        """Return the backward-compatible robust JCC ALM surrogate."""

        return self.robust_constraint_x(x, clip=clip)

    def resolve_lagrangian_constraint(self, params):
        """Choose robust or strictly smooth ALM surrogate for this optimizer run."""

        options = normalize_jcc_lagrangian_surrogate_config(params)
        if options["lagrangian_surrogate"] == "robust":
            return {
                "residual_fn": self.robust_constraint_x,
                "name": "robust_all_scenarios_v1",
                "metadata": {"lagrangian_surrogate_mode": "robust"},
            }
        temperature = options["smooth_surrogate_temperature"]
        abs_smoothing = options["smooth_surrogate_abs_smoothing"]
        residual_width = 2 * self.n_gen_vars + 2 + 2 * self.n_angle_vars + self.n_branch
        return {
            "residual_fn": partial(
                self.smooth_constraint_x,
                temperature=temperature,
                abs_smoothing=abs_smoothing,
            ),
            "name": "smooth_lse_sqrtabs_all_scenarios_v1",
            "metadata": {
                "lagrangian_surrogate_mode": "smooth",
                "smooth_surrogate_temperature": temperature,
                "smooth_surrogate_abs_smoothing": abs_smoothing,
                "smooth_surrogate_component_count": int(self.n_scenarios * residual_width),
            },
        }

    def gradient_penalty_x(self, x, *, lagrangian_constraint=None):
        constraint_fn = self.lagrangian_constraint_x if lagrangian_constraint is None else lagrangian_constraint
        resid = 0.5 * constraint_fn(x, clip=True) ** 2
        return torch.autograd.grad(resid, x)[0]

    def gradient_constraint_x(self, x, clip=True, dual_var=None, *, lagrangian_constraint=None):
        constraint_fn = self.lagrangian_constraint_x if lagrangian_constraint is None else lagrangian_constraint
        resid = constraint_fn(x, clip)
        grad = torch.autograd.grad(resid, x)[0]
        return grad * dual_var

    def gradient_lagrangian_x(
        self,
        x,
        dual_var,
        penalty_coef=None,
        proximal_coef=None,
        x_outer=None,
        method="autograd",
        lagrangian_constraint=None,
    ):
        if method == "explicit":
            raise NotImplementedError("BoundJCCDCOPFProblem does not provide an explicit lagrangian gradient.")
        if method != "autograd":
            raise NotImplementedError(f"Unsupported JCC lagrangian gradient method: {method}")
        x_detached = x.detach().requires_grad_(True)
        constraint_fn = self.lagrangian_constraint_x if lagrangian_constraint is None else lagrangian_constraint
        objective = self.objective_x(x_detached).view(-1)
        residual = constraint_fn(x_detached, clip=False)
        dual = (dual_var * residual).sum(-1)
        if penalty_coef is not None:
            violation = constraint_fn(x_detached, clip=True)
            penalty = 0.5 * float(penalty_coef) * violation.square().sum(-1)
        else:
            penalty = 0
        if proximal_coef is not None and x_outer is not None:
            proximal = 0.5 * float(proximal_coef) * (x_detached - x_outer).square().sum(-1)
        else:
            proximal = 0
        return torch.autograd.grad((objective + dual + penalty + proximal).sum(), x_detached, create_graph=False)[0]


__all__ = [
    "EPSILON",
    "BASEMVA",
    "BoundJCCDCOPFProblem",
    "JCCDCOPFProblem",
]

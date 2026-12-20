"""System model: latency, energy, normalization references and objective.

Implements Section III of the research proposal. This is the single source of
truth for every physical equation; MILP verification, Exhaustive Search,
baselines and evaluation all call these functions.

Internal units: seconds [s], bits [bit], mebibytes [MiB], watts [W], joules [J].
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import yaml

from src.workload import Workload

BITS_PER_MBIT: float = 1.0e6
WEIGHT_SUM_ABS_TOL: float = 1.0e-9


# --------------------------------------------------------------------------- params
@dataclass(frozen=True)
class SystemParams:
    """System parameters in internal units (see module docstring)."""

    rho_C: float            # Cloud/Edge relative speed (dimensionless), L_C = L_E / rho_C
    bandwidth_bps: float    # uplink rate R [bit/s]
    rtt_s: float            # RTT tau [s]
    P0_W: float             # baseline robot power [W]
    delta_PE_W: float       # incremental Edge computing power [W]
    P_tx_W: float           # incremental transmission power [W]
    edge_memory_MiB: float  # Edge memory budget M_E [MiB]
    kappa: float            # deadline factor
    alpha: float            # latency weight
    beta: float             # energy weight

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Raise ValueError if any parameter is invalid."""
        for f in dataclasses.fields(self):
            v = getattr(self, f.name)
            if isinstance(v, bool) or not isinstance(v, (int, float, np.floating, np.integer)):
                raise ValueError(f"{f.name} must be a real number, got {v!r}")
            if not math.isfinite(v):
                raise ValueError(f"{f.name} must be finite, got {v}")
        if self.rho_C <= 0:
            raise ValueError(f"rho_C must be > 0, got {self.rho_C}")
        if self.bandwidth_bps <= 0:
            raise ValueError(f"bandwidth_bps must be > 0, got {self.bandwidth_bps}")
        if self.rtt_s < 0:
            raise ValueError(f"rtt_s must be >= 0, got {self.rtt_s}")
        if self.P0_W <= 0:
            # P0 > 0 is required so the MILP objective is strictly increasing in t
            raise ValueError(f"P0_W must be > 0, got {self.P0_W}")
        if self.delta_PE_W < 0 or self.P_tx_W < 0:
            raise ValueError("delta_PE_W and P_tx_W must be >= 0")
        if self.edge_memory_MiB <= 0:
            raise ValueError(f"edge_memory_MiB must be > 0, got {self.edge_memory_MiB}")
        if self.kappa <= 0:
            raise ValueError(f"kappa must be > 0, got {self.kappa}")
        if self.alpha < 0 or self.beta < 0:
            raise ValueError("alpha and beta must be >= 0")
        if abs(self.alpha + self.beta - 1.0) > WEIGHT_SUM_ABS_TOL:
            raise ValueError(f"alpha + beta must equal 1, got {self.alpha + self.beta}")

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> "SystemParams":
        """Build from parsed YAML (full dict). Converts Mbps->bit/s and ms->s."""
        try:
            s = cfg["system"]
            return cls(
                rho_C=float(s["rho_C"]),
                bandwidth_bps=float(s["bandwidth_Mbps"]) * BITS_PER_MBIT,
                rtt_s=float(s["rtt_ms"]) / 1.0e3,
                P0_W=float(s["P0_W"]),
                delta_PE_W=float(s["delta_PE_W"]),
                P_tx_W=float(s["P_tx_W"]),
                edge_memory_MiB=float(s["edge_memory_budget_MiB"]),
                kappa=float(s["kappa"]),
                alpha=float(s["alpha"]),
                beta=float(s["beta"]),
            )
        except KeyError as exc:
            raise ValueError(f"Missing system configuration key: {exc}") from exc

    def with_updates(self, **changes: float) -> "SystemParams":
        """Copy with some fields changed (re-validated). Used by sweeps."""
        return dataclasses.replace(self, **changes)

    def with_alpha(self, alpha: float) -> "SystemParams":
        """Copy with alpha set and beta = 1 - alpha."""
        return dataclasses.replace(self, alpha=float(alpha), beta=1.0 - float(alpha))


@dataclass(frozen=True)
class Tolerances:
    """Numerical tolerances (see configs/default.yaml, section 'tolerances')."""

    deadline_eps_rel: float = 1.0e-6
    verify_rel: float = 1.0e-6
    verify_abs_s: float = 1.0e-9
    objective_match_rel: float = 1.0e-6

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> "Tolerances":
        try:
            t = cfg["tolerances"]
            return cls(
                deadline_eps_rel=float(t["deadline_eps_rel"]),
                verify_rel=float(t["verify_rel"]),
                verify_abs_s=float(t["verify_abs_s"]),
                objective_match_rel=float(t["objective_match_rel"]),
            )
        except KeyError as exc:
            raise ValueError(f"Missing tolerance configuration key: {exc}") from exc


def _load_cfg(config_path: str | Path) -> Mapping[str, Any]:
    with open(config_path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_system_params(config_path: str | Path) -> SystemParams:
    """Load SystemParams from a YAML file."""
    return SystemParams.from_config(_load_cfg(config_path))


def load_tolerances(config_path: str | Path) -> Tolerances:
    """Load Tolerances from a YAML file."""
    return Tolerances.from_config(_load_cfg(config_path))


def is_leq(value: float, limit: float, rel: float, abs_tol: float) -> bool:
    """value <= limit within tolerance max(rel*|limit|, abs_tol)."""
    return value <= limit + max(rel * abs(limit), abs_tol)


# ------------------------------------------------------------------- assignment utils
def as_assignment(x: Sequence[int] | np.ndarray, n_tasks: int) -> np.ndarray:
    """Validate an assignment vector and return it as a float array of 0.0/1.0."""
    arr = np.asarray(x)
    if arr.ndim != 1 or arr.shape[0] != n_tasks:
        raise ValueError(f"x must be 1-D with length {n_tasks}, got shape {arr.shape}")
    if arr.dtype == bool:
        arr = arr.astype(int)
    try:
        ok = bool(np.all(np.isin(arr, (0, 1))))
    except TypeError:
        ok = False
    if not ok:
        raise ValueError("x must contain only 0 (Cloud) or 1 (Edge)")
    return arr.astype(float)


def cloud_indicator(x: Sequence[int] | np.ndarray) -> int:
    """y = 1 iff at least one task is offloaded (x_i = 0 for some i)."""
    arr = np.asarray(x)
    return int(np.any(arr == 0))


def cloud_indicator_constraints_satisfied(x: Sequence[int] | np.ndarray, y: int) -> bool:
    """Check y >= 1 - x_i for all i, y <= sum(1 - x_i), y in {0, 1}."""
    arr = as_assignment(x, np.asarray(x).shape[0])
    if y not in (0, 1):
        return False
    lower_ok = bool(np.all(y >= 1.0 - arr))
    upper_ok = y <= float(np.sum(1.0 - arr))
    return lower_ok and upper_ok


# ----------------------------------------------------------------------- equations
def edge_latency_s(w: Workload, x: np.ndarray) -> float:
    """T_E = sum_i L_i^E x_i  [s]."""
    return float(np.dot(w.L_edge_s, x))


def tx_latency_s(w: Workload, p: SystemParams, x: np.ndarray) -> float:
    """T_tx = sum_i d_i (1 - x_i) / R  [s]."""
    return float(np.dot(w.d_bits, 1.0 - x)) / p.bandwidth_bps


def comm_latency_s(T_tx_s: float, p: SystemParams, y: int) -> float:
    """T_comm = T_tx + tau * y  [s]."""
    return T_tx_s + p.rtt_s * y


def cloud_latency_s(w: Workload, p: SystemParams, x: np.ndarray) -> float:
    """T_C = sum_i (L_i^E / rho_C)(1 - x_i)  [s]."""
    return float(np.dot(w.L_edge_s / p.rho_C, 1.0 - x))


def total_latency_s(T_E_s: float, T_comm_s: float, T_C_s: float) -> float:
    """T = max{T_E, T_comm + T_C}  [s]."""
    return max(T_E_s, T_comm_s + T_C_s)


def energy_J(p: SystemParams, T_s: float, T_E_s: float, T_tx_s: float) -> tuple[float, float, float, float]:
    """Return (E, E_0, E_E, E_comm) in joules.

    E_0 = P0*T, E_E = dPE*T_E, E_comm = P_tx*T_tx, E = E_0 + E_E + E_comm.
    """
    e0 = p.P0_W * T_s
    ee = p.delta_PE_W * T_E_s
    ec = p.P_tx_W * T_tx_s
    return e0 + ee + ec, e0, ee, ec


def reference_values(w: Workload, p: SystemParams) -> tuple[float, float]:
    """(T_ref, E_ref) with T_ref = sum L_i^E and E_ref = (P0 + dPE) * T_ref."""
    T_ref = float(np.sum(w.L_edge_s))
    return T_ref, (p.P0_W + p.delta_PE_W) * T_ref


def deadline_from_tmin(T_min_s: float, kappa: float, eps_rel: float) -> float:
    """D_max = kappa * T_min + eps, with eps = eps_rel * T_min  [s]."""
    if not (math.isfinite(T_min_s) and T_min_s > 0):
        raise ValueError(f"T_min must be finite and > 0, got {T_min_s}")
    if kappa <= 0 or eps_rel < 0:
        raise ValueError("kappa must be > 0 and eps_rel >= 0")
    return kappa * T_min_s + eps_rel * T_min_s


# -------------------------------------------------------------------- full evaluation
@dataclass(frozen=True)
class AssignmentMetrics:
    """All physical and feasibility metrics of one assignment (direct calculation)."""

    x: tuple[int, ...]
    y: int
    T_E_s: float
    T_tx_s: float
    T_comm_s: float
    T_C_s: float
    T_cloud_branch_s: float   # T_comm + T_C
    T_s: float
    E_J: float
    E_base_J: float
    E_edge_J: float
    E_tx_J: float
    T_ref_s: float
    E_ref_J: float
    J: float
    edge_memory_used_MiB: float
    n_edge: int
    n_cloud: int
    edge_ratio_pct: float
    memory_ok: bool
    deadline_ok: bool         # True when no deadline is imposed (d_max is None)
    feasible: bool

    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d["x"] = list(self.x)
        return d


def evaluate_assignment(
    w: Workload,
    p: SystemParams,
    x: Sequence[int] | np.ndarray,
    d_max_s: float | None = None,
    tol: Tolerances | None = None,
) -> AssignmentMetrics:
    """Directly compute every metric of assignment x from the original equations.

    d_max_s=None evaluates WITHOUT the deadline (used for normalization checks
    and for the latency-only problem); memory feasibility is always reported.
    """
    tol = tol or Tolerances()
    w.validate()
    xf = as_assignment(x, w.n_tasks)
    y = cloud_indicator(xf)

    T_E = edge_latency_s(w, xf)
    T_tx = tx_latency_s(w, p, xf)
    T_comm = comm_latency_s(T_tx, p, y)
    T_C = cloud_latency_s(w, p, xf)
    T = total_latency_s(T_E, T_comm, T_C)
    E, E0, EE, EC = energy_J(p, T, T_E, T_tx)
    T_ref, E_ref = reference_values(w, p)
    J = p.alpha * T / T_ref + p.beta * E / E_ref

    mem_used = float(np.dot(w.m_MiB, xf))
    memory_ok = is_leq(mem_used, p.edge_memory_MiB, tol.verify_rel, 0.0)
    if d_max_s is None:
        deadline_ok = True
    else:
        deadline_ok = is_leq(T, d_max_s, tol.verify_rel, tol.verify_abs_s)

    n_edge = int(round(xf.sum()))
    return AssignmentMetrics(
        x=tuple(int(v) for v in xf),
        y=y,
        T_E_s=T_E,
        T_tx_s=T_tx,
        T_comm_s=T_comm,
        T_C_s=T_C,
        T_cloud_branch_s=T_comm + T_C,
        T_s=T,
        E_J=E,
        E_base_J=E0,
        E_edge_J=EE,
        E_tx_J=EC,
        T_ref_s=T_ref,
        E_ref_J=E_ref,
        J=J,
        edge_memory_used_MiB=mem_used,
        n_edge=n_edge,
        n_cloud=w.n_tasks - n_edge,
        edge_ratio_pct=100.0 * n_edge / w.n_tasks,
        memory_ok=memory_ok,
        deadline_ok=deadline_ok,
        feasible=memory_ok and deadline_ok,
    )
"""MILP optimization (CVXPY + HiGHS) for Edge-Cloud task offloading.

Implements Section IV of the research proposal:
    1. latency-only MILP  -> T_min
    2. D_max = kappa * T_min + eps
    3. weighted MILP      -> optimal assignment under memory and deadline constraints

Internal scaling (algebraically equivalent to the proposal): the solver variable is
t_n = t / T_ref and constraint rows are divided by positive constants (T_ref, M_E).
Reported latencies are always in seconds.

Every returned solution is re-evaluated with src.system_model (direct equations),
and the results of those independent checks are stored in `checks`.
"""
from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import cvxpy as cp
import numpy as np
import yaml

from src.system_model import (
    AssignmentMetrics,
    SystemParams,
    Tolerances,
    cloud_indicator_constraints_satisfied,
    deadline_from_tmin,
    evaluate_assignment,
    reference_values,
)
from src.workload import Workload

logger = logging.getLogger(__name__)

INTEGRALITY_TOL: float = 1.0e-5     # max distance of solver binaries from {0, 1}
OBJECTIVE_ABS_FLOOR: float = 1.0e-9  # absolute floor when comparing dimensionless J


# ------------------------------------------------------------------ solver config
@dataclass(frozen=True)
class SolverConfig:
    """Centralized solver configuration (configs/default.yaml, section 'solver')."""

    name: str = "HIGHS"
    time_limit_s: float = 300.0
    mip_rel_gap: float = 1.0e-9
    mip_abs_gap: float = 1.0e-9
    mip_feasibility_tolerance: float = 1.0e-7
    threads: int = 1
    random_seed: int = 0
    verbose: bool = False

    def __post_init__(self) -> None:
        if str(self.name).upper() != "HIGHS":
            raise ValueError(f"Only the HIGHS solver is supported, got {self.name!r}")
        if not (math.isfinite(self.time_limit_s) and self.time_limit_s > 0):
            raise ValueError(f"time_limit_s must be finite and > 0, got {self.time_limit_s}")
        for field_name in ("mip_rel_gap", "mip_abs_gap"):
            v = getattr(self, field_name)
            if not (math.isfinite(v) and v >= 0):
                raise ValueError(f"{field_name} must be finite and >= 0, got {v}")
        if not (math.isfinite(self.mip_feasibility_tolerance) and self.mip_feasibility_tolerance > 0):
            raise ValueError("mip_feasibility_tolerance must be finite and > 0")
        if isinstance(self.threads, bool) or not isinstance(self.threads, int) or self.threads < 1:
            raise ValueError(f"threads must be an integer >= 1, got {self.threads!r}")
        if isinstance(self.random_seed, bool) or not isinstance(self.random_seed, int) or self.random_seed < 0:
            raise ValueError(f"random_seed must be an integer >= 0, got {self.random_seed!r}")

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> "SolverConfig":
        try:
            s = cfg["solver"]
            return cls(
                name=str(s["name"]),
                time_limit_s=float(s["time_limit_s"]),
                mip_rel_gap=float(s["mip_rel_gap"]),
                mip_abs_gap=float(s["mip_abs_gap"]),
                mip_feasibility_tolerance=float(s["mip_feasibility_tolerance"]),
                threads=int(s["threads"]),
                random_seed=int(s["random_seed"]),
                verbose=bool(s["verbose"]),
            )
        except KeyError as exc:
            raise ValueError(f"Missing solver configuration key: {exc}") from exc

    def cvxpy_kwargs(self) -> dict[str, Any]:
        """HiGHS options passed through CVXPY."""
        return {
            "time_limit": self.time_limit_s,
            "mip_rel_gap": self.mip_rel_gap,
            "mip_abs_gap": self.mip_abs_gap,
            "mip_feasibility_tolerance": self.mip_feasibility_tolerance,
            "threads": self.threads,
            "random_seed": self.random_seed,
        }


def load_solver_config(config_path: str | Path) -> SolverConfig:
    """Load SolverConfig from a YAML file."""
    with open(config_path, "r", encoding="utf-8") as fh:
        return SolverConfig.from_config(yaml.safe_load(fh))


# ------------------------------------------------------------------------ results
def _all_true(checks: Mapping[str, bool]) -> bool:
    return len(checks) > 0 and all(checks.values())


@dataclass(frozen=True)
class LatencyOnlyResult:
    """Result of the latency-only MILP (gives T_min)."""

    status: str
    has_solution: bool
    is_optimal: bool
    x: tuple[int, ...] | None
    y: int | None
    t_solver_s: float | None        # raw solver value of t [s]
    T_min_s: float | None           # direct recalculation T(x*, y(x*)) [s]
    metrics: AssignmentMetrics | None
    checks: dict[str, bool]
    runtime_s: float                # wall-clock time of the solve call
    solver_time_s: float            # solver-reported time (NaN if unavailable)
    mip_gap: float                  # NaN if unavailable
    n_variables: int
    message: str = ""

    @property
    def verified(self) -> bool:
        return self.has_solution and _all_true(self.checks)

    @property
    def ok(self) -> bool:
        return self.is_optimal and self.verified


@dataclass(frozen=True)
class MILPResult:
    """Result of the weighted MILP."""

    status: str
    has_solution: bool
    is_optimal: bool
    d_max_s: float
    x: tuple[int, ...] | None
    y: int | None
    t_solver_s: float | None
    objective_solver: float | None  # J reported by the solver
    metrics: AssignmentMetrics | None  # direct recalculation (J, T, E, memory, ...)
    checks: dict[str, bool]
    runtime_s: float
    solver_time_s: float
    mip_gap: float
    n_variables: int
    message: str = ""

    @property
    def verified(self) -> bool:
        return self.has_solution and _all_true(self.checks)

    @property
    def ok(self) -> bool:
        return self.is_optimal and self.verified


@dataclass(frozen=True)
class PipelineResult:
    """Full proposal procedure: latency-only MILP -> D_max -> weighted MILP."""

    latency_only: LatencyOnlyResult
    d_max_s: float | None
    weighted: MILPResult | None
    total_runtime_s: float

    @property
    def ok(self) -> bool:
        return self.latency_only.ok and self.weighted is not None and self.weighted.ok


# ---------------------------------------------------------------- model building
def _build_problem(
    w: Workload,
    p: SystemParams,
    d_max_s: float | None,
    weighted: bool,
) -> tuple[cp.Problem, cp.Variable, cp.Variable, cp.Variable, float]:
    """Construct the CVXPY problem. Returns (problem, x, y, t_n, T_ref)."""
    n = w.n_tasks
    T_ref, E_ref = reference_values(w, p)

    x = cp.Variable(n, boolean=True)
    y = cp.Variable(boolean=True)
    t_n = cp.Variable()  # t / T_ref (dimensionless); t = T_ref * t_n [s]

    T_E = w.L_edge_s @ x                                   # sum L_i^E x_i
    T_tx = (w.d_bits / p.bandwidth_bps) @ (1 - x)          # sum d_i (1-x_i) / R
    T_C = (w.L_edge_s / p.rho_C) @ (1 - x)                 # sum L_i^C (1-x_i)
    T_comm = T_tx + p.rtt_s * y                            # T_tx + tau*y

    constraints = [
        (w.m_MiB / p.edge_memory_MiB) @ x <= 1.0,          # sum m_i x_i <= M_E
        t_n >= T_E / T_ref,                                # t >= T_E
        t_n >= (T_comm + T_C) / T_ref,                     # t >= T_comm + T_C
        y >= 1 - x,                                        # y >= 1 - x_i
        y <= cp.sum(1 - x),                                # y <= sum(1 - x_i)
    ]
    if d_max_s is not None:
        constraints.append(t_n <= d_max_s / T_ref)         # t <= D_max

    if weighted:
        t_s = T_ref * t_n
        objective = p.alpha * t_n + (p.beta / E_ref) * (
            p.P0_W * t_s + p.delta_PE_W * T_E + p.P_tx_W * T_tx
        )
    else:
        objective = t_n
    return cp.Problem(cp.Minimize(objective), constraints), x, y, t_n, T_ref


@dataclass(frozen=True)
class _SolveInfo:
    status: str
    message: str
    wall_s: float
    solver_time_s: float
    mip_gap: float
    objective: float | None


def _extract_mip_gap(problem: cp.Problem) -> float:
    """Best-effort read of the MIP gap; NaN means 'not available'."""
    try:
        extra = problem.solver_stats.extra_stats
        if isinstance(extra, Mapping):
            return float(extra["mip_gap"])
        return float(getattr(extra, "mip_gap"))
    except Exception:  # optional statistic: any failure -> unavailable
        return float("nan")


def _run_solver(problem: cp.Problem, cfg: SolverConfig) -> _SolveInfo:
    """Solve with HiGHS; solver errors are captured, not raised."""
    start = time.perf_counter()
    message = ""
    try:
        problem.solve(solver=cp.HIGHS, verbose=cfg.verbose, **cfg.cvxpy_kwargs())
        status = str(problem.status)
    except cp.error.SolverError as exc:
        status = "solver_error"
        message = str(exc)
        logger.error("HiGHS solver error: %s", exc)
    wall = time.perf_counter() - start

    solver_time = float("nan")
    try:
        st = problem.solver_stats.solve_time
        if st is not None:
            solver_time = float(st)
    except Exception:
        pass

    obj = None
    if status != "solver_error" and problem.value is not None and math.isfinite(float(problem.value)):
        obj = float(problem.value)
    return _SolveInfo(status, message, wall, solver_time, _extract_mip_gap(problem), obj)


def _read_solution(
    x: cp.Variable, y: cp.Variable, t_n: cp.Variable, T_ref: float
) -> tuple[np.ndarray, float, float] | None:
    """Raw (x, y, t[s]) from the solver, or None if no solution was returned."""
    if x.value is None or y.value is None or t_n.value is None:
        return None
    return (
        np.asarray(x.value, dtype=float).ravel(),
        float(np.asarray(y.value).reshape(-1)[0]),
        float(np.asarray(t_n.value).reshape(-1)[0]) * T_ref,
    )


def _verify(
    w: Workload,
    p: SystemParams,
    x_raw: np.ndarray,
    y_raw: float,
    t_s: float,
    d_max_s: float | None,
    objective_solver: float | None,
    tol: Tolerances,
    weighted: bool,
) -> tuple[AssignmentMetrics, dict[str, bool]]:
    """Independently re-evaluate a solver solution with the direct equations."""
    x_int = np.clip(np.round(x_raw), 0, 1).astype(int)
    y_int = int(round(min(max(y_raw, 0.0), 1.0)))
    metrics = evaluate_assignment(w, p, x_int, d_max_s, tol)

    integral = bool(
        np.max(np.abs(x_raw - x_int)) <= INTEGRALITY_TOL and abs(y_raw - y_int) <= INTEGRALITY_TOL
    )
    checks: dict[str, bool] = {
        "integral": integral,
        "y_consistent": bool(
            y_int == metrics.y and cloud_indicator_constraints_satisfied(x_int, y_int)
        ),
        "memory_ok": bool(metrics.memory_ok),
        "deadline_ok": bool(metrics.deadline_ok),
        "t_matches_max_branch": bool(
            abs(t_s - metrics.T_s) <= max(tol.verify_rel * metrics.T_s, tol.verify_abs_s)
        ),
    }
    if weighted:
        if objective_solver is None:
            checks["objective_matches_direct"] = False
        else:
            checks["objective_matches_direct"] = bool(
                abs(objective_solver - metrics.J)
                <= tol.objective_match_rel * abs(metrics.J) + OBJECTIVE_ABS_FLOOR
            )
    return metrics, checks


def _validate_d_max(d_max_s: float | None) -> float:
    if d_max_s is None or isinstance(d_max_s, bool):
        raise ValueError("The weighted MILP requires a deadline D_max (seconds)")
    if not (math.isfinite(d_max_s) and d_max_s > 0):
        raise ValueError(f"D_max must be finite and > 0, got {d_max_s}")
    return float(d_max_s)


# ------------------------------------------------------------------- public solvers
def solve_latency_only(
    w: Workload, p: SystemParams, solver_cfg: SolverConfig, tol: Tolerances
) -> LatencyOnlyResult:
    """Latency-only MILP: minimize t subject to the memory and Cloud-indicator constraints.

    No deadline constraint is included (the deadline is derived from this result).
    """
    w.validate()
    problem, x, y, t_n, T_ref = _build_problem(w, p, None, weighted=False)
    info = _run_solver(problem, solver_cfg)
    n_vars = w.n_tasks + 2
    sol = _read_solution(x, y, t_n, T_ref)

    if sol is None:
        logger.warning("Latency-only MILP returned no solution (status=%s)", info.status)
        return LatencyOnlyResult(
            status=info.status, has_solution=False, is_optimal=False, x=None, y=None,
            t_solver_s=None, T_min_s=None, metrics=None, checks={},
            runtime_s=info.wall_s, solver_time_s=info.solver_time_s, mip_gap=info.mip_gap,
            n_variables=n_vars, message=info.message,
        )

    x_raw, y_raw, t_s = sol
    metrics, checks = _verify(w, p, x_raw, y_raw, t_s, None, None, tol, weighted=False)
    return LatencyOnlyResult(
        status=info.status, has_solution=True, is_optimal=(info.status == "optimal"),
        x=metrics.x, y=metrics.y, t_solver_s=t_s, T_min_s=metrics.T_s, metrics=metrics,
        checks=checks, runtime_s=info.wall_s, solver_time_s=info.solver_time_s,
        mip_gap=info.mip_gap, n_variables=n_vars, message=info.message,
    )


def solve_weighted(
    w: Workload, p: SystemParams, d_max_s: float, solver_cfg: SolverConfig, tol: Tolerances
) -> MILPResult:
    """Weighted MILP with memory and deadline constraints (proposal eq. milp_problem)."""
    d_max = _validate_d_max(d_max_s)
    w.validate()
    problem, x, y, t_n, T_ref = _build_problem(w, p, d_max, weighted=True)
    info = _run_solver(problem, solver_cfg)
    n_vars = w.n_tasks + 2
    sol = _read_solution(x, y, t_n, T_ref)

    if sol is None:
        logger.warning("Weighted MILP returned no solution (status=%s)", info.status)
        return MILPResult(
            status=info.status, has_solution=False, is_optimal=False, d_max_s=d_max,
            x=None, y=None, t_solver_s=None, objective_solver=None, metrics=None, checks={},
            runtime_s=info.wall_s, solver_time_s=info.solver_time_s, mip_gap=info.mip_gap,
            n_variables=n_vars, message=info.message,
        )

    x_raw, y_raw, t_s = sol
    metrics, checks = _verify(w, p, x_raw, y_raw, t_s, d_max, info.objective, tol, weighted=True)
    return MILPResult(
        status=info.status, has_solution=True, is_optimal=(info.status == "optimal"),
        d_max_s=d_max, x=metrics.x, y=metrics.y, t_solver_s=t_s,
        objective_solver=info.objective, metrics=metrics, checks=checks,
        runtime_s=info.wall_s, solver_time_s=info.solver_time_s, mip_gap=info.mip_gap,
        n_variables=n_vars, message=info.message,
    )


def solve_pipeline(
    w: Workload, p: SystemParams, solver_cfg: SolverConfig, tol: Tolerances
) -> PipelineResult:
    """Proposal procedure: latency-only MILP -> D_max = kappa*T_min + eps -> weighted MILP."""
    lat = solve_latency_only(w, p, solver_cfg, tol)
    if not lat.ok:
        logger.error(
            "Latency-only MILP not usable (status=%s, checks=%s); weighted MILP skipped.",
            lat.status, lat.checks,
        )
        return PipelineResult(lat, None, None, lat.runtime_s)

    d_max = deadline_from_tmin(lat.T_min_s, p.kappa, tol.deadline_eps_rel)
    weighted = solve_weighted(w, p, d_max, solver_cfg, tol)
    return PipelineResult(lat, d_max, weighted, lat.runtime_s + weighted.runtime_s)
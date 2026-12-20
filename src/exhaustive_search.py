"""Exhaustive Search over all 2^N binary assignments (exact reference for small N).

Independent of the MILP: it computes T_min itself by enumeration, derives
D_max = kappa * T_min + eps, and returns the feasible assignment with minimum J.

Assignment encoding: integer code c in [0, 2^N), x_i = (c >> i) & 1 (task index 0-based).
Ties: the smallest code among assignments attaining the minimum J is returned;
`n_near_optimal` reports how many feasible assignments are within tolerance of J*.
The winner is always re-evaluated with src.system_model.evaluate_assignment.
"""
from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from src.system_model import (
    AssignmentMetrics,
    SystemParams,
    Tolerances,
    deadline_from_tmin,
    evaluate_assignment,
    reference_values,
)
from src.workload import Workload

logger = logging.getLogger(__name__)

DEFAULT_CHUNK_SIZE: int = 1 << 18
OBJECTIVE_ABS_FLOOR: float = 1.0e-9


@dataclass(frozen=True)
class ExhaustiveResult:
    """Result of the exhaustive search."""

    has_solution: bool
    x: tuple[int, ...] | None
    y: int | None
    metrics: AssignmentMetrics | None   # direct recalculation of the winner
    T_min_s: float                      # NaN if no memory-feasible assignment exists
    d_max_s: float                      # NaN if T_min is undefined
    n_evaluated: int                    # equals 2^N
    n_memory_feasible: int
    n_feasible: int                     # memory- and deadline-feasible
    n_near_optimal: int                 # feasible assignments within tolerance of J*
    runtime_s: float

    @property
    def ok(self) -> bool:
        return self.has_solution


def load_max_tasks(config_path: str | Path) -> int:
    """Read exhaustive_search.max_tasks from the YAML config."""
    with open(config_path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    try:
        return int(cfg["exhaustive_search"]["max_tasks"])
    except KeyError as exc:
        raise ValueError(f"Missing exhaustive_search configuration key: {exc}") from exc


def _evaluate_chunk(
    w: Workload, p: SystemParams, tol: Tolerances, start: int, stop: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized equations for codes [start, stop). Returns (memory_ok, T, J)."""
    n = w.n_tasks
    codes = np.arange(start, stop, dtype=np.int64)
    bits = ((codes[:, None] >> np.arange(n, dtype=np.int64)) & 1).astype(float)
    off = 1.0 - bits

    mem = bits @ w.m_MiB
    T_E = bits @ w.L_edge_s                          # sum L_i^E x_i
    T_tx = (off @ w.d_bits) / p.bandwidth_bps        # sum d_i (1-x_i) / R
    y = (off.sum(axis=1) > 0).astype(float)          # Cloud indicator
    T_C = off @ (w.L_edge_s / p.rho_C)               # sum L_i^C (1-x_i)
    T = np.maximum(T_E, T_tx + p.rtt_s * y + T_C)
    E = p.P0_W * T + p.delta_PE_W * T_E + p.P_tx_W * T_tx
    T_ref, E_ref = reference_values(w, p)
    J = p.alpha * T / T_ref + p.beta * E / E_ref

    memory_ok = mem <= p.edge_memory_MiB + tol.verify_rel * abs(p.edge_memory_MiB)
    return memory_ok, T, J


def exhaustive_search(
    w: Workload,
    p: SystemParams,
    tol: Tolerances,
    max_tasks: int = 20,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> ExhaustiveResult:
    """Enumerate all 2^N assignments; return the best feasible one (global optimum)."""
    w.validate()
    n = w.n_tasks
    if isinstance(max_tasks, bool) or not isinstance(max_tasks, int) or max_tasks < 1:
        raise ValueError(f"max_tasks must be a positive integer, got {max_tasks!r}")
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError(f"chunk_size must be a positive integer, got {chunk_size!r}")
    if n > max_tasks:
        raise ValueError(
            f"Exhaustive Search refused: N={n} > max_tasks={max_tasks} (2^N enumeration)"
        )

    start_time = time.perf_counter()
    total = 1 << n
    mem_parts, T_parts, J_parts = [], [], []
    for lo in range(0, total, chunk_size):
        m_ok, T, J = _evaluate_chunk(w, p, tol, lo, min(lo + chunk_size, total))
        mem_parts.append(m_ok)
        T_parts.append(T)
        J_parts.append(J)
    memory_ok = np.concatenate(mem_parts)
    T_all = np.concatenate(T_parts)
    J_all = np.concatenate(J_parts)

    n_mem = int(memory_ok.sum())
    if n_mem == 0:
        logger.warning("No memory-feasible assignment exists")
        return ExhaustiveResult(False, None, None, None, math.nan, math.nan,
                                total, 0, 0, 0, time.perf_counter() - start_time)

    T_min = float(T_all[memory_ok].min())
    d_max = deadline_from_tmin(T_min, p.kappa, tol.deadline_eps_rel)
    deadline_ok = T_all <= d_max + max(tol.verify_rel * d_max, tol.verify_abs_s)
    feasible = memory_ok & deadline_ok
    n_feas = int(feasible.sum())
    if n_feas == 0:
        return ExhaustiveResult(False, None, None, None, T_min, d_max,
                                total, n_mem, 0, 0, time.perf_counter() - start_time)

    J_masked = np.where(feasible, J_all, np.inf)
    best = int(np.argmin(J_masked))               # first (smallest code) minimum
    j_star = float(J_masked[best])
    n_near = int(np.sum(J_masked <= j_star + max(tol.objective_match_rel * abs(j_star),
                                                 OBJECTIVE_ABS_FLOOR)))

    x_best = tuple((best >> i) & 1 for i in range(n))
    metrics = evaluate_assignment(w, p, x_best, d_max, tol)
    if abs(metrics.J - j_star) > OBJECTIVE_ABS_FLOOR + 1.0e-9 * abs(metrics.J):
        raise RuntimeError(
            f"Vectorized J ({j_star}) disagrees with direct J ({metrics.J}) for code {best}"
        )
    if not metrics.feasible:
        raise RuntimeError(f"Selected assignment {x_best} fails direct feasibility check")

    return ExhaustiveResult(True, x_best, metrics.y, metrics, T_min, d_max,
                            total, n_mem, n_feas, n_near, time.perf_counter() - start_time)
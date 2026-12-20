"""Baseline methods: All-Edge, All-Cloud and Greedy (Section IV of the proposal).

All baselines use the same system model (src.system_model), the same T_ref/E_ref
and the same deadline D_max as the MILP. D_max is supplied by the caller (it is
derived from T_min, computed by the MILP or by Exhaustive Search).

All-Edge / All-Cloud always return an assignment; their feasibility (memory and
deadline) is reported separately and must never be presented as feasible when it
is not. Greedy reports failure explicitly when neither placement is feasible.
"""
from __future__ import annotations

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
    evaluate_assignment,
    reference_values,
)
from src.workload import Workload

VALID_TIE_BREAKS: tuple[str, ...] = ("edge", "cloud")
TIE_REL_TOL: float = 1.0e-12
TIE_ABS_TOL: float = 1.0e-15


@dataclass(frozen=True)
class BaselineResult:
    """Result of a baseline method."""

    method: str
    has_solution: bool                  # an assignment was produced
    x: tuple[int, ...] | None
    metrics: AssignmentMetrics | None   # direct recalculation with the full instance
    message: str
    runtime_s: float
    failed_at_task: int | None = None   # Greedy only: 1-based original task index

    @property
    def feasible(self) -> bool:
        """True only if an assignment exists AND it satisfies memory and deadline."""
        return self.has_solution and self.metrics is not None and self.metrics.feasible

    @property
    def memory_ok(self) -> bool | None:
        return None if self.metrics is None else self.metrics.memory_ok

    @property
    def deadline_ok(self) -> bool | None:
        return None if self.metrics is None else self.metrics.deadline_ok


def load_greedy_tie_break(config_path: str | Path) -> str:
    """Read baselines.greedy.tie_break from the YAML config."""
    with open(config_path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    try:
        tie = str(cfg["baselines"]["greedy"]["tie_break"])
    except KeyError as exc:
        raise ValueError(f"Missing baselines.greedy configuration key: {exc}") from exc
    _validate_tie_break(tie)
    return tie


def _validate_tie_break(tie_break: str) -> None:
    if tie_break not in VALID_TIE_BREAKS:
        raise ValueError(f"tie_break must be one of {VALID_TIE_BREAKS}, got {tie_break!r}")


def _validate_d_max(d_max_s: float) -> float:
    if d_max_s is None or isinstance(d_max_s, bool):
        raise ValueError("A deadline D_max (seconds) is required")
    if not (math.isfinite(d_max_s) and d_max_s > 0):
        raise ValueError(f"D_max must be finite and > 0, got {d_max_s}")
    return float(d_max_s)


# ------------------------------------------------------------ All-Edge / All-Cloud
def _fixed_assignment(
    method: str, value: int, w: Workload, p: SystemParams, d_max_s: float, tol: Tolerances
) -> BaselineResult:
    d_max = _validate_d_max(d_max_s)
    start = time.perf_counter()
    x = np.full(w.n_tasks, value, dtype=int)
    metrics = evaluate_assignment(w, p, x, d_max, tol)
    if metrics.feasible:
        msg = "feasible"
    else:
        reasons = []
        if not metrics.memory_ok:
            reasons.append("Edge memory constraint violated")
        if not metrics.deadline_ok:
            reasons.append("deadline constraint violated")
        msg = "INFEASIBLE: " + ", ".join(reasons)
    return BaselineResult(method, True, metrics.x, metrics, msg, time.perf_counter() - start)


def all_edge(w: Workload, p: SystemParams, d_max_s: float, tol: Tolerances) -> BaselineResult:
    """All-Edge: x_i = 1 for all i (J = 1 by the normalization; feasibility reported)."""
    return _fixed_assignment("all_edge", 1, w, p, d_max_s, tol)


def all_cloud(w: Workload, p: SystemParams, d_max_s: float, tol: Tolerances) -> BaselineResult:
    """All-Cloud: x_i = 0 for all i (y = 1; feasibility reported)."""
    return _fixed_assignment("all_cloud", 0, w, p, d_max_s, tol)


# ----------------------------------------------------------------------- Greedy
def _partial_evaluation(
    w: Workload,
    p: SystemParams,
    idx: np.ndarray,
    x_partial: list[int],
    d_max_s: float,
    tol: Tolerances,
    T_ref: float,
    E_ref: float,
) -> tuple[bool, float]:
    """Feasibility and partial J of the tasks `idx` with placements `x_partial`.

    Unassigned tasks are excluded from latency, energy and memory. The partial
    objective uses T_ref and E_ref of the complete instance.
    """
    sub = Workload(
        L_edge_s=w.L_edge_s[idx], d_bits=w.d_bits[idx], m_MiB=w.m_MiB[idx], seed=w.seed
    )
    m = evaluate_assignment(sub, p, x_partial, d_max_s, tol)
    j_partial = p.alpha * m.T_s / T_ref + p.beta * m.E_J / E_ref
    return m.feasible, j_partial


def greedy(
    w: Workload,
    p: SystemParams,
    d_max_s: float,
    tol: Tolerances,
    tie_break: str = "edge",
) -> BaselineResult:
    """Greedy task assignment (proposal, Greedy task assignment).

    Tasks are processed in descending order of L_i^E (stable). For each task both
    placements are evaluated on the partial assignment; infeasible ones (partial
    memory or deadline) are discarded, and the lower partial objective wins.
    If neither is feasible the algorithm stops and reports failure.
    """
    d_max = _validate_d_max(d_max_s)
    _validate_tie_break(tie_break)
    w.validate()
    start = time.perf_counter()

    T_ref, E_ref = reference_values(w, p)
    order = np.argsort(-w.L_edge_s, kind="stable")
    placement: list[int] = []   # placement of order[0..k], aligned with `order`

    for pos, task in enumerate(order):
        idx = order[: pos + 1]
        evaluated: dict[int, tuple[bool, float]] = {}
        for choice in (1, 0):   # 1 = Edge, 0 = Cloud
            evaluated[choice] = _partial_evaluation(
                w, p, idx, placement + [choice], d_max, tol, T_ref, E_ref
            )
        feasible_choices = [c for c in (1, 0) if evaluated[c][0]]
        if not feasible_choices:
            return BaselineResult(
                "greedy", False, None, None,
                f"FAILED: neither Edge nor Cloud placement of task {int(task) + 1} "
                f"keeps the partial assignment feasible",
                time.perf_counter() - start, failed_at_task=int(task) + 1,
            )
        if len(feasible_choices) == 1:
            choice = feasible_choices[0]
        else:
            j_edge, j_cloud = evaluated[1][1], evaluated[0][1]
            if math.isclose(j_edge, j_cloud, rel_tol=TIE_REL_TOL, abs_tol=TIE_ABS_TOL):
                choice = 1 if tie_break == "edge" else 0
            else:
                choice = 1 if j_edge < j_cloud else 0
        placement.append(choice)

    x = np.zeros(w.n_tasks, dtype=int)
    x[order] = placement
    metrics = evaluate_assignment(w, p, x, d_max, tol)
    if not metrics.feasible:
        raise RuntimeError(
            "Greedy final assignment is infeasible although every partial check passed "
            "(implementation error)"
        )
    return BaselineResult(
        "greedy", True, metrics.x, metrics, "feasible", time.perf_counter() - start
    )
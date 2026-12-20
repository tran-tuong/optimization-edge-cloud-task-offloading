"""Evaluation: flat result records, Greedy optimality gap, feasibility rate,
mean/std aggregation and consistency checks.

No physical equation is re-implemented here: every latency/energy/objective value
comes from src.system_model.AssignmentMetrics (direct calculation).

One record = one method on one instance/setting. Methods that fail to produce an
assignment still get a record (has_solution=False, feasible=False, metrics NaN).
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from src.baselines import BaselineResult
from src.exhaustive_search import ExhaustiveResult
from src.optimization import PipelineResult
from src.system_model import AssignmentMetrics, SystemParams, reference_values
from src.workload import Workload

# Columns that identify one (instance, setting); methods are compared within it.
SETTING_COLUMNS: tuple[str, ...] = (
    "N", "seed", "rho_C", "bandwidth_Mbps", "rtt_ms", "kappa", "alpha", "edge_memory_MiB",
)
DEFAULT_AGG_METRICS: tuple[str, ...] = (
    "T_s", "E_J", "J", "edge_ratio_pct", "cloud_ratio_pct",
    "T_comm_s", "runtime_s", "greedy_gap_pct",
)
_NUMERIC_METRIC_FIELDS: tuple[str, ...] = (
    "T_s", "T_E_s", "T_tx_s", "T_comm_s", "T_C_s", "T_cloud_branch_s",
    "E_J", "E_base_J", "E_edge_J", "E_tx_J", "J",
    "edge_memory_used_MiB", "n_edge", "n_cloud", "y",
)
_NAN = math.nan


# ------------------------------------------------------------------ record building
def _params_columns(p: SystemParams) -> dict[str, float]:
    return {
        "rho_C": p.rho_C,
        "bandwidth_Mbps": round(p.bandwidth_bps / 1.0e6, 9),
        "rtt_ms": round(p.rtt_s * 1.0e3, 9),
        "kappa": p.kappa,
        "alpha": p.alpha,
        "beta": p.beta,
        "edge_memory_MiB": round(p.edge_memory_MiB, 9),
    }


def _metric_columns(m: AssignmentMetrics | None) -> dict[str, Any]:
    if m is None:
        cols: dict[str, Any] = {k: _NAN for k in _NUMERIC_METRIC_FIELDS}
        cols.update(edge_ratio_pct=_NAN, cloud_ratio_pct=_NAN,
                    memory_ok=pd.NA, deadline_ok=pd.NA, x_bits=None)
        return cols
    cols = {k: getattr(m, k) for k in _NUMERIC_METRIC_FIELDS}
    cols["edge_ratio_pct"] = m.edge_ratio_pct
    cols["cloud_ratio_pct"] = 100.0 - m.edge_ratio_pct
    cols["memory_ok"] = bool(m.memory_ok)
    cols["deadline_ok"] = bool(m.deadline_ok)
    cols["x_bits"] = "".join(str(v) for v in m.x)
    return cols


def _record(
    method: str,
    w: Workload,
    p: SystemParams,
    context: Mapping[str, Any] | None,
    *,
    has_solution: bool,
    feasible: bool,
    metrics: AssignmentMetrics | None,
    status: str,
    note: str,
    runtime_s: float,
    d_max_s: float,
    T_min_s: float,
    mip_gap: float = _NAN,
    n_near_optimal: float = _NAN,
    failed_at_task: float = _NAN,
) -> dict[str, Any]:
    head = {"method": method, "N": w.n_tasks, "seed": w.seed}
    T_ref, E_ref = reference_values(w, p)
    rest: dict[str, Any] = {
        **_params_columns(p),
        "has_solution": bool(has_solution),
        "feasible": bool(feasible),
        "status": status,
        "note": note,
        "runtime_s": runtime_s,
        "d_max_s": d_max_s,
        "T_min_s": T_min_s,
        "mip_gap": mip_gap,
        "n_near_optimal": n_near_optimal,
        "failed_at_task": failed_at_task,
        **_metric_columns(metrics),
    }
    rest["T_ref_s"] = T_ref      # depend only on the instance, always defined
    rest["E_ref_J"] = E_ref
    ctx = dict(context or {})
    overlap = set(ctx) & (set(head) | set(rest))
    if overlap:
        raise ValueError(f"context keys collide with core record columns: {sorted(overlap)}")
    return {**head, **ctx, **rest}


def record_from_milp(
    pr: PipelineResult, w: Workload, p: SystemParams, context: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Record of the MILP pipeline. Counted as a solution only if pr.ok."""
    lat, wt = pr.latency_only, pr.weighted
    t_min = float(lat.T_min_s) if (lat.ok and lat.T_min_s is not None) else _NAN
    d_max = float(pr.d_max_s) if pr.d_max_s is not None else _NAN
    if pr.ok:
        m = wt.metrics
        return _record(
            "milp", w, p, context, has_solution=True, feasible=m.feasible, metrics=m,
            status=f"{lat.status}/{wt.status}", note="", runtime_s=pr.total_runtime_s,
            d_max_s=d_max, T_min_s=t_min, mip_gap=wt.mip_gap,
        )
    if not lat.ok:
        status, note = f"latency_only:{lat.status}", f"checks={lat.checks}"
    else:
        status = f"weighted:{wt.status}"
        note = f"checks={wt.checks}" if wt.has_solution else ""
    return _record(
        "milp", w, p, context, has_solution=False, feasible=False, metrics=None,
        status=status, note=note, runtime_s=pr.total_runtime_s, d_max_s=d_max, T_min_s=t_min,
    )


def record_from_exhaustive(
    ex: ExhaustiveResult, w: Workload, p: SystemParams, context: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Record of the Exhaustive Search."""
    return _record(
        "exhaustive", w, p, context, has_solution=ex.has_solution,
        feasible=ex.has_solution and ex.metrics is not None and ex.metrics.feasible,
        metrics=ex.metrics,
        status="enumerated" if ex.has_solution else "no_feasible_assignment", note="",
        runtime_s=ex.runtime_s, d_max_s=ex.d_max_s, T_min_s=ex.T_min_s,
        n_near_optimal=float(ex.n_near_optimal),
    )


def record_from_baseline(
    res: BaselineResult,
    w: Workload,
    p: SystemParams,
    d_max_s: float,
    T_min_s: float,
    context: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Record of All-Edge, All-Cloud or Greedy (feasibility reported as computed)."""
    return _record(
        res.method, w, p, context, has_solution=res.has_solution, feasible=res.feasible,
        metrics=res.metrics, status=res.message, note="", runtime_s=res.runtime_s,
        d_max_s=float(d_max_s), T_min_s=float(T_min_s),
        failed_at_task=float(res.failed_at_task) if res.failed_at_task is not None else _NAN,
    )


def records_to_dataframe(records: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """Build the result table from records."""
    if len(records) == 0:
        raise ValueError("No records to convert")
    df = pd.DataFrame.from_records(list(records))
    for col in ("memory_ok", "deadline_ok"):
        df[col] = df[col].astype("boolean")
    df["has_solution"] = df["has_solution"].astype(bool)
    df["feasible"] = df["feasible"].astype(bool)
    return df


# ------------------------------------------------------------------------ metrics
def greedy_gap_pct(j_greedy: float, j_milp: float) -> float:
    """Gap_Greedy = (J_Greedy - J_MILP) / J_MILP * 100 [%]; NaN if undefined."""
    if not (math.isfinite(j_greedy) and math.isfinite(j_milp)) or j_milp <= 0:
        return _NAN
    return 100.0 * (j_greedy - j_milp) / j_milp


def add_greedy_gap(df: pd.DataFrame, key_cols: Sequence[str] = SETTING_COLUMNS) -> pd.DataFrame:
    """Add J_milp and greedy_gap_pct (only on Greedy rows with a solution)."""
    key_cols = list(key_cols)
    base = df.drop(columns=[c for c in ("J_milp", "greedy_gap_pct") if c in df.columns])
    milp = base.loc[(base["method"] == "milp") & base["has_solution"], key_cols + ["J"]]
    milp = milp.rename(columns={"J": "J_milp"})
    if milp.duplicated(subset=key_cols).any():
        raise ValueError("Duplicate MILP rows for the same setting; check key_cols")
    out = base.merge(milp, on=key_cols, how="left")
    is_greedy = (out["method"] == "greedy") & out["has_solution"] & (out["J_milp"] > 0)
    out["greedy_gap_pct"] = np.where(
        is_greedy, 100.0 * (out["J"] - out["J_milp"]) / out["J_milp"], np.nan
    )
    return out


def aggregate(
    df: pd.DataFrame,
    group_cols: Sequence[str],
    metric_cols: Sequence[str] | None = None,
    feasible_only: bool = False,
) -> pd.DataFrame:
    """Per-group counts, feasibility rate and mean/std of metrics.

    feasibility_rate_pct = n_feasible / n_instances * 100 over ALL rows of the group
    (failed methods included). Mean/std use rows with a solution (or only feasible
    rows if feasible_only=True); std is the sample std (ddof=1), NaN for one instance.
    """
    group_cols = list(group_cols)
    metrics = [c for c in (metric_cols or DEFAULT_AGG_METRICS) if c in df.columns]
    counts = df.groupby(group_cols, sort=True, dropna=False).agg(
        n_instances=("seed", "size"),
        n_with_solution=("has_solution", "sum"),
        n_feasible=("feasible", "sum"),
    )
    counts["feasibility_rate_pct"] = 100.0 * counts["n_feasible"] / counts["n_instances"]

    sub = df[df["feasible"]] if feasible_only else df[df["has_solution"]]
    names = [f"{m}_{s}" for m in metrics for s in ("mean", "std")]
    if sub.empty:
        stats = pd.DataFrame(np.nan, index=counts.index, columns=names)
    else:
        stats = sub.groupby(group_cols, sort=True, dropna=False)[metrics].agg(["mean", "std"])
        stats.columns = [f"{m}_{s}" for m, s in stats.columns]
    return counts.join(stats, how="left").reset_index()


# ------------------------------------------------------------------ consistency
def _close(a: float, b: float, rel: float = 1.0e-9, abs_: float = 1.0e-12) -> bool:
    return math.isclose(a, b, rel_tol=rel, abs_tol=abs_)


def validate_records(
    df: pd.DataFrame,
    key_cols: Sequence[str] = SETTING_COLUMNS,
    objective_rel_tol: float = 1.0e-6,
) -> list[str]:
    """Return a list of consistency problems (empty list = all checks passed)."""
    problems: list[str] = []

    for r in df[df["has_solution"]].itertuples():
        tag = f"row {r.Index} ({r.method}, N={r.N}, seed={r.seed})"
        if r.n_edge + r.n_cloud != r.N:
            problems.append(f"{tag}: n_edge + n_cloud != N")
        if not _close(r.edge_ratio_pct + r.cloud_ratio_pct, 100.0):
            problems.append(f"{tag}: edge% + cloud% != 100")
        if r.y != (1 if r.n_cloud > 0 else 0):
            problems.append(f"{tag}: Cloud indicator y inconsistent with assignment")
        if not isinstance(r.x_bits, str) or len(r.x_bits) != r.N or r.x_bits.count("1") != r.n_edge:
            problems.append(f"{tag}: x_bits inconsistent with n_edge/N")
        if not _close(r.E_J, r.E_base_J + r.E_edge_J + r.E_tx_J):
            problems.append(f"{tag}: E != E_base + E_edge + E_tx")
        if not _close(r.T_s, max(r.T_E_s, r.T_cloud_branch_s)):
            problems.append(f"{tag}: T != max(T_E, T_comm + T_C)")
        j_direct = r.alpha * r.T_s / r.T_ref_s + r.beta * r.E_J / r.E_ref_J
        if not _close(r.J, j_direct):
            problems.append(f"{tag}: J ({r.J}) != alpha*T/T_ref + beta*E/E_ref ({j_direct})")
        if bool(r.feasible) != (bool(r.memory_ok) and bool(r.deadline_ok)):
            problems.append(f"{tag}: feasible != memory_ok and deadline_ok")
        if r.method in ("milp", "exhaustive") and not r.feasible:
            problems.append(f"{tag}: optimal method returned an infeasible assignment")

    for r in df[~df["has_solution"]].itertuples():
        tag = f"row {r.Index} ({r.method}, N={r.N}, seed={r.seed})"
        if r.feasible:
            problems.append(f"{tag}: no solution but marked feasible")
        if not math.isnan(r.J):
            problems.append(f"{tag}: no solution but J is not NaN")
        if r.method == "milp" and "infeas" not in str(r.status).lower():
            problems.append(f"{tag}: unexpected MILP failure (status={r.status})")

    for key, grp in df.groupby(list(key_cols), sort=False, dropna=False):
        if grp["method"].duplicated().any():
            problems.append(f"duplicate method rows for setting {key}")
            continue
        by = {r.method: r for r in grp.itertuples()}
        milp, ex = by.get("milp"), by.get("exhaustive")
        if milp is not None and ex is not None and milp.has_solution != ex.has_solution:
            problems.append(f"setting {key}: MILP and Exhaustive disagree on having a solution")
        if milp is None or not milp.has_solution:
            continue
        tol = objective_rel_tol * abs(milp.J) + 1.0e-9
        for name, r in by.items():
            if name == "milp" or not r.has_solution or not r.feasible:
                continue
            if r.J < milp.J - tol:
                problems.append(
                    f"setting {key}: feasible {name} (J={r.J}) beats MILP (J={milp.J})"
                )
        if ex is not None and ex.has_solution and abs(ex.J - milp.J) > tol:
            problems.append(
                f"setting {key}: Exhaustive J ({ex.J}) differs from MILP J ({milp.J})"
            )
    return problems
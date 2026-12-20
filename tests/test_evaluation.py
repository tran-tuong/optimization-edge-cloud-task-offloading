"""Unit tests for src/evaluation.py."""
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.baselines import all_cloud, all_edge, greedy
from src.evaluation import (
    add_greedy_gap,
    aggregate,
    greedy_gap_pct,
    record_from_baseline,
    record_from_exhaustive,
    record_from_milp,
    records_to_dataframe,
    validate_records,
)
from src.exhaustive_search import exhaustive_search
from src.optimization import load_solver_config, solve_pipeline
from src.system_model import load_system_params, load_tolerances
from src.workload import generate_workload, load_workload_params

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
SOLVER = load_solver_config(CONFIG_PATH)
TOL = load_tolerances(CONFIG_PATH)
BASE = load_system_params(CONFIG_PATH)
WP = load_workload_params(CONFIG_PATH)
SEEDS = list(range(2026, 2032))


def build_records(n, seed, p=BASE, with_exhaustive=True):
    w = generate_workload(n, seed, WP)
    pr = solve_pipeline(w, p, SOLVER, TOL)
    recs = [record_from_milp(pr, w, p)]
    if pr.d_max_s is None:
        return recs
    d, tmin = pr.d_max_s, pr.latency_only.T_min_s
    for res in (all_edge(w, p, d, TOL), all_cloud(w, p, d, TOL), greedy(w, p, d, TOL)):
        recs.append(record_from_baseline(res, w, p, d, tmin))
    if with_exhaustive:
        recs.append(record_from_exhaustive(exhaustive_search(w, p, TOL), w, p))
    return recs


@pytest.fixture(scope="module")
def df() -> pd.DataFrame:
    recs = []
    for s in SEEDS:
        recs += build_records(8, s)
    return add_greedy_gap(records_to_dataframe(recs))


# ---------------------------------------------------------------------- records
def test_milp_record_matches_direct_metrics():
    w = generate_workload(8, 2026, WP)
    pr = solve_pipeline(w, BASE, SOLVER, TOL)
    rec = record_from_milp(pr, w, BASE)
    m = pr.weighted.metrics
    assert rec["method"] == "milp" and rec["has_solution"] and rec["feasible"]
    assert rec["J"] == m.J and rec["T_s"] == m.T_s and rec["E_J"] == m.E_J
    assert rec["edge_ratio_pct"] + rec["cloud_ratio_pct"] == pytest.approx(100.0)
    assert rec["x_bits"] == "".join(str(v) for v in m.x)
    assert rec["bandwidth_Mbps"] == 50.0 and rec["rtt_ms"] == 20.0
    assert rec["T_min_s"] == pr.latency_only.T_min_s and rec["d_max_s"] == pr.d_max_s


def test_milp_infeasible_record_when_kappa_below_one():
    w = generate_workload(8, 2026, WP)
    p = BASE.with_updates(kappa=0.5)
    rec = record_from_milp(solve_pipeline(w, p, SOLVER, TOL), w, p)
    assert rec["has_solution"] is False and rec["feasible"] is False
    assert "infeas" in rec["status"].lower()
    assert math.isnan(rec["J"]) and math.isfinite(rec["T_min_s"]) and math.isfinite(rec["d_max_s"])


def test_greedy_failure_record():
    w = generate_workload(8, 2026, WP)
    res = greedy(w, BASE, 1.0e-6, TOL)
    rec = record_from_baseline(res, w, BASE, 1.0e-6, math.nan)
    assert rec["has_solution"] is False and rec["feasible"] is False
    assert math.isnan(rec["J"]) and pd.isna(rec["memory_ok"])
    assert rec["failed_at_task"] >= 1
    assert rec["T_ref_s"] == pytest.approx(float(w.L_edge_s.sum()))


def test_infeasible_baseline_is_not_counted_as_feasible():
    w = generate_workload(10, 2026, WP)
    pr = solve_pipeline(w, BASE, SOLVER, TOL)
    res = all_edge(w, BASE, pr.d_max_s, TOL)
    rec = record_from_baseline(res, w, BASE, pr.d_max_s, pr.latency_only.T_min_s)
    assert rec["has_solution"] is True and rec["feasible"] is False
    assert rec["J"] == pytest.approx(1.0)


def test_context_cannot_override_core_columns():
    w = generate_workload(5, 2026, WP)
    pr = solve_pipeline(w, BASE, SOLVER, TOL)
    with pytest.raises(ValueError):
        record_from_milp(pr, w, BASE, {"N": 99})
    rec = record_from_milp(pr, w, BASE, {"experiment": "exp_test"})
    assert rec["experiment"] == "exp_test"


def test_empty_records_rejected():
    with pytest.raises(ValueError):
        records_to_dataframe([])


# --------------------------------------------------------------------- Greedy gap
def test_gap_formula_and_nan_cases():
    assert greedy_gap_pct(1.1, 1.0) == pytest.approx(10.0)
    assert greedy_gap_pct(1.0, 1.0) == 0.0
    for a, b in ((math.nan, 1.0), (1.0, math.nan), (1.0, 0.0), (math.inf, 1.0)):
        assert math.isnan(greedy_gap_pct(a, b))


def test_add_greedy_gap(df):
    g = df[df["method"] == "greedy"]
    for r in g.itertuples():
        if r.has_solution:
            assert r.greedy_gap_pct == pytest.approx(100 * (r.J - r.J_milp) / r.J_milp)
            assert r.greedy_gap_pct >= -1e-7
        else:
            assert math.isnan(r.greedy_gap_pct)
    assert df.loc[df["method"] != "greedy", "greedy_gap_pct"].isna().all()


# ------------------------------------------------------------------- aggregation
def test_aggregate_mean_std_and_counts(df):
    a = aggregate(df, ["method", "N"])
    r = a[(a["method"] == "milp") & (a["N"] == 8)].iloc[0]
    vals = df.loc[df["method"] == "milp", "J"].to_numpy()
    assert r["n_instances"] == len(SEEDS) and r["n_feasible"] == len(SEEDS)
    assert r["J_mean"] == pytest.approx(vals.mean())
    assert r["J_std"] == pytest.approx(vals.std(ddof=1))
    assert r["feasibility_rate_pct"] == pytest.approx(100.0)


def test_feasibility_rate_uses_all_instances(df):
    a = aggregate(df, ["method"])
    ae = df[df["method"] == "all_edge"]
    r = a[a["method"] == "all_edge"].iloc[0]
    assert r["feasibility_rate_pct"] == pytest.approx(100 * ae["feasible"].mean())
    assert r["n_instances"] == len(ae)


def test_aggregate_feasible_only(df):
    a = aggregate(df, ["method"], feasible_only=True)
    g = df[(df["method"] == "greedy") & df["feasible"]]
    r = a[a["method"] == "greedy"].iloc[0]
    assert r["J_mean"] == pytest.approx(g["J"].mean())


# ------------------------------------------------------------------- validation
def test_validate_clean_data_has_no_problems(df):
    assert validate_records(df) == []


def test_validate_detects_inconsistent_j(df):
    bad = df.copy()
    i = bad.index[bad["method"] == "greedy"][0]
    bad.loc[i, "J"] = bad.loc[i, "J"] * 1.01
    assert any("J (" in s for s in validate_records(bad))


def test_validate_detects_method_beating_milp(df):
    bad = df.copy()
    i = bad.index[bad["method"] == "greedy"][0]
    seed = bad.loc[i, "seed"]
    j_milp = bad.loc[(bad["method"] == "milp") & (bad["seed"] == seed), "J"].iloc[0]
    bad.loc[i, "J"] = 0.5 * j_milp
    assert any("beats MILP" in s for s in validate_records(bad))


def test_validate_detects_exhaustive_mismatch(df):
    bad = df.copy()
    i = bad.index[bad["method"] == "exhaustive"][0]
    bad.loc[i, "J"] = bad.loc[i, "J"] * 1.5
    assert any("Exhaustive J" in s for s in validate_records(bad))


def test_validate_detects_duplicate_methods(df):
    bad = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    assert any("duplicate" in s for s in validate_records(bad))
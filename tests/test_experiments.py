"""Tests for src/experiments.py (small N, few instances: fast)."""
from __future__ import annotations

import copy
from pathlib import Path

import pandas as pd
import pytest
import yaml

from src.experiments import (
    EXPERIMENT_GROUPS,
    build_context,
    build_specs,
    resolve_instances,
    run_experiment,
)
from src.evaluation import validate_records

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


@pytest.fixture(scope="module")
def base_cfg() -> dict:
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    ex = cfg["experiments"]
    ex["exp1_baseline_comparison"].update(N_values=[5, 8], exhaustive_N_values=[5, 8])
    ex["exp2_latency_energy_tradeoff"].update(N_values=[6], exhaustive_N_values=[6])
    ex["exp3_network_sensitivity"].update(
        N_values=[6], exhaustive_N_values=[6],
        bandwidth_Mbps_values=[5, 50], rtt_ms_values=[5, 50], rho_C_values=[2, 8],
    )
    ex["exp4_deadline_sensitivity"].update(N_values=[6], exhaustive_N_values=[6])
    return cfg


@pytest.fixture()
def cfg(base_cfg) -> dict:
    return copy.deepcopy(base_cfg)


def test_exp1_rows_files_and_consistency(cfg, tmp_path):
    out = run_experiment("exp1", cfg, n_instances=2, out_dir=tmp_path)["exp1_baseline"]
    assert len(out.raw) == 2 * 2 * 5            # 2 N x 2 seeds x 5 methods
    assert set(out.raw["method"]) == {"milp", "all_edge", "all_cloud", "greedy", "exhaustive"}
    assert out.problems == ()
    assert validate_records(out.raw) == []
    for key in ("raw", "agg", "agg_feasible", "config"):
        assert out.paths[key].exists()
    snap = yaml.safe_load(out.paths["config"].read_text(encoding="utf-8"))
    assert snap["seeds"] == [cfg["reproducibility"]["base_seed"] + k for k in range(2)]
    assert snap["n_instances"] == 2


def test_milp_matches_exhaustive(cfg, tmp_path):
    raw = run_experiment("exp1", cfg, n_instances=3, out_dir=tmp_path)["exp1_baseline"].raw
    m = raw[raw["method"] == "milp"].set_index(["N", "seed"])["J"]
    e = raw[raw["method"] == "exhaustive"].set_index(["N", "seed"])["J"]
    assert (m - e).abs().max() <= 1e-6 * m.abs().max()


def test_exhaustive_only_for_allowed_n(cfg, tmp_path):
    cfg["experiments"]["exp1_baseline_comparison"]["exhaustive_N_values"] = [5]
    raw = run_experiment("exp1", cfg, n_instances=1, out_dir=tmp_path)["exp1_baseline"].raw
    assert set(raw.loc[raw["method"] == "exhaustive", "N"]) == {5}


def test_exhaustive_n_above_max_tasks_rejected(cfg, tmp_path):
    cfg["experiments"]["exp1_baseline_comparison"]["exhaustive_N_values"] = [30]
    with pytest.raises(ValueError):
        run_experiment("exp1", cfg, n_instances=1, out_dir=tmp_path)


def test_greedy_gap_nonnegative(cfg, tmp_path):
    raw = run_experiment("exp1", cfg, n_instances=3, out_dir=tmp_path)["exp1_baseline"].raw
    gaps = raw.loc[raw["method"] == "greedy", "greedy_gap_pct"].dropna()
    assert len(gaps) > 0 and (gaps >= -1e-6).all()


def test_reproducible(cfg, tmp_path):
    a = run_experiment("exp1", cfg, n_instances=2, out_dir=tmp_path / "a")["exp1_baseline"].raw
    b = run_experiment("exp1", cfg, n_instances=2, out_dir=tmp_path / "b")["exp1_baseline"].raw
    pd.testing.assert_frame_equal(
        a.drop(columns=["runtime_s"]), b.drop(columns=["runtime_s"]), check_exact=False, rtol=1e-9
    )


def test_exp2_alpha_endpoints_and_common_instances(cfg, tmp_path):
    raw = run_experiment("exp2", cfg, n_instances=2, out_dir=tmp_path)["exp2_tradeoff"].raw
    assert len(raw) == 7 * 2 * 5
    assert {0.0, 1.0} <= set(raw["alpha"])
    milp = raw[raw["method"] == "milp"]
    assert milp["feasible"].all()
    # common random numbers: T_ref depends only on the instance, not on alpha
    assert (raw.groupby("seed")["T_ref_s"].nunique() == 1).all()


def test_exp3_network_grid_and_rho(cfg, tmp_path):
    outs = run_experiment("exp3", cfg, n_instances=2, out_dir=tmp_path)
    assert set(outs) == {"exp3_network", "exp3_rho_C"}
    assert len(outs["exp3_network"].raw) == 4 * 2 * 5     # 2 R x 2 tau x 2 seeds x 5 methods
    assert len(outs["exp3_rho_C"].raw) == 2 * 2 * 5       # 2 rho x 2 seeds x 5 methods
    assert set(outs["exp3_rho_C"].raw["rho_C"]) == {2.0, 8.0}


def test_exp4_kappa_one_milp_always_feasible(cfg, tmp_path):
    raw = run_experiment("exp4", cfg, n_instances=3, out_dir=tmp_path)["exp4_deadline"].raw
    milp = raw[(raw["method"] == "milp") & (raw["kappa"] == 1.0)]
    assert len(milp) == 3 and milp["feasible"].all()


def test_invalid_arguments(cfg, tmp_path):
    with pytest.raises(ValueError):
        run_experiment("exp9", cfg, out_dir=tmp_path)
    with pytest.raises(ValueError):
        resolve_instances(cfg, "full", None)
    with pytest.raises(ValueError):
        resolve_instances(cfg, "dev", 0)


def test_groups_cover_all_specs(cfg):
    specs = build_specs(cfg, build_context(cfg))
    assert set(specs) == set(EXPERIMENT_GROUPS["all"])
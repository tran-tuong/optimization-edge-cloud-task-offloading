"""Unit tests for src/exhaustive_search.py (vs direct brute force and vs MILP)."""
import itertools
import math
from pathlib import Path

import pytest

from src.exhaustive_search import exhaustive_search, load_max_tasks
from src.optimization import load_solver_config, solve_pipeline
from src.system_model import (
    deadline_from_tmin,
    evaluate_assignment,
    load_system_params,
    load_tolerances,
)
from src.workload import generate_workload, load_workload_params

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
SOLVER = load_solver_config(CONFIG_PATH)
TOL = load_tolerances(CONFIG_PATH)
BASE = load_system_params(CONFIG_PATH)
WP = load_workload_params(CONFIG_PATH)


def make_instance(n, seed, memory_fraction=None):
    w = generate_workload(n, seed, WP)
    p = BASE
    if memory_fraction is not None:
        p = p.with_updates(edge_memory_MiB=memory_fraction * float(w.m_MiB.sum()))
    return w, p


def direct_bruteforce(w, p):
    """Reference using only evaluate_assignment in plain Python loops."""
    t_min = math.inf
    for bits in itertools.product((0, 1), repeat=w.n_tasks):
        m = evaluate_assignment(w, p, bits, None, TOL)
        if m.memory_ok:
            t_min = min(t_min, m.T_s)
    d_max = deadline_from_tmin(t_min, p.kappa, TOL.deadline_eps_rel)
    best = math.inf
    for bits in itertools.product((0, 1), repeat=w.n_tasks):
        m = evaluate_assignment(w, p, bits, d_max, TOL)
        if m.feasible:
            best = min(best, m.J)
    return t_min, d_max, best


def test_max_tasks_from_config():
    assert load_max_tasks(CONFIG_PATH) == 20


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("memory_fraction", [None, 0.4])
@pytest.mark.parametrize("alpha", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("kappa", [1.0, 1.2, 2.0])
def test_matches_direct_bruteforce(seed, memory_fraction, alpha, kappa):
    w, p = make_instance(6, 5000 + seed, memory_fraction)
    p = p.with_alpha(alpha).with_updates(kappa=kappa)
    res = exhaustive_search(w, p, TOL)
    t_min, d_max, best = direct_bruteforce(w, p)
    assert res.ok
    assert res.n_evaluated == 2 ** 6
    assert res.T_min_s == pytest.approx(t_min, rel=1e-12)
    assert res.d_max_s == pytest.approx(d_max, rel=1e-12)
    assert res.metrics.J == pytest.approx(best, rel=1e-9, abs=1e-12)
    assert res.metrics.feasible
    assert res.n_near_optimal >= 1 and res.n_feasible >= res.n_near_optimal


@pytest.mark.parametrize("n", [5, 10, 15])
@pytest.mark.parametrize("seed", [2026, 2027, 2028])
def test_matches_milp(n, seed):
    w = generate_workload(n, seed, WP)
    ex = exhaustive_search(w, BASE, TOL)
    mi = solve_pipeline(w, BASE, SOLVER, TOL)
    assert ex.ok and mi.ok
    assert ex.T_min_s == pytest.approx(mi.latency_only.T_min_s, rel=1e-6)
    assert ex.d_max_s == pytest.approx(mi.d_max_s, rel=1e-6)
    assert ex.metrics.J == pytest.approx(mi.weighted.metrics.J, rel=1e-6, abs=1e-9)


@pytest.mark.parametrize("alpha", [0.0, 1.0])
@pytest.mark.parametrize("kappa", [1.0, 3.0])
@pytest.mark.parametrize("memory_fraction", [None, 0.3])
def test_matches_milp_extreme_settings(alpha, kappa, memory_fraction):
    w, p = make_instance(9, 6000, memory_fraction)
    p = p.with_alpha(alpha).with_updates(kappa=kappa)
    ex = exhaustive_search(w, p, TOL)
    mi = solve_pipeline(w, p, SOLVER, TOL)
    assert ex.ok and mi.ok
    assert ex.metrics.J == pytest.approx(mi.weighted.metrics.J, rel=1e-6, abs=1e-9)


def test_chunking_does_not_change_result():
    w, p = make_instance(9, 2026)
    a = exhaustive_search(w, p, TOL)
    b = exhaustive_search(w, p, TOL, chunk_size=7)
    assert a.x == b.x and a.metrics.J == b.metrics.J
    assert (a.n_feasible, a.n_memory_feasible) == (b.n_feasible, b.n_memory_feasible)


def test_deterministic():
    w, p = make_instance(8, 2026)
    assert exhaustive_search(w, p, TOL).x == exhaustive_search(w, p, TOL).x


def test_bit_encoding_all_cloud_and_all_edge():
    w = generate_workload(6, 2026, WP)
    forced_cloud = exhaustive_search(w, BASE.with_updates(edge_memory_MiB=1.0), TOL)
    assert forced_cloud.x == (0,) * 6 and forced_cloud.y == 1
    slow = BASE.with_updates(bandwidth_bps=1.0e3, edge_memory_MiB=1.0e9)
    all_edge = exhaustive_search(w, slow, TOL)
    assert all_edge.x == (1,) * 6 and all_edge.y == 0
    assert all_edge.metrics.J == pytest.approx(1.0)


def test_kappa_below_one_has_no_feasible_assignment():
    w, p = make_instance(6, 2026)
    res = exhaustive_search(w, p.with_updates(kappa=0.5), TOL)
    assert res.has_solution is False and res.x is None and res.metrics is None
    assert res.n_feasible == 0 and res.n_memory_feasible > 0


@pytest.mark.parametrize("n", [21, 30])
def test_refuses_large_n(n):
    w = generate_workload(n, 2026, WP)
    with pytest.raises(ValueError):
        exhaustive_search(w, BASE, TOL, max_tasks=20)


@pytest.mark.parametrize("bad", [0, -1, 1.5, True, None])
def test_invalid_chunk_size_rejected(bad):
    w = generate_workload(5, 2026, WP)
    with pytest.raises(ValueError):
        exhaustive_search(w, BASE, TOL, chunk_size=bad)
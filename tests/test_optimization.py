"""Unit tests for src/optimization.py (MILP vs independent brute force)."""
import itertools
import math
from pathlib import Path

import numpy as np
import pytest

from src.optimization import (
    SolverConfig,
    load_solver_config,
    solve_latency_only,
    solve_pipeline,
    solve_weighted,
)
from src.system_model import (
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
    """Instance; memory_fraction sets M_E = fraction * sum(m_i) to make memory bind."""
    w = generate_workload(n, seed, WP)
    p = BASE
    if memory_fraction is not None:
        p = p.with_updates(edge_memory_MiB=memory_fraction * float(w.m_MiB.sum()))
    return w, p


def brute_force_tmin(w, p):
    """Minimum T over memory-feasible assignments (no deadline)."""
    best = math.inf
    for bits in itertools.product((0, 1), repeat=w.n_tasks):
        m = evaluate_assignment(w, p, bits, None, TOL)
        if m.memory_ok:
            best = min(best, m.T_s)
    return best


def brute_force_best_j(w, p, d_max_s):
    """Minimum J over assignments feasible for memory and deadline."""
    best_j, best_x = math.inf, None
    for bits in itertools.product((0, 1), repeat=w.n_tasks):
        m = evaluate_assignment(w, p, bits, d_max_s, TOL)
        if m.feasible and m.J < best_j:
            best_j, best_x = m.J, bits
    return best_j, best_x


# ------------------------------------------------------------------ solver config
def test_solver_config_loads_from_yaml():
    assert SOLVER.name == "HIGHS"
    assert SOLVER.threads == 1
    assert SOLVER.mip_rel_gap == pytest.approx(1e-9)


@pytest.mark.parametrize(
    "changes",
    [{"name": "GUROBI"}, {"time_limit_s": 0.0}, {"threads": 0}, {"mip_rel_gap": -1.0},
     {"mip_feasibility_tolerance": 0.0}, {"random_seed": -1}],
)
def test_invalid_solver_config_rejected(changes):
    with pytest.raises(ValueError):
        SolverConfig(**changes)


# ------------------------------------------------------------- latency-only vs brute force
@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("memory_fraction", [None, 0.6, 0.3])
def test_tmin_matches_bruteforce(seed, memory_fraction):
    w, p = make_instance(8, 3000 + seed, memory_fraction)
    res = solve_latency_only(w, p, SOLVER, TOL)
    assert res.ok, (res.status, res.checks)
    assert res.T_min_s == pytest.approx(brute_force_tmin(w, p), rel=1e-6)
    assert res.t_solver_s == pytest.approx(res.T_min_s, rel=1e-6)
    assert res.metrics.memory_ok


# -------------------------------------------- weighted MILP vs brute force (all alphas, kappas)
@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("memory_fraction", [None, 0.4])
@pytest.mark.parametrize("alpha", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("kappa", [1.0, 1.2, 2.0])
def test_weighted_milp_matches_bruteforce(seed, memory_fraction, alpha, kappa):
    w, p = make_instance(8, 4000 + seed, memory_fraction)
    p = p.with_alpha(alpha).with_updates(kappa=kappa)
    r = solve_pipeline(w, p, SOLVER, TOL)
    assert r.ok, (r.latency_only.status, r.weighted.status if r.weighted else None)

    assert r.latency_only.T_min_s == pytest.approx(brute_force_tmin(w, p), rel=1e-6)
    assert r.d_max_s == pytest.approx(kappa * r.latency_only.T_min_s * (1 + TOL.deadline_eps_rel))

    best_j, _ = brute_force_best_j(w, p, r.d_max_s)
    assert r.weighted.metrics.J == pytest.approx(best_j, rel=1e-6, abs=1e-9)
    assert r.weighted.objective_solver == pytest.approx(best_j, rel=1e-6, abs=1e-9)
    # the returned assignment itself must be feasible (independent evaluation)
    chk = evaluate_assignment(w, p, r.weighted.x, r.d_max_s, TOL)
    assert chk.feasible


# --------------------------------------------- properties on the actual experiment sizes
@pytest.mark.parametrize("n", [5, 10, 20, 30])
def test_pipeline_solution_satisfies_all_constraints(n):
    w = generate_workload(n, 2026, WP)
    r = solve_pipeline(w, BASE, SOLVER, TOL)
    assert r.ok, (r.latency_only.checks, r.weighted.checks if r.weighted else None)
    m = r.weighted.metrics

    assert m.edge_memory_used_MiB <= BASE.edge_memory_MiB * (1 + 1e-6)
    assert m.T_s <= r.d_max_s * (1 + 1e-6)
    assert m.T_s == pytest.approx(max(m.T_E_s, m.T_cloud_branch_s))
    assert r.weighted.t_solver_s == pytest.approx(m.T_s, rel=1e-6)    # t == max branch latency
    assert m.y == (1 if m.n_cloud > 0 else 0)
    assert r.weighted.objective_solver == pytest.approx(m.J, rel=1e-6)
    # the T_min assignment is feasible for the weighted problem, so J* <= J(T_min assignment)
    j_tmin = evaluate_assignment(w, BASE, r.latency_only.x, r.d_max_s, TOL).J
    assert m.J <= j_tmin + 1e-9
    assert r.latency_only.T_min_s <= m.T_s + 1e-9


def test_j_is_nonincreasing_in_kappa():
    w = generate_workload(10, 2026, WP)
    js = []
    for kappa in (1.0, 1.2, 1.5, 2.0, 3.0):
        r = solve_pipeline(w, BASE.with_updates(kappa=kappa), SOLVER, TOL)
        assert r.ok
        js.append(r.weighted.metrics.J)
    assert all(b <= a + 1e-7 for a, b in zip(js, js[1:])), js


def test_kappa_one_is_feasible_and_binds_at_tmin():
    w = generate_workload(10, 2026, WP)
    r = solve_pipeline(w, BASE.with_updates(kappa=1.0), SOLVER, TOL)
    assert r.ok
    assert r.weighted.metrics.T_s <= r.d_max_s * (1 + 1e-6)
    assert r.weighted.metrics.T_s == pytest.approx(r.latency_only.T_min_s, rel=1e-5)


# ------------------------------------------------------------------- edge cases
def test_no_edge_memory_forces_all_cloud():
    w = generate_workload(6, 2026, WP)
    p = BASE.with_updates(edge_memory_MiB=1.0)     # every m_i >= 128 MiB
    r = solve_pipeline(w, p, SOLVER, TOL)
    assert r.ok
    assert r.latency_only.x == (0,) * 6 and r.weighted.x == (0,) * 6
    assert r.weighted.y == 1


def test_very_slow_network_gives_all_edge_with_y_zero():
    w = generate_workload(5, 2026, WP)
    p = BASE.with_updates(bandwidth_bps=1.0e3, edge_memory_MiB=1.0e9)
    r = solve_pipeline(w, p, SOLVER, TOL)
    assert r.ok
    assert r.latency_only.x == (1,) * 5 and r.weighted.x == (1,) * 5
    assert r.weighted.y == 0
    assert r.latency_only.T_min_s == pytest.approx(float(w.L_edge_s.sum()))
    assert r.weighted.metrics.J == pytest.approx(1.0)


def test_infeasible_deadline_is_handled_explicitly():
    w = generate_workload(8, 2026, WP)
    res = solve_weighted(w, BASE, 1.0e-6, SOLVER, TOL)
    assert res.has_solution is False and res.ok is False
    assert res.x is None and res.metrics is None
    assert "infeas" in res.status.lower()


def test_kappa_below_one_gives_no_feasible_assignment():
    w = generate_workload(8, 2026, WP)
    r = solve_pipeline(w, BASE.with_updates(kappa=0.5), SOLVER, TOL)
    assert r.latency_only.ok
    assert r.weighted is not None and r.weighted.has_solution is False
    assert r.ok is False


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf"), None])
def test_invalid_deadline_rejected(bad):
    w = generate_workload(5, 2026, WP)
    with pytest.raises(ValueError):
        solve_weighted(w, BASE, bad, SOLVER, TOL)
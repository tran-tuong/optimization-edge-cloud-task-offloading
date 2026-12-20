"""Unit tests for src/baselines.py."""
from pathlib import Path

import numpy as np
import pytest

from src.baselines import all_cloud, all_edge, greedy, load_greedy_tie_break
from src.optimization import load_solver_config, solve_pipeline
from src.system_model import (
    evaluate_assignment,
    load_system_params,
    load_tolerances,
    reference_values,
)
from src.workload import Workload, generate_workload, load_workload_params

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
SOLVER = load_solver_config(CONFIG_PATH)
TOL = load_tolerances(CONFIG_PATH)
BASE = load_system_params(CONFIG_PATH)
WP = load_workload_params(CONFIG_PATH)


@pytest.fixture()
def hand_workload() -> Workload:
    return Workload(
        L_edge_s=np.array([0.1, 0.2, 0.3]),
        d_bits=np.array([1e6, 2e6, 3e6]),
        m_MiB=np.array([100.0, 200.0, 300.0]),
        seed=0,
    )


# ------------------------------------------------------------------ All-Edge
@pytest.mark.parametrize("seed", range(5))
def test_all_edge_properties(seed):
    w = generate_workload(10, 2026 + seed, WP)
    r = all_edge(w, BASE, 1.0e9, TOL)
    T_ref, E_ref = reference_values(w, BASE)
    assert r.has_solution and r.x == (1,) * 10
    assert r.metrics.y == 0
    assert r.metrics.T_s == pytest.approx(T_ref)
    assert r.metrics.E_J == pytest.approx(E_ref)
    assert r.metrics.J == pytest.approx(1.0)
    assert r.feasible is True            # N=10 fits in memory, deadline is huge


def test_all_edge_memory_infeasibility_reported_not_hidden():
    w = generate_workload(30, 2026, WP)  # sum m ~ 13 GiB > 6 GiB
    r = all_edge(w, BASE, 1.0e9, TOL)
    assert r.has_solution is True
    assert r.memory_ok is False and r.feasible is False
    assert r.metrics.J == pytest.approx(1.0)
    assert "INFEASIBLE" in r.message and "memory" in r.message


def test_all_edge_deadline_infeasibility_reported():
    w = generate_workload(10, 2026, WP)
    pr = solve_pipeline(w, BASE, SOLVER, TOL)
    r = all_edge(w, BASE, pr.d_max_s, TOL)
    assert r.memory_ok is True and r.deadline_ok is False and r.feasible is False


# ------------------------------------------------------------------ All-Cloud
def test_all_cloud_properties():
    w = generate_workload(10, 2026, WP)
    r = all_cloud(w, BASE, 1.0e9, TOL)
    assert r.x == (0,) * 10 and r.metrics.y == 1
    assert r.metrics.edge_memory_used_MiB == 0.0 and r.memory_ok is True
    assert r.metrics.edge_ratio_pct == 0.0
    assert r.feasible is True


def test_all_cloud_deadline_infeasibility_reported():
    w = generate_workload(10, 2026, WP)
    pr = solve_pipeline(w, BASE, SOLVER, TOL)
    r = all_cloud(w, BASE, pr.d_max_s, TOL)
    assert r.metrics.T_s > pr.d_max_s
    assert r.deadline_ok is False and r.feasible is False
    assert "deadline" in r.message


# --------------------------------------------------------------------- Greedy
def test_greedy_hand_example(hand_workload):
    # Order by L desc: task3, task2, task1.
    # step1 (task3): Edge J=0.5 vs Cloud J=0.19875 -> Cloud
    # step2 (task2): Edge J=0.338333 vs Cloud J=0.314583 -> Cloud
    # step3 (task1): Edge J=0.35625 vs Cloud J=0.3725 -> Edge
    r = greedy(hand_workload, BASE, 10.0, TOL)
    assert r.has_solution and r.feasible
    assert r.x == (1, 0, 0)
    assert r.metrics.J == pytest.approx(0.35625)


def test_greedy_uses_descending_latency_order():
    # Memory only allows one task on Edge. The first processed (largest L) gets
    # first choice; here Edge is clearly better only for the largest task.
    w = Workload(
        L_edge_s=np.array([0.05, 0.40]),
        d_bits=np.array([5e6, 5e6]),
        m_MiB=np.array([500.0, 500.0]),
        seed=0,
    )
    p = BASE.with_updates(edge_memory_MiB=600.0, bandwidth_bps=1.0e6)  # slow link
    r = greedy(w, p, 100.0, TOL)
    assert r.has_solution and r.metrics.memory_ok
    assert r.x[1] == 1       # the largest-latency task (index 1) is placed first -> Edge


def test_greedy_reports_failure_explicitly():
    w = generate_workload(8, 2026, WP)
    r = greedy(w, BASE, 1.0e-6, TOL)     # deadline far below any achievable T
    assert r.has_solution is False and r.feasible is False
    assert r.x is None and r.metrics is None
    assert r.failed_at_task is not None and "FAILED" in r.message


def test_greedy_forced_cloud_when_no_edge_memory():
    w = generate_workload(6, 2026, WP)
    p = BASE.with_updates(edge_memory_MiB=1.0)
    r = greedy(w, p, 1.0e9, TOL)
    assert r.x == (0,) * 6 and r.metrics.y == 1


@pytest.mark.parametrize("n", [5, 10, 20, 30])
@pytest.mark.parametrize("seed", [2026, 2027, 2028])
@pytest.mark.parametrize("alpha", [0.0, 0.5, 1.0])
def test_greedy_feasible_and_never_better_than_milp(n, seed, alpha):
    w = generate_workload(n, seed, WP)
    p = BASE.with_alpha(alpha)
    pr = solve_pipeline(w, p, SOLVER, TOL)
    assert pr.ok
    r = greedy(w, p, pr.d_max_s, TOL)
    if r.has_solution:
        chk = evaluate_assignment(w, p, r.x, pr.d_max_s, TOL)
        assert chk.feasible and r.feasible
        assert chk.edge_memory_used_MiB <= p.edge_memory_MiB * (1 + 1e-6)
        assert chk.T_s <= pr.d_max_s * (1 + 1e-6)
        assert r.metrics.J >= pr.weighted.metrics.J - 1e-9   # MILP is the optimum
    else:
        assert r.failed_at_task is not None


def test_greedy_deterministic():
    w = generate_workload(20, 2026, WP)
    assert greedy(w, BASE, 5.0, TOL).x == greedy(w, BASE, 5.0, TOL).x


def test_greedy_tie_break_options_run_and_validate():
    w = generate_workload(10, 2026, WP)
    assert greedy(w, BASE, 5.0, TOL, tie_break="edge").has_solution
    assert greedy(w, BASE, 5.0, TOL, tie_break="cloud").has_solution
    with pytest.raises(ValueError):
        greedy(w, BASE, 5.0, TOL, tie_break="random")


def test_tie_break_from_config():
    assert load_greedy_tie_break(CONFIG_PATH) == "edge"


# ------------------------------------------------------------------ input checks
@pytest.mark.parametrize("fn", [all_edge, all_cloud, greedy])
@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf"), None])
def test_invalid_deadline_rejected(fn, bad):
    w = generate_workload(5, 2026, WP)
    with pytest.raises(ValueError):
        fn(w, BASE, bad, TOL)
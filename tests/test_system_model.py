"""Unit tests for src/system_model.py."""
import itertools
from pathlib import Path

import numpy as np
import pytest

from src.system_model import (
    SystemParams,
    Tolerances,
    as_assignment,
    cloud_indicator,
    cloud_indicator_constraints_satisfied,
    deadline_from_tmin,
    evaluate_assignment,
    load_system_params,
    load_tolerances,
    reference_values,
)
from src.workload import Workload, generate_workload, load_workload_params

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


@pytest.fixture(scope="module")
def params() -> SystemParams:
    return load_system_params(CONFIG_PATH)


@pytest.fixture(scope="module")
def tol() -> Tolerances:
    return load_tolerances(CONFIG_PATH)


@pytest.fixture()
def hand_workload() -> Workload:
    """3 tasks with hand-calculable numbers."""
    return Workload(
        L_edge_s=np.array([0.1, 0.2, 0.3]),
        d_bits=np.array([1e6, 2e6, 3e6]),
        m_MiB=np.array([100.0, 200.0, 300.0]),
        seed=0,
    )


# ------------------------------------------------------------------ config / units
def test_config_unit_conversion(params):
    assert params.bandwidth_bps == pytest.approx(50e6)   # 50 Mbps -> bit/s
    assert params.rtt_s == pytest.approx(0.020)          # 20 ms -> s
    assert params.edge_memory_MiB == pytest.approx(6144.0)
    assert params.rho_C == 4.0
    assert params.alpha + params.beta == pytest.approx(1.0)


def test_with_alpha_sets_beta(params):
    p = params.with_alpha(0.2)
    assert p.alpha == pytest.approx(0.2) and p.beta == pytest.approx(0.8)


@pytest.mark.parametrize(
    "changes",
    [
        {"rho_C": 0.0},
        {"bandwidth_bps": -1.0},
        {"rtt_s": -0.1},
        {"P0_W": 0.0},
        {"edge_memory_MiB": 0.0},
        {"kappa": 0.0},
        {"alpha": 0.7, "beta": 0.7},
        {"alpha": -0.1, "beta": 1.1},
        {"alpha": float("nan")},
    ],
)
def test_invalid_params_rejected(params, changes):
    with pytest.raises(ValueError):
        params.with_updates(**changes)


# ------------------------------------------------------------ hand calculations
def test_hand_calculation_mixed_assignment(hand_workload, params):
    # x = [1, 0, 0]: T_E=0.1, T_tx=5e6/50e6=0.1, T_comm=0.12, T_C=0.5/4=0.125
    m = evaluate_assignment(hand_workload, params, [1, 0, 0])
    assert m.y == 1
    assert m.T_E_s == pytest.approx(0.1)
    assert m.T_tx_s == pytest.approx(0.1)
    assert m.T_comm_s == pytest.approx(0.12)
    assert m.T_C_s == pytest.approx(0.125)
    assert m.T_s == pytest.approx(0.245)
    assert m.E_J == pytest.approx(5 * 0.245 + 5 * 0.1 + 1 * 0.1)  # 1.825
    assert m.T_ref_s == pytest.approx(0.6)
    assert m.E_ref_J == pytest.approx(6.0)
    assert m.J == pytest.approx(0.5 * 0.245 / 0.6 + 0.5 * 1.825 / 6.0)  # 0.35625
    assert m.J == pytest.approx(0.35625)


def test_hand_calculation_edge_branch_dominates(hand_workload, params):
    # x = [1, 1, 0]: T_E=0.3 > cloud branch 0.08+0.075=0.155 -> T = T_E
    m = evaluate_assignment(hand_workload, params, [1, 1, 0])
    assert m.T_s == pytest.approx(0.3)
    assert m.T_s == pytest.approx(m.T_E_s)
    assert m.E_J == pytest.approx(5 * 0.3 + 5 * 0.3 + 1 * 0.06)  # 3.06
    assert m.J == pytest.approx(0.5 * 0.5 + 0.5 * 3.06 / 6.0)    # 0.505


def test_hand_calculation_all_cloud(hand_workload, params):
    m = evaluate_assignment(hand_workload, params, [0, 0, 0])
    assert m.y == 1 and m.T_E_s == 0.0
    assert m.T_s == pytest.approx(0.12 + 0.02 + 0.15)            # 0.29
    assert m.E_J == pytest.approx(5 * 0.29 + 1 * 0.12)           # 1.57
    assert m.J == pytest.approx(0.3725)


# -------------------------------------------------------------- required properties
def test_all_edge_reference_normalization(params):
    wp = load_workload_params(CONFIG_PATH)
    for seed in range(5):
        w = generate_workload(10, 2026 + seed, wp)
        m = evaluate_assignment(w, params, np.ones(10, dtype=int))
        T_ref, E_ref = reference_values(w, params)
        assert m.y == 0
        assert m.T_s == pytest.approx(T_ref)
        assert m.E_J == pytest.approx(E_ref)
        assert m.J == pytest.approx(1.0)
        assert m.T_tx_s == 0.0 and m.T_comm_s == 0.0 and m.T_C_s == 0.0


def test_all_edge_j_is_one_even_if_memory_violated(params):
    wp = load_workload_params(CONFIG_PATH)
    w = generate_workload(30, 2026, wp)     # sum m ~ 13 GiB > 6 GiB
    m = evaluate_assignment(w, params, np.ones(30, dtype=int), d_max_s=None)
    assert m.J == pytest.approx(1.0)
    assert m.memory_ok is False and m.feasible is False


def test_all_cloud_has_y_one_and_zero_edge_memory(params):
    wp = load_workload_params(CONFIG_PATH)
    w = generate_workload(10, 2026, wp)
    m = evaluate_assignment(w, params, np.zeros(10, dtype=int))
    assert m.y == 1
    assert m.edge_memory_used_MiB == 0.0
    assert m.memory_ok is True
    assert m.edge_ratio_pct == 0.0 and m.n_cloud == 10


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5])
def test_cloud_indicator_constraints_define_y_uniquely(n):
    for x in itertools.product([0, 1], repeat=n):
        valid_y = [y for y in (0, 1) if cloud_indicator_constraints_satisfied(x, y)]
        assert valid_y == [cloud_indicator(x)]
        assert cloud_indicator(x) == (1 if 0 in x else 0)


def test_random_assignments_match_independent_loops(params):
    """Cross-check against plain Python loops written from the equations."""
    wp = load_workload_params(CONFIG_PATH)
    rng = np.random.default_rng(123)
    for seed in range(10):
        w = generate_workload(12, 500 + seed, wp)
        x = rng.integers(0, 2, size=12)
        T_E = T_tx_num = T_C = mem = 0.0
        for i in range(12):
            if x[i] == 1:
                T_E += w.L_edge_s[i]
                mem += w.m_MiB[i]
            else:
                T_tx_num += w.d_bits[i]
                T_C += w.L_edge_s[i] / params.rho_C
        y = 1 if (x == 0).any() else 0
        T_tx = T_tx_num / params.bandwidth_bps
        T = max(T_E, T_tx + params.rtt_s * y + T_C)
        E = params.P0_W * T + params.delta_PE_W * T_E + params.P_tx_W * T_tx
        T_ref = w.L_edge_s.sum()
        E_ref = (params.P0_W + params.delta_PE_W) * T_ref
        J = params.alpha * T / T_ref + params.beta * E / E_ref

        m = evaluate_assignment(w, params, x)
        assert m.T_s == pytest.approx(T, rel=1e-12)
        assert m.E_J == pytest.approx(E, rel=1e-12)
        assert m.J == pytest.approx(J, rel=1e-12)
        assert m.edge_memory_used_MiB == pytest.approx(mem, rel=1e-12)
        assert m.E_J == pytest.approx(m.E_base_J + m.E_edge_J + m.E_tx_J)
        assert m.J == pytest.approx(
            params.alpha * m.T_s / m.T_ref_s + params.beta * m.E_J / m.E_ref_J
        )


def test_rtt_incurred_once_not_per_task(hand_workload, params):
    one = evaluate_assignment(hand_workload, params, [1, 1, 0])
    two = evaluate_assignment(hand_workload, params, [1, 0, 0])
    assert one.T_comm_s - one.T_tx_s == pytest.approx(params.rtt_s)
    assert two.T_comm_s - two.T_tx_s == pytest.approx(params.rtt_s)


# ------------------------------------------------------------ weights and kappa
@pytest.mark.parametrize("alpha", [0.0, 1.0])
def test_extreme_weights(hand_workload, params, alpha):
    p = params.with_alpha(alpha)
    m = evaluate_assignment(hand_workload, p, [1, 0, 0])
    if alpha == 1.0:
        assert m.J == pytest.approx(m.T_s / m.T_ref_s)
    else:
        assert m.J == pytest.approx(m.E_J / m.E_ref_J)


def test_deadline_from_tmin_kappa_one_includes_eps():
    d = deadline_from_tmin(0.5, 1.0, 1e-6)
    assert d == pytest.approx(0.5 * (1.0 + 1e-6))
    assert d > 0.5                       # kappa = 1 stays feasible for T_min itself
    assert deadline_from_tmin(0.5, 1.2, 0.0) == pytest.approx(0.6)


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
def test_deadline_rejects_invalid_tmin(bad):
    with pytest.raises(ValueError):
        deadline_from_tmin(bad, 1.2, 1e-6)


# --------------------------------------------------------- feasibility reporting
def test_memory_constraint_reported(hand_workload, params):
    p = params.with_updates(edge_memory_MiB=250.0)
    assert evaluate_assignment(hand_workload, p, [1, 1, 0]).memory_ok is False   # 300 > 250
    assert evaluate_assignment(hand_workload, p, [1, 0, 0]).memory_ok is True    # 100 <= 250


def test_memory_equal_to_budget_is_feasible(hand_workload, params):
    p = params.with_updates(edge_memory_MiB=300.0)
    assert evaluate_assignment(hand_workload, p, [1, 1, 0]).memory_ok is True


def test_deadline_constraint_reported(hand_workload, params, tol):
    # T([1,0,0]) = 0.245
    assert evaluate_assignment(hand_workload, params, [1, 0, 0], d_max_s=0.25, tol=tol).deadline_ok is True
    assert evaluate_assignment(hand_workload, params, [1, 0, 0], d_max_s=0.20, tol=tol).deadline_ok is False
    # exactly at the limit counts as feasible
    assert evaluate_assignment(hand_workload, params, [1, 0, 0], d_max_s=0.245, tol=tol).deadline_ok is True


def test_feasible_requires_both(hand_workload, params, tol):
    p = params.with_updates(edge_memory_MiB=250.0)
    m = evaluate_assignment(hand_workload, p, [1, 1, 0], d_max_s=10.0, tol=tol)
    assert m.deadline_ok is True and m.memory_ok is False and m.feasible is False


# ------------------------------------------------------------------ input checks
@pytest.mark.parametrize("bad_x", [[1, 0], [1, 0, 2], [1, 0, 0.5], [1, 0, float("nan")], "abc", [[1, 0, 0]]])
def test_invalid_assignment_rejected(hand_workload, params, bad_x):
    with pytest.raises(ValueError):
        evaluate_assignment(hand_workload, params, bad_x)


def test_assignment_accepts_bool_and_float(hand_workload, params):
    a = evaluate_assignment(hand_workload, params, [True, False, False])
    b = evaluate_assignment(hand_workload, params, [1.0, 0.0, 0.0])
    assert a.J == pytest.approx(b.J)


def test_as_assignment_returns_float_array():
    arr = as_assignment([1, 0, 1], 3)
    assert arr.dtype == float and arr.tolist() == [1.0, 0.0, 1.0]
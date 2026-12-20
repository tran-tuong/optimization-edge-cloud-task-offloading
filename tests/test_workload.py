"""Unit tests for src/workload.py."""
from pathlib import Path

import numpy as np
import pytest

from src.workload import (
    LognormalSpec,
    Workload,
    WorkloadParams,
    generate_workload,
    load_workload_params,
)

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


@pytest.fixture(scope="module")
def params() -> WorkloadParams:
    return load_workload_params(CONFIG_PATH)


@pytest.mark.parametrize("n_tasks", [1, 5, 10, 20, 30])
@pytest.mark.parametrize("seed", [0, 1, 2026])
def test_generated_tasks_valid_and_positive(params, n_tasks, seed):
    w = generate_workload(n_tasks, seed, params)
    assert w.n_tasks == n_tasks
    for arr in (w.L_edge_s, w.d_bits, w.m_MiB):
        assert arr.shape == (n_tasks,)
        assert np.all(np.isfinite(arr))
        assert np.all(arr > 0)


def test_values_within_configured_bounds(params):
    w = generate_workload(30, 2026, params)
    for arr, spec in (
        (w.L_edge_s, params.latency_edge_s),
        (w.d_bits, params.data_bits),
        (w.m_MiB, params.memory_MiB),
    ):
        assert arr.min() >= spec.lower
        assert arr.max() <= spec.upper


def test_units_data_is_in_bits(params):
    # config lower bound is 0.25 Mbit -> 250000 bits
    assert params.data_bits.lower == pytest.approx(250_000.0)
    assert params.data_bits.upper == pytest.approx(12_580_000.0)


def test_same_seed_is_reproducible(params):
    a = generate_workload(20, 7, params)
    b = generate_workload(20, 7, params)
    np.testing.assert_array_equal(a.L_edge_s, b.L_edge_s)
    np.testing.assert_array_equal(a.d_bits, b.d_bits)
    np.testing.assert_array_equal(a.m_MiB, b.m_MiB)


def test_different_seeds_differ(params):
    a = generate_workload(20, 7, params)
    b = generate_workload(20, 8, params)
    assert not np.array_equal(a.L_edge_s, b.L_edge_s)


def test_instances_are_nested_across_n(params):
    small = generate_workload(5, 2026, params)
    large = generate_workload(10, 2026, params)
    np.testing.assert_array_equal(small.L_edge_s, large.L_edge_s[:5])
    np.testing.assert_array_equal(small.d_bits, large.d_bits[:5])
    np.testing.assert_array_equal(small.m_MiB, large.m_MiB[:5])


def test_tasks_are_heterogeneous(params):
    w = generate_workload(30, 2026, params)
    for arr in (w.L_edge_s, w.d_bits, w.m_MiB):
        assert np.std(arr) > 0
        assert len(np.unique(arr)) > 1


@pytest.mark.parametrize("bad_n", [0, -3, 2.5, "5", True, None])
def test_invalid_n_tasks_rejected(params, bad_n):
    with pytest.raises(ValueError):
        generate_workload(bad_n, 0, params)


@pytest.mark.parametrize("bad_seed", [-1, 1.5, "a", None])
def test_invalid_seed_rejected(params, bad_seed):
    with pytest.raises(ValueError):
        generate_workload(5, bad_seed, params)


def test_validate_rejects_nonpositive_values():
    w = Workload(
        L_edge_s=np.array([0.1, -0.2]),
        d_bits=np.array([1e6, 1e6]),
        m_MiB=np.array([100.0, 100.0]),
        seed=0,
    )
    with pytest.raises(ValueError):
        w.validate()


def test_validate_rejects_nan_and_shape_mismatch():
    nan_w = Workload(np.array([0.1, np.nan]), np.array([1e6, 1e6]), np.array([1.0, 1.0]), 0)
    with pytest.raises(ValueError):
        nan_w.validate()
    bad_shape = Workload(np.array([0.1, 0.2]), np.array([1e6]), np.array([1.0, 1.0]), 0)
    with pytest.raises(ValueError):
        bad_shape.validate()


@pytest.mark.parametrize(
    "spec",
    [
        LognormalSpec(median=-1, sigma=0.5, lower=0.1, upper=1),
        LognormalSpec(median=0.5, sigma=-0.1, lower=0.1, upper=1),
        LognormalSpec(median=0.5, sigma=0.5, lower=1, upper=0.1),
        LognormalSpec(median=5.0, sigma=0.5, lower=0.1, upper=1),
        LognormalSpec(median=0.5, sigma=float("nan"), lower=0.1, upper=1),
    ],
)
def test_invalid_spec_rejected(spec):
    with pytest.raises(ValueError):
        spec.validate("test")


def test_missing_config_key_raises():
    with pytest.raises(ValueError):
        WorkloadParams.from_config({"workload": {"latency_edge_s": {"median": 0.1}}})
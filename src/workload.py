"""Workload generation for the Edge-Cloud task offloading simulation.

Each task i is described by theta_i = (L_i^E, d_i, m_i) with units:
    L_i^E : Edge execution latency   [s]
    d_i   : input data size          [bits]
    m_i   : Edge memory requirement  [MiB]

All values here are GENERATED workload parameters (simulation assumptions).
They are NOT measurements of a real Jetson Orin Nano Super or SmolVLA.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import yaml

BITS_PER_MBIT: float = 1.0e6  # 1 Mbit = 1e6 bits (decimal, consistent with Mbps)


@dataclass(frozen=True)
class LognormalSpec:
    """value = clip(median * exp(sigma * Z), lower, upper), Z ~ N(0, 1)."""

    median: float
    sigma: float
    lower: float
    upper: float

    def validate(self, name: str) -> None:
        """Raise ValueError if the specification is invalid."""
        for field_name in ("median", "sigma", "lower", "upper"):
            value = getattr(self, field_name)
            if not math.isfinite(value):
                raise ValueError(f"{name}.{field_name} must be finite, got {value}")
        if self.median <= 0:
            raise ValueError(f"{name}.median must be > 0, got {self.median}")
        if self.sigma < 0:
            raise ValueError(f"{name}.sigma must be >= 0, got {self.sigma}")
        if not (0 < self.lower < self.upper):
            raise ValueError(
                f"{name}: need 0 < lower < upper, got lower={self.lower}, upper={self.upper}"
            )
        if not (self.lower <= self.median <= self.upper):
            raise ValueError(
                f"{name}: median {self.median} must lie within [{self.lower}, {self.upper}]"
            )


@dataclass(frozen=True)
class WorkloadParams:
    """Distribution specifications in INTERNAL units (s, bits, MiB)."""

    latency_edge_s: LognormalSpec
    data_bits: LognormalSpec
    memory_MiB: LognormalSpec

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> "WorkloadParams":
        """Build from the parsed YAML config (full dict containing 'workload')."""
        try:
            wl = cfg["workload"]
            latency = _spec_from_dict("workload.latency_edge_s", wl["latency_edge_s"], 1.0)
            data = _spec_from_dict("workload.data_Mbit", wl["data_Mbit"], BITS_PER_MBIT)
            memory = _spec_from_dict("workload.memory_MiB", wl["memory_MiB"], 1.0)
        except KeyError as exc:
            raise ValueError(f"Missing workload configuration key: {exc}") from exc
        return cls(latency_edge_s=latency, data_bits=data, memory_MiB=memory)


def _spec_from_dict(name: str, d: Mapping[str, Any], scale: float) -> LognormalSpec:
    """Create a validated LognormalSpec; `scale` converts config units to internal units."""
    try:
        spec = LognormalSpec(
            median=float(d["median"]) * scale,
            sigma=float(d["sigma"]),
            lower=float(d["lower"]) * scale,
            upper=float(d["upper"]) * scale,
        )
    except KeyError as exc:
        raise ValueError(f"{name}: missing key {exc}") from exc
    spec.validate(name)
    return spec


@dataclass(frozen=True)
class Workload:
    """One generated task instance (arrays have length N)."""

    L_edge_s: np.ndarray
    d_bits: np.ndarray
    m_MiB: np.ndarray
    seed: int

    @property
    def n_tasks(self) -> int:
        return int(self.L_edge_s.shape[0])

    def validate(self) -> None:
        """Raise ValueError unless all parameters are finite, positive, and consistent."""
        arrays = {"L_edge_s": self.L_edge_s, "d_bits": self.d_bits, "m_MiB": self.m_MiB}
        n = self.L_edge_s.shape[0]
        if n < 1:
            raise ValueError("Workload must contain at least one task")
        for name, arr in arrays.items():
            if arr.ndim != 1 or arr.shape[0] != n:
                raise ValueError(f"{name} must be 1-D with length {n}, got shape {arr.shape}")
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"{name} contains non-finite values")
            if not np.all(arr > 0):
                raise ValueError(f"{name} must be strictly positive")

    def to_dataframe(self) -> pd.DataFrame:
        """Tabular view for inspection (task index starts at 1, as in the proposal)."""
        return pd.DataFrame(
            {
                "task": np.arange(1, self.n_tasks + 1),
                "L_edge_s": self.L_edge_s,
                "d_Mbit": self.d_bits / BITS_PER_MBIT,
                "m_MiB": self.m_MiB,
            }
        )

    def summary(self) -> dict[str, float]:
        """Aggregate statistics (no system-model calculations)."""
        return {
            "N": self.n_tasks,
            "seed": self.seed,
            "sum_L_edge_s": float(self.L_edge_s.sum()),
            "mean_L_edge_s": float(self.L_edge_s.mean()),
            "sum_d_Mbit": float(self.d_bits.sum() / BITS_PER_MBIT),
            "mean_d_Mbit": float(self.d_bits.mean() / BITS_PER_MBIT),
            "sum_m_MiB": float(self.m_MiB.sum()),
            "mean_m_MiB": float(self.m_MiB.mean()),
        }


def load_workload_params(config_path: str | Path) -> WorkloadParams:
    """Load WorkloadParams from a YAML file."""
    with open(config_path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    return WorkloadParams.from_config(cfg)


def _draw(z_col: np.ndarray, spec: LognormalSpec) -> np.ndarray:
    return np.clip(spec.median * np.exp(spec.sigma * z_col), spec.lower, spec.upper)


def generate_workload(n_tasks: int, seed: int, params: WorkloadParams) -> Workload:
    """Generate a reproducible heterogeneous workload.

    A (N, 3) matrix of standard normals is drawn row by row, so for the same
    seed the first n tasks of a larger instance equal the smaller instance
    (nested instances across N).
    """
    if isinstance(n_tasks, bool) or not isinstance(n_tasks, (int, np.integer)) or n_tasks < 1:
        raise ValueError(f"n_tasks must be a positive integer, got {n_tasks!r}")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}")

    rng = np.random.default_rng(int(seed))
    z = rng.standard_normal((int(n_tasks), 3))

    workload = Workload(
        L_edge_s=_draw(z[:, 0], params.latency_edge_s),
        d_bits=_draw(z[:, 1], params.data_bits),
        m_MiB=_draw(z[:, 2], params.memory_MiB),
        seed=int(seed),
    )
    workload.validate()
    return workload
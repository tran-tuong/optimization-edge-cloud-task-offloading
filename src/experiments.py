"""Experiments 1-4 of the proposal (Section V, Experimental Scenarios).

Every experiment is a list of SystemParams settings evaluated on the same set of
generated workload instances (seed = base_seed + k). For each (instance, setting):

    MILP pipeline (latency-only -> D_max -> weighted MILP)
    All-Edge, All-Cloud, Greedy      (same D_max as the MILP)
    Exhaustive Search                (only for N in exhaustive_N_values)

No physical equation is implemented here; everything is delegated to
src.system_model / src.optimization / src.baselines / src.exhaustive_search, and
all records are built by src.evaluation.

Outputs per experiment name <exp> in results/data/:
    <exp>_raw.csv, <exp>_agg.csv, <exp>_agg_feasible.csv, <exp>_config.yaml
    (+ <exp>_validation.txt only if consistency problems were found)
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import importlib.metadata as importlib_metadata
import logging
import platform
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd
import yaml

from src.baselines import all_cloud, all_edge, greedy
from src.evaluation import (
    DEFAULT_AGG_METRICS,
    add_greedy_gap,
    aggregate,
    record_from_baseline,
    record_from_exhaustive,
    record_from_milp,
    records_to_dataframe,
    validate_records,
)
from src.exhaustive_search import exhaustive_search
from src.optimization import SolverConfig, solve_pipeline
from src.system_model import SystemParams, Tolerances
from src.workload import Workload, WorkloadParams, generate_workload

logger = logging.getLogger(__name__)

VALID_MODES: tuple[str, ...] = ("dev", "main")
SEED_STRIDE_NO_CRN: int = 10_000     # seed offset per setting when common_random_numbers=false
BITS_PER_MBIT: float = 1.0e6

# Experiment groups selectable from the command line / main.py
EXPERIMENT_GROUPS: dict[str, tuple[str, ...]] = {
    "exp1": ("exp1_baseline",),
    "exp2": ("exp2_tradeoff",),
    "exp3": ("exp3_network", "exp3_rho_C"),
    "exp4": ("exp4_deadline",),
}
EXPERIMENT_GROUPS["all"] = tuple(n for g in ("exp1", "exp2", "exp3", "exp4") for n in EXPERIMENT_GROUPS[g])

AGG_METRICS: tuple[str, ...] = tuple(DEFAULT_AGG_METRICS) + (
    "T_E_s", "T_tx_s", "T_C_s", "T_cloud_branch_s", "d_max_s", "T_min_s",
)
SUMMARY_COLUMNS: tuple[str, ...] = (
    "feasibility_rate_pct", "J_mean", "J_std", "T_s_mean", "E_J_mean",
    "edge_ratio_pct_mean", "greedy_gap_pct_mean", "runtime_s_mean",
)


# ------------------------------------------------------------------------ context
@dataclass(frozen=True)
class ExperimentContext:
    """Everything shared by all experiments (built once from the YAML config)."""

    base_params: SystemParams
    tol: Tolerances
    solver_cfg: SolverConfig
    workload_params: WorkloadParams
    tie_break: str
    max_tasks: int
    base_seed: int
    common_random_numbers: bool


@dataclass(frozen=True)
class ExperimentSpec:
    """One experiment: workload sizes, settings to sweep, and aggregation keys."""

    name: str
    n_values: tuple[int, ...]
    settings: tuple[SystemParams, ...]
    exhaustive_n_values: tuple[int, ...]
    group_cols: tuple[str, ...]


@dataclass(frozen=True)
class ExperimentOutput:
    """Result tables and file paths of one experiment."""

    name: str
    raw: pd.DataFrame
    agg: pd.DataFrame
    agg_feasible: pd.DataFrame
    problems: tuple[str, ...]
    paths: dict[str, Path]


def build_context(cfg: Mapping[str, Any]) -> ExperimentContext:
    """Build the shared context from the parsed YAML config."""
    try:
        repro = cfg["reproducibility"]
        return ExperimentContext(
            base_params=SystemParams.from_config(cfg),
            tol=Tolerances.from_config(cfg),
            solver_cfg=SolverConfig.from_config(cfg),
            workload_params=WorkloadParams.from_config(cfg),
            tie_break=str(cfg["baselines"]["greedy"]["tie_break"]),
            max_tasks=int(cfg["exhaustive_search"]["max_tasks"]),
            base_seed=int(repro["base_seed"]),
            common_random_numbers=bool(repro["common_random_numbers"]),
        )
    except KeyError as exc:
        raise ValueError(f"Missing configuration key: {exc}") from exc


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Parse the YAML configuration file."""
    with open(config_path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def resolve_instances(
    cfg: Mapping[str, Any], mode: str | None, n_instances: int | None
) -> tuple[str, int]:
    """Resolve (mode, number of instances); an explicit n_instances overrides the mode."""
    repro = cfg["reproducibility"]
    mode = str(mode if mode is not None else repro["mode"])
    if mode not in VALID_MODES:
        raise ValueError(f"mode must be one of {VALID_MODES}, got {mode!r}")
    n = int(repro[f"num_instances_{mode}"]) if n_instances is None else n_instances
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(f"n_instances must be an integer >= 1, got {n!r}")
    return mode, n


# ---------------------------------------------------------------------- build specs
def build_specs(
    cfg: Mapping[str, Any],
    ctx: ExperimentContext,
    n_values_override: Sequence[int] | None = None,
) -> dict[str, ExperimentSpec]:
    """Translate the 'experiments' section of the config into ExperimentSpec objects."""
    base = ctx.base_params
    try:
        ex = cfg["experiments"]
        e1 = ex["exp1_baseline_comparison"]
        e2 = ex["exp2_latency_energy_tradeoff"]
        e3 = ex["exp3_network_sensitivity"]
        e4 = ex["exp4_deadline_sensitivity"]
        exh_default = tuple(int(n) for n in e1["exhaustive_N_values"])

        def n_values(e: Mapping[str, Any]) -> tuple[int, ...]:
            if n_values_override is not None:
                vals = tuple(int(n) for n in n_values_override)
            else:
                vals = tuple(int(n) for n in e["N_values"])
            if not vals or any(n < 1 for n in vals):
                raise ValueError(f"N values must be positive integers, got {vals}")
            return vals

        def exh(e: Mapping[str, Any]) -> tuple[int, ...]:
            vals = tuple(int(n) for n in e.get("exhaustive_N_values", exh_default))
            if any(n > ctx.max_tasks for n in vals):
                raise ValueError(
                    f"exhaustive_N_values {vals} exceed exhaustive_search.max_tasks={ctx.max_tasks}"
                )
            return vals

        if str(e3.get("grid", "full")) != "full":
            raise ValueError("Only exp3 grid: full is supported")

        specs: dict[str, ExperimentSpec] = {
            "exp1_baseline": ExperimentSpec(
                "exp1_baseline", n_values(e1), (base,), exh(e1), ("N", "method")
            ),
            "exp2_tradeoff": ExperimentSpec(
                "exp2_tradeoff", n_values(e2),
                tuple(base.with_alpha(float(a)) for a in e2["alpha_values"]),
                exh(e2), ("N", "alpha", "method"),
            ),
            "exp3_network": ExperimentSpec(
                "exp3_network", n_values(e3),
                tuple(
                    base.with_updates(bandwidth_bps=float(r) * BITS_PER_MBIT, rtt_s=float(t) / 1.0e3)
                    for r in e3["bandwidth_Mbps_values"]
                    for t in e3["rtt_ms_values"]
                ),
                exh(e3), ("N", "bandwidth_Mbps", "rtt_ms", "method"),
            ),
            "exp3_rho_C": ExperimentSpec(
                "exp3_rho_C", n_values(e3),
                tuple(base.with_updates(rho_C=float(r)) for r in e3["rho_C_values"]),
                exh(e3), ("N", "rho_C", "method"),
            ),
            "exp4_deadline": ExperimentSpec(
                "exp4_deadline", n_values(e4),
                tuple(base.with_updates(kappa=float(k)) for k in e4["kappa_values"]),
                exh(e4), ("N", "kappa", "method"),
            ),
        }
    except KeyError as exc:
        raise ValueError(f"Missing experiments configuration key: {exc}") from exc
    return specs


# ------------------------------------------------------------------ one setting
def run_setting(
    w: Workload,
    p: SystemParams,
    ctx: ExperimentContext,
    run_exhaustive: bool,
    context: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Run all methods on one (instance, setting); return one record per method.

    D_max comes from the MILP pipeline (T_min of the latency-only MILP). If that
    pipeline fails, baselines cannot be given a deadline: only the failed MILP
    record is returned and validate_records will flag it.
    """
    pr = solve_pipeline(w, p, ctx.solver_cfg, ctx.tol)
    records = [record_from_milp(pr, w, p, context)]

    d_max = pr.d_max_s
    if d_max is None:
        logger.error("MILP pipeline failed for N=%d seed=%d; baselines skipped", w.n_tasks, w.seed)
        return records
    t_min = float(pr.latency_only.T_min_s) if pr.latency_only.ok else float("nan")

    for fn in (all_edge, all_cloud):
        res = fn(w, p, d_max, ctx.tol)
        records.append(record_from_baseline(res, w, p, d_max, t_min, context))
    res = greedy(w, p, d_max, ctx.tol, tie_break=ctx.tie_break)
    records.append(record_from_baseline(res, w, p, d_max, t_min, context))

    if run_exhaustive:
        ex = exhaustive_search(w, p, ctx.tol, max_tasks=ctx.max_tasks)
        records.append(record_from_exhaustive(ex, w, p, context))
    return records


def collect_records(
    spec: ExperimentSpec, ctx: ExperimentContext, n_instances: int
) -> pd.DataFrame:
    """Run the whole experiment and return the raw result table (with Greedy gap)."""
    records: list[dict[str, Any]] = []
    context_base = {"experiment": spec.name}
    start = time.perf_counter()
    for n_tasks in spec.n_values:
        run_exh = n_tasks in spec.exhaustive_n_values
        for k in range(n_instances):
            seed = ctx.base_seed + k
            w_shared = (
                generate_workload(n_tasks, seed, ctx.workload_params)
                if ctx.common_random_numbers else None
            )
            for si, p in enumerate(spec.settings):
                if w_shared is not None:
                    w = w_shared
                else:
                    w = generate_workload(
                        n_tasks, seed + SEED_STRIDE_NO_CRN * si, ctx.workload_params
                    )
                records.extend(
                    run_setting(w, p, ctx, run_exh, {**context_base, "instance": k})
                )
            logger.info("%s: N=%d instance %d/%d done", spec.name, n_tasks, k + 1, n_instances)
    logger.info("%s: %d records in %.1f s", spec.name, len(records), time.perf_counter() - start)
    return add_greedy_gap(records_to_dataframe(records))


# ------------------------------------------------------------------------- outputs
def _package_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for pkg in ("numpy", "pandas", "scipy", "cvxpy", "highspy", "PyYAML"):
        try:
            versions[pkg] = importlib_metadata.version(pkg)
        except importlib_metadata.PackageNotFoundError:
            versions[pkg] = "n/a"
    return versions


def _config_snapshot(
    spec: ExperimentSpec,
    cfg: Mapping[str, Any],
    ctx: ExperimentContext,
    mode: str,
    n_instances: int,
) -> dict[str, Any]:
    return {
        "experiment": spec.name,
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "mode": mode,
        "n_instances": n_instances,
        "seeds": [ctx.base_seed + k for k in range(n_instances)],
        "common_random_numbers": ctx.common_random_numbers,
        "N_values": list(spec.n_values),
        "exhaustive_N_values": list(spec.exhaustive_n_values),
        "group_cols": list(spec.group_cols),
        "settings_internal_units": [
            {k: float(v) for k, v in dataclasses.asdict(p).items()} for p in spec.settings
        ],
        "python": platform.python_version(),
        "packages": _package_versions(),
        "config": dict(cfg),
    }


def format_summary(spec: ExperimentSpec, agg: pd.DataFrame) -> str:
    """Concise text table of the aggregated results."""
    cols = list(spec.group_cols) + [c for c in SUMMARY_COLUMNS if c in agg.columns]
    return agg[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}")


def run_spec(
    spec: ExperimentSpec,
    cfg: Mapping[str, Any],
    ctx: ExperimentContext,
    mode: str,
    n_instances: int,
    out_dir: Path,
    strict: bool = True,
) -> ExperimentOutput:
    """Run one experiment, save raw/aggregated CSV + config, validate, return tables."""
    raw = collect_records(spec, ctx, n_instances)
    agg = aggregate(raw, spec.group_cols, AGG_METRICS, feasible_only=False)
    agg_feasible = aggregate(raw, spec.group_cols, AGG_METRICS, feasible_only=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "raw": out_dir / f"{spec.name}_raw.csv",
        "agg": out_dir / f"{spec.name}_agg.csv",
        "agg_feasible": out_dir / f"{spec.name}_agg_feasible.csv",
        "config": out_dir / f"{spec.name}_config.yaml",
    }
    raw.to_csv(paths["raw"], index=False)
    agg.to_csv(paths["agg"], index=False)
    agg_feasible.to_csv(paths["agg_feasible"], index=False)
    with open(paths["config"], "w", encoding="utf-8") as fh:
        yaml.safe_dump(_config_snapshot(spec, cfg, ctx, mode, n_instances), fh, sort_keys=False)

    problems = tuple(validate_records(raw, objective_rel_tol=ctx.tol.objective_match_rel))
    if problems:
        paths["validation"] = out_dir / f"{spec.name}_validation.txt"
        paths["validation"].write_text("\n".join(problems) + "\n", encoding="utf-8")
        logger.error("%s: %d consistency problems, see %s", spec.name, len(problems), paths["validation"])
        if strict:
            raise RuntimeError(
                f"{spec.name}: {len(problems)} consistency problems; first: {problems[0]} "
                f"(raw data saved in {paths['raw']})"
            )
    return ExperimentOutput(spec.name, raw, agg, agg_feasible, problems, paths)


def run_experiment(
    experiment: str,
    cfg: Mapping[str, Any],
    *,
    mode: str | None = None,
    n_instances: int | None = None,
    n_values: Sequence[int] | None = None,
    out_dir: str | Path | None = None,
    strict: bool = True,
) -> dict[str, ExperimentOutput]:
    """Run 'exp1' | 'exp2' | 'exp3' | 'exp4' | 'all' and return outputs by experiment name."""
    if experiment not in EXPERIMENT_GROUPS:
        raise ValueError(f"experiment must be one of {sorted(EXPERIMENT_GROUPS)}, got {experiment!r}")
    ctx = build_context(cfg)
    mode_used, n_inst = resolve_instances(cfg, mode, n_instances)
    specs = build_specs(cfg, ctx, n_values)
    target = Path(out_dir if out_dir is not None else cfg["output"]["data_dir"])

    outputs: dict[str, ExperimentOutput] = {}
    for name in EXPERIMENT_GROUPS[experiment]:
        logger.info("Running %s (mode=%s, instances=%d)", name, mode_used, n_inst)
        outputs[name] = run_spec(specs[name], cfg, ctx, mode_used, n_inst, target, strict)
    return outputs


# ------------------------------------------------------------------------------ CLI
def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run Edge-Cloud offloading experiments")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--experiment", default="exp1", choices=sorted(EXPERIMENT_GROUPS))
    ap.add_argument("--mode", choices=VALID_MODES, default=None)
    ap.add_argument("--n-instances", type=int, default=None)
    ap.add_argument("--n-values", type=int, nargs="+", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--no-strict", action="store_true", help="do not raise on consistency problems")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point (python -m src.experiments ...)."""
    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(args.config)
    ctx = build_context(cfg)
    specs = build_specs(cfg, ctx, args.n_values)
    outputs = run_experiment(
        args.experiment, cfg, mode=args.mode, n_instances=args.n_instances,
        n_values=args.n_values, out_dir=args.out_dir, strict=not args.no_strict,
    )
    for name, out in outputs.items():
        print(f"\n=== {name} ({len(out.raw)} records, {len(out.problems)} consistency problems) ===")
        print(format_summary(specs[name], out.agg))
        for label, path in out.paths.items():
            print(f"  {label}: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
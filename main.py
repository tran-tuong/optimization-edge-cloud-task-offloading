"""Main entry point of the Edge-Cloud task offloading simulation.

Pipeline (one command):
    1. load configs/default.yaml
    2. run the selected experiment(s)      -> results/data/<exp>_{raw,agg,agg_feasible}.csv + _config.yaml
    3. generate figures from those CSVs     -> results/figures/*.png|pdf
    4. verify that every expected output exists and is non-empty
    5. write results/data/run_manifest_<experiment>.yaml (arguments, files, SHA-256)
    6. print a concise summary

Examples
    python main.py --experiment exp1 --mode dev
    python main.py --experiment all --mode main          # 30 instances, all experiments + figures
    python main.py --experiment all --figures-only       # re-draw figures from existing CSVs
    python main.py --experiment exp3 --skip-figures
Exit code: 0 on success, 1 on any error (consistency problems, missing files, ...).
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import logging
import math
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import pandas as pd
import yaml

from src.evaluation import SETTING_COLUMNS
from src.experiments import (
    EXPERIMENT_GROUPS,
    VALID_MODES,
    ExperimentOutput,
    build_context,
    build_specs,
    format_summary,
    load_config,
    resolve_instances,
    run_experiment,
)
from src.visualization import DEFAULT_FORMATS, generate_figures

logger = logging.getLogger("main")


# ------------------------------------------------------------------------ summary
def milp_vs_exhaustive(raw: pd.DataFrame) -> tuple[int, float]:
    """(number of paired settings, max |J_MILP - J_Exhaustive|); NaN if no pairs."""
    keys = [c for c in SETTING_COLUMNS if c in raw.columns]
    milp = raw[(raw["method"] == "milp") & raw["has_solution"]][keys + ["J"]]
    exh = raw[(raw["method"] == "exhaustive") & raw["has_solution"]][keys + ["J"]]
    merged = milp.merge(exh, on=keys, suffixes=("_milp", "_exh"))
    if merged.empty:
        return 0, math.nan
    return len(merged), float((merged["J_milp"] - merged["J_exh"]).abs().max())


def headline(name: str, out: ExperimentOutput) -> str:
    """One-paragraph summary of an experiment computed from its raw records."""
    raw = out.raw
    milp = raw[raw["method"] == "milp"]
    greedy = raw[raw["method"] == "greedy"]
    gaps = raw["greedy_gap_pct"].dropna() if "greedy_gap_pct" in raw.columns else pd.Series(dtype=float)
    n_pairs, max_diff = milp_vs_exhaustive(raw)
    parts = [
        f"{len(raw)} records",
        f"{len(out.problems)} consistency problems",
        f"MILP feasible {100.0 * milp['feasible'].mean():.1f}%",
        f"Greedy feasible {100.0 * greedy['feasible'].mean():.1f}%",
    ]
    if len(gaps):
        parts.append(f"Greedy gap mean {gaps.mean():.2f}% / max {gaps.max():.2f}%")
    if n_pairs:
        parts.append(f"MILP vs Exhaustive: {n_pairs} pairs, max |dJ| = {max_diff:.2e}")
    parts.append(f"MILP runtime mean {milp['runtime_s'].mean():.3f} s")
    return f"[{name}] " + " | ".join(parts)


# ------------------------------------------------------------------------ outputs
def sha256_of(path: Path) -> str:
    """SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify_files(paths: Sequence[Path]) -> list[str]:
    """Return problems: missing or empty files (empty list = all good)."""
    problems = []
    for p in paths:
        if not p.exists():
            problems.append(f"missing: {p}")
        elif p.stat().st_size == 0:
            problems.append(f"empty: {p}")
    return problems


def write_manifest(
    path: Path, args: argparse.Namespace, mode: str, n_instances: int,
    data_files: Sequence[Path], figure_files: Sequence[Path], elapsed_s: float,
) -> None:
    """Record how the outputs were produced (arguments, files, checksums)."""
    manifest: dict[str, Any] = {
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "command_line": " ".join(sys.argv),
        "experiment": args.experiment,
        "mode": mode,
        "n_instances": n_instances,
        "n_values_override": args.n_values,
        "figures_only": bool(args.figures_only),
        "elapsed_s": round(elapsed_s, 2),
        "files": {
            str(p): {"bytes": p.stat().st_size, "sha256": sha256_of(p)}
            for p in list(data_files) + list(figure_files) if p.exists()
        },
    }
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(manifest, fh, sort_keys=False)


# ------------------------------------------------------------------------------ CLI
def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Edge-Cloud task offloading: run experiments, figures and checks"
    )
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--experiment", default="all", choices=sorted(EXPERIMENT_GROUPS))
    ap.add_argument("--mode", choices=VALID_MODES, default=None,
                    help="dev (few instances) or main (30 instances); default from config")
    ap.add_argument("--n-instances", type=int, default=None, help="override the mode's instance count")
    ap.add_argument("--n-values", type=int, nargs="+", default=None, help="override task counts N")
    ap.add_argument("--out-dir", default=None, help="CSV directory (default: output.data_dir)")
    ap.add_argument("--figures-dir", default=None, help="figure directory (default: output.figures_dir)")
    ap.add_argument("--formats", nargs="+", default=list(DEFAULT_FORMATS), help="figure formats")
    ap.add_argument("--skip-figures", action="store_true", help="run experiments only")
    ap.add_argument("--figures-only", action="store_true", help="draw figures from existing CSVs")
    ap.add_argument("--no-strict", action="store_true", help="do not abort on consistency problems")
    ap.add_argument("--full-summary", action="store_true", help="print the full aggregated tables")
    ap.add_argument("--verbose", action="store_true", help="log every instance")
    args = ap.parse_args(argv)
    if args.skip_figures and args.figures_only:
        ap.error("--skip-figures and --figures-only are mutually exclusive")
    return args


def run(args: argparse.Namespace) -> int:
    """Execute the selected pipeline; raises on failure (main() converts to exit code)."""
    start = time.perf_counter()
    cfg = load_config(args.config)
    data_dir = Path(args.out_dir or cfg["output"]["data_dir"])
    fig_dir = Path(args.figures_dir or cfg["output"]["figures_dir"])
    mode, n_instances = resolve_instances(cfg, args.mode, args.n_instances)
    names = EXPERIMENT_GROUPS[args.experiment]

    base_seed = int(cfg["reproducibility"]["base_seed"])
    print(f"Experiment: {args.experiment} | mode: {mode} | instances: {n_instances} "
          f"(seeds {base_seed}-{base_seed + n_instances - 1})")
    print(f"Config: {args.config} | data: {data_dir} | figures: {fig_dir}")

    data_files: list[Path] = []
    if not args.figures_only:
        outputs = run_experiment(
            args.experiment, cfg, mode=mode, n_instances=n_instances, n_values=args.n_values,
            out_dir=data_dir, strict=not args.no_strict,
        )
        specs = (
            build_specs(cfg, build_context(cfg), args.n_values) if args.full_summary else None
        )
        print()
        for name, out in outputs.items():
            print(headline(name, out))
            if specs is not None:
                print(format_summary(specs[name], out.agg))
            data_files.extend(p for k, p in out.paths.items() if k != "validation")
    else:
        for name in names:
            data_files.extend(
                data_dir / f"{name}_{suffix}"
                for suffix in ("raw.csv", "agg.csv", "agg_feasible.csv", "config.yaml")
            )

    figure_files: list[Path] = []
    if not args.skip_figures:
        figure_files = generate_figures(data_dir, fig_dir, args.experiment, args.formats)

    problems = verify_files(data_files + figure_files)
    if problems:
        raise RuntimeError("output verification failed: " + "; ".join(problems))

    elapsed = time.perf_counter() - start
    manifest = data_dir / f"run_manifest_{args.experiment}.yaml"
    write_manifest(manifest, args, mode, n_instances, data_files, figure_files, elapsed)

    print(f"\nOutputs verified: {len(data_files)} data files, {len(figure_files)} figure files")
    print(f"Manifest: {manifest}")
    print(f"Done in {elapsed:.1f} s")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point; returns the process exit code."""
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    try:
        return run(args)
    except Exception as exc:   # report any failure explicitly, with a non-zero exit code
        logger.error("%s: %s", type(exc).__name__, exc)
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
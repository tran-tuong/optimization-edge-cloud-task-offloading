"""Publication-quality figures generated ONLY from the CSV files in results/data/.

Inputs per experiment <exp> (written by src.experiments):
    <exp>_raw.csv, <exp>_agg.csv, <exp>_agg_feasible.csv, <exp>_config.yaml

No value is typed in by hand: every plotted number is read from those files.
Before plotting, the inputs are checked (required columns, seeds match the saved
config, aggregated means reproduce from the raw rows), so stale or mixed files
are rejected instead of silently plotted.

Conventions
    * colour = method (same colour for a method in every figure),
    * line style / marker = number of tasks N (in multi-N line plots),
    * hatched bars = method is not 100 % feasible; its values are reference values
      of an assignment that violates the memory and/or deadline constraint,
    * every figure carries a footer with the fixed experiment settings.
"""
from __future__ import annotations

import argparse
import functools
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import matplotlib

matplotlib.use("Agg")  # file output only; no display needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

logger = logging.getLogger(__name__)

FIG_WIDTH_IN: float = 7.16   # IEEE double-column width
DEFAULT_FORMATS: tuple[str, ...] = ("png", "pdf")

RC: dict[str, Any] = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.alpha": 0.3,
    "grid.linewidth": 0.5,
    "lines.linewidth": 1.2,
    "lines.markersize": 4,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,   # embed TrueType fonts (IEEE-friendly)
}

METHOD_ORDER: tuple[str, ...] = ("all_edge", "all_cloud", "greedy", "milp", "exhaustive")
METHOD_LABEL: dict[str, str] = {
    "all_edge": "All-Edge",
    "all_cloud": "All-Cloud",
    "greedy": "Greedy",
    "milp": "MILP",
    "exhaustive": "Exhaustive",
}
METHOD_COLOR: dict[str, str] = {   # Okabe-Ito colour-blind-safe palette
    "all_edge": "#7F7F7F",
    "all_cloud": "#E69F00",
    "greedy": "#009E73",
    "milp": "#0072B2",
    "exhaustive": "#D55E00",
}
METHOD_MARKER: dict[str, str] = {
    "all_edge": "v", "all_cloud": "^", "greedy": "s", "milp": "o", "exhaustive": "x",
}
N_STYLE: tuple[tuple[str, str], ...] = (("-", "o"), ("--", "s"), (":", "^"), ("-.", "D"))
TAU_COLORS: tuple[str, ...] = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00")

REQUIRED_RAW_COLUMNS: tuple[str, ...] = (
    "method", "N", "seed", "has_solution", "feasible", "J", "T_s", "E_J",
    "edge_ratio_pct", "T_ref_s", "E_ref_J", "runtime_s",
)
CHECKED_MEANS: tuple[str, ...] = ("J", "T_s", "E_J", "edge_ratio_pct")


def _styled(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Run a figure builder inside the publication rc-context."""

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        with plt.rc_context(RC):
            return fn(*args, **kwargs)

    return wrapper


# ---------------------------------------------------------------------------- data
@dataclass(frozen=True)
class ExperimentData:
    """The four files of one experiment, loaded and cross-checked."""

    name: str
    raw: pd.DataFrame
    agg: pd.DataFrame
    agg_feasible: pd.DataFrame
    config: dict[str, Any]

    @property
    def group_cols(self) -> list[str]:
        return list(self.config["group_cols"])

    @property
    def n_instances(self) -> int:
        return int(self.config["n_instances"])

    @property
    def seeds(self) -> list[int]:
        return [int(s) for s in self.config["seeds"]]

    @property
    def mode(self) -> str:
        return str(self.config["mode"])

    @property
    def system(self) -> dict[str, Any]:
        return dict(self.config["config"]["system"])

    @property
    def n_values(self) -> list[int]:
        return sorted(int(n) for n in self.raw["N"].unique())


def _check_agg_matches_raw(raw: pd.DataFrame, agg: pd.DataFrame, group_cols: Sequence[str],
                           feasible_only: bool, label: str) -> None:
    """Recompute the group means from the raw rows and compare with the saved table."""
    group_cols = list(group_cols)
    sub = raw[raw["feasible"]] if feasible_only else raw[raw["has_solution"]]
    for metric in CHECKED_MEANS:
        expected = (
            sub.groupby(group_cols, dropna=False, as_index=False)[metric].mean()
            .rename(columns={metric: "_expected"})
        )
        merged = agg.merge(expected, on=group_cols, how="left")
        got = merged[f"{metric}_mean"]
        bad = got.notna() & ~np.isclose(got, merged["_expected"], rtol=1e-9, atol=1e-12)
        if bool(bad.any()):
            raise ValueError(
                f"{label}: {metric}_mean does not match the raw rows in "
                f"{int(bad.sum())} group(s); re-run src.experiments (stale or mixed files?)"
            )


def load_experiment(data_dir: str | Path, name: str) -> ExperimentData:
    """Load and validate <name>_{raw,agg,agg_feasible}.csv and <name>_config.yaml."""
    data_dir = Path(data_dir)
    paths = {
        "raw": data_dir / f"{name}_raw.csv",
        "agg": data_dir / f"{name}_agg.csv",
        "agg_feasible": data_dir / f"{name}_agg_feasible.csv",
        "config": data_dir / f"{name}_config.yaml",
    }
    for p in paths.values():
        if not p.exists():
            raise FileNotFoundError(
                f"{p} not found. Run: python -m src.experiments --experiment <exp> first."
            )
    raw = pd.read_csv(paths["raw"], dtype={"x_bits": str})
    agg = pd.read_csv(paths["agg"])
    agg_feasible = pd.read_csv(paths["agg_feasible"])
    with open(paths["config"], "r", encoding="utf-8") as fh:
        config = yaml.safe_load(fh)

    missing = [c for c in REQUIRED_RAW_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"{paths['raw']} lacks required columns: {missing}")
    if raw.empty:
        raise ValueError(f"{paths['raw']} is empty")
    for col in ("has_solution", "feasible"):
        raw[col] = raw[col].astype(bool)
    if config.get("experiment") != name:
        raise ValueError(f"{paths['config']} belongs to experiment {config.get('experiment')!r}")
    if set(int(s) for s in raw["seed"].unique()) != set(int(s) for s in config["seeds"]):
        raise ValueError(f"{name}: seeds in the raw CSV differ from the saved config")

    group_cols = list(config["group_cols"])
    _check_agg_matches_raw(raw, agg, group_cols, False, f"{name}_agg.csv")
    _check_agg_matches_raw(raw, agg_feasible, group_cols, True, f"{name}_agg_feasible.csv")
    return ExperimentData(name, raw, agg, agg_feasible, config)


# ------------------------------------------------------------------------- helpers
def _footer(data: ExperimentData, omit: Sequence[str] = ()) -> str:
    """Fixed experiment settings (swept parameters are omitted)."""
    s = data.system
    seeds = data.seeds
    parts = [f"{data.n_instances} instances (seeds {min(seeds)}-{max(seeds)})"]
    if "rho_C" not in omit:
        parts.append(rf"$\rho_C={s['rho_C']:g}$")
    if "bandwidth_Mbps" not in omit:
        parts.append(rf"$R={s['bandwidth_Mbps']:g}$ Mbps")
    if "rtt_ms" not in omit:
        parts.append(rf"$\tau={s['rtt_ms']:g}$ ms")
    if "kappa" not in omit:
        parts.append(rf"$\kappa={s['kappa']:g}$")
    if "alpha" not in omit:
        parts.append(rf"$\alpha={s['alpha']:g}$, $\beta={s['beta']:g}$")
    parts.append(rf"$M_E={s['edge_memory_budget_MiB']:g}$ MiB")
    text = "; ".join(parts)
    if data.mode == "dev":
        text += "  [development run]"
    return text


def _put_legend(fig: Figure, handles: Sequence[Any]) -> None:
    ncol = min(len(handles), 6)
    try:
        fig.legend(handles=list(handles), loc="outside upper center", ncol=ncol, frameon=False)
    except ValueError:   # matplotlib < 3.7
        fig.legend(handles=list(handles), loc="upper center", ncol=ncol, frameon=False)


def _method_handles(methods: Sequence[str], labels: dict[str, str] | None = None) -> list[Line2D]:
    labels = labels or {}
    return [
        Line2D([0], [0], color=METHOD_COLOR[m], marker=METHOD_MARKER[m],
               label=labels.get(m, METHOD_LABEL[m]))
        for m in methods
    ]


def _n_handles(n_values: Sequence[int]) -> list[Line2D]:
    return [
        Line2D([0], [0], color="black", ls=N_STYLE[i % len(N_STYLE)][0],
               marker=N_STYLE[i % len(N_STYLE)][1], label=f"$N={n}$")
        for i, n in enumerate(n_values)
    ]


def _line(ax: Any, df: pd.DataFrame, xcol: str, ycol: str, color: str, n_idx: int,
          stdcol: str | None = None, marker: str | None = None, alpha: float = 1.0) -> None:
    """Mean line with optional +/- std error bars; style encodes N."""
    d = df.sort_values(xcol)
    ls, mk = N_STYLE[n_idx % len(N_STYLE)]
    yerr = d[stdcol].fillna(0.0).to_numpy(float) if stdcol and stdcol in d.columns else None
    ax.errorbar(d[xcol], d[ycol], yerr=yerr, color=color, ls=ls, marker=marker or mk,
                capsize=1.5, elinewidth=0.6, alpha=alpha)


def _rows(df: pd.DataFrame, **eq: Any) -> pd.DataFrame:
    out = df
    for col, val in eq.items():
        out = out[out[col] == val]
    return out


def _grouped_bars(ax: Any, agg: pd.DataFrame, value: str, methods: Sequence[str],
                  n_values: Sequence[int], std: str | None = None) -> None:
    """Bars grouped by N; hatched when the method is not 100 % feasible."""
    k = len(methods)
    width = 0.8 / k
    x = np.arange(len(n_values))
    for j, m in enumerate(methods):
        sub = _rows(agg, method=m).set_index("N").reindex(list(n_values))
        vals = sub[value].to_numpy(float)
        err = sub[std].fillna(0.0).to_numpy(float) if std else None
        bars = ax.bar(x + (j - (k - 1) / 2) * width, vals, width, yerr=err,
                      color=METHOD_COLOR[m], edgecolor="black", linewidth=0.4,
                      error_kw={"elinewidth": 0.6, "capsize": 1.5})
        for bar, fr, v in zip(bars, sub["feasibility_rate_pct"].to_numpy(float), vals):
            if np.isfinite(fr) and fr < 100.0:
                bar.set_hatch("////")
            if np.isfinite(v) and v == 0.0:   # zero-height bar: mark it, it is data not a gap
                ax.annotate("0", (bar.get_x() + bar.get_width() / 2, 0.0), textcoords="offset points",
                            xytext=(0, 2), ha="center", va="bottom", fontsize=6)
    ax.set_xticks(x)
    ax.set_xticklabels([str(n) for n in n_values])
    ax.set_xlabel("Number of tasks $N$")
    ax.grid(axis="x", visible=False)


def _bar_legend_handles(methods: Sequence[str]) -> list[Any]:
    handles: list[Any] = [
        Patch(facecolor=METHOD_COLOR[m], edgecolor="black", linewidth=0.4, label=METHOD_LABEL[m])
        for m in methods
    ]
    handles.append(Patch(facecolor="white", edgecolor="black", hatch="////", linewidth=0.4,
                         label="not 100 % feasible"))
    return handles


def _methods_present(agg: pd.DataFrame) -> list[str]:
    present = set(agg["method"].unique())
    return [m for m in METHOD_ORDER if m in present]


def _set_ticks_to_values(ax: Any, values: Sequence[float], log: bool = False, base: float = 10) -> None:
    if log:
        ax.set_xscale("log", base=base)
    ax.set_xticks(list(values))
    ax.set_xticklabels([f"{v:g}" for v in values])
    ax.minorticks_off()


# ----------------------------------------------------------------------- Experiment 1
@_styled
def fig_exp1_metrics(data: ExperimentData) -> list[tuple[str, Figure]]:
    """Latency, energy and objective per method and N (mean +/- std)."""
    agg, ns = data.agg, data.n_values
    methods = _methods_present(agg)
    fig, axes = plt.subplots(1, 3, figsize=(FIG_WIDTH_IN, 3.0), layout="constrained")
    panels = [
        ("T_s", "Completion latency $T$ (s)", "(a) Latency"),
        ("E_J", "Robot-side energy $E$ (J)", "(b) Energy"),
        ("J", "Normalized objective $J$ (-)", "(c) Objective"),
    ]
    for ax, (col, ylabel, title) in zip(axes, panels):
        _grouped_bars(ax, agg, f"{col}_mean", methods, ns, f"{col}_std")
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left")
    axes[2].axhline(1.0, color="0.25", ls=":", lw=0.8)   # J = 1 normalization reference
    _put_legend(fig, _bar_legend_handles(methods))
    fig.supxlabel(_footer(data), fontsize=6.5, color="0.35")
    return [("fig_exp1_metrics", fig)]


@_styled
def fig_exp1_feasibility_runtime(data: ExperimentData) -> list[tuple[str, Figure]]:
    """Feasibility rate, Edge share, Greedy gap distribution and solver runtime."""
    agg, raw, ns = data.agg, data.raw, data.n_values
    methods = _methods_present(agg)
    fig, axes = plt.subplots(2, 2, figsize=(FIG_WIDTH_IN, 5.0), layout="constrained")

    ax = axes[0, 0]
    _grouped_bars(ax, agg, "feasibility_rate_pct", methods, ns)
    ax.set_ylabel("Instance feasibility rate FR (%)")
    ax.set_ylim(0, 108)
    ax.set_title("(a) Feasibility", loc="left")

    ax = axes[0, 1]
    _grouped_bars(ax, agg, "edge_ratio_pct_mean", methods, ns, "edge_ratio_pct_std")
    ax.set_ylabel("Tasks assigned to Edge $P_E$ (%)")
    ax.set_ylim(0, 108)
    ax.set_title("(b) Task assignment", loc="left")

    ax = axes[1, 0]
    gaps, positions, labels = [], [], []
    for i, n in enumerate(ns):
        g = raw[(raw["method"] == "greedy") & (raw["N"] == n)]["greedy_gap_pct"].dropna().to_numpy(float)
        if g.size:
            gaps.append(g)
            positions.append(i)
        labels.append(f"{n}\n($n$={g.size})")
    if gaps:
        bp = ax.boxplot(gaps, positions=positions, widths=0.5, patch_artist=True, showmeans=True,
                        medianprops={"color": "black"},
                        meanprops={"marker": "D", "markerfacecolor": "white",
                                   "markeredgecolor": "black", "markersize": 3},
                        flierprops={"markersize": 2})
        for box in bp["boxes"]:
            box.set_facecolor(METHOD_COLOR["greedy"])
            box.set_alpha(0.6)
    else:
        ax.text(0.5, 0.5, "no feasible Greedy solutions", ha="center", va="center",
                transform=ax.transAxes)
    ax.set_xticks(range(len(ns)))
    ax.set_xticklabels(labels)
    ax.set_xlim(-0.6, len(ns) - 0.4)
    ax.set_xlabel("Number of tasks $N$ ($n$ = feasible instances)")
    ax.set_ylabel("Greedy optimality gap (%)")
    ax.set_title("(c) Greedy gap to MILP (diamond = mean)", loc="left")
    ax.axhline(0.0, color="0.25", ls=":", lw=0.8)

    ax = axes[1, 1]
    run_methods = [m for m in ("greedy", "milp", "exhaustive") if m in methods]
    for m in run_methods:
        d = _rows(agg, method=m).sort_values("N")
        mean = d["runtime_s_mean"].to_numpy(float)
        std = d["runtime_s_std"].fillna(0.0).to_numpy(float)
        yerr = np.vstack([np.minimum(std, 0.9 * mean), std])   # keep lower end > 0 (log axis)
        ax.errorbar(d["N"], mean, yerr=yerr,
                    color=METHOD_COLOR[m], marker=METHOD_MARKER[m], capsize=1.5, elinewidth=0.6,
                    label=METHOD_LABEL[m] + (" (2 MILP solves)" if m == "milp" else ""))
    ax.set_yscale("log")
    _set_ticks_to_values(ax, ns)
    ax.set_xlabel("Number of tasks $N$")
    ax.set_ylabel("Wall-clock runtime per instance (s)")
    ax.set_title("(d) Computation time", loc="left")
    ax.legend(frameon=False, loc="best")

    _put_legend(fig, _bar_legend_handles(methods))
    fig.supxlabel(_footer(data), fontsize=6.5, color="0.35")
    return [("fig_exp1_feasibility_runtime", fig)]


# ----------------------------------------------------------------------- Experiment 2
@_styled
def fig_exp2_tradeoff(data: ExperimentData) -> list[tuple[str, Figure]]:
    """Effect of the latency weight alpha (beta = 1 - alpha) on the MILP allocation."""
    agg, agg_f, raw, ns = data.agg, data.agg_feasible, data.raw, data.n_values
    alphas = sorted(float(a) for a in agg["alpha"].unique())
    milp = _rows(agg_f, method="milp")
    fig, axes = plt.subplots(2, 3, figsize=(FIG_WIDTH_IN, 4.8), layout="constrained")

    for ax, (col, ylabel, title) in zip(
        (axes[0, 0], axes[0, 1], axes[0, 2]),
        (("T_s", "Completion latency $T$ (s)", "(a) MILP latency"),
         ("E_J", "Robot-side energy $E$ (J)", "(b) MILP energy"),
         ("edge_ratio_pct", "Tasks assigned to Edge $P_E$ (%)", "(c) MILP Edge share")),
    ):
        for i, n in enumerate(ns):
            _line(ax, _rows(milp, N=n), "alpha", f"{col}_mean", METHOD_COLOR["milp"], i,
                  f"{col}_std")
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left")

    ax = axes[1, 0]   # normalized Pareto view from the raw rows
    r = raw[(raw["method"] == "milp") & raw["has_solution"] & raw["feasible"]].copy()
    r["T_norm"] = r["T_s"] / r["T_ref_s"]
    r["E_norm"] = r["E_J"] / r["E_ref_J"]
    g = r.groupby(["N", "alpha"], as_index=False)[["T_norm", "E_norm"]].mean().sort_values("alpha")
    for i, n in enumerate(ns):
        d = _rows(g, N=n)
        ls, mk = N_STYLE[i % len(N_STYLE)]
        ax.plot(d["T_norm"], d["E_norm"], color=METHOD_COLOR["milp"], ls=ls, marker=mk)
        for a, tx, ey in zip(d["alpha"], d["T_norm"], d["E_norm"]):
            ax.annotate(f"{a:g}", (tx, ey), textcoords="offset points", xytext=(3, 3), fontsize=5.5)
    ax.set_xlabel(r"Mean $T/T_{\mathrm{ref}}$ (-)")
    ax.set_ylabel(r"Mean $E/E_{\mathrm{ref}}$ (-)")
    ax.set_title(r"(d) Normalized trade-off (labels: $\alpha$)", loc="left")

    ax = axes[1, 1]
    j_methods = ("all_cloud", "greedy", "milp")
    for m in j_methods:
        src = agg if m == "all_cloud" else agg_f
        for i, n in enumerate(ns):
            _line(ax, _rows(src, method=m, N=n), "alpha", "J_mean", METHOD_COLOR[m], i, "J_std",
                  alpha=0.6 if m == "all_cloud" else 1.0)
    ax.set_ylabel("Normalized objective $J$ (-)")
    ax.set_title("(e) Objective", loc="left")

    ax = axes[1, 2]
    for i, n in enumerate(ns):
        _line(ax, _rows(agg_f, method="greedy", N=n), "alpha", "greedy_gap_pct_mean",
              METHOD_COLOR["greedy"], i, "greedy_gap_pct_std")
    ax.set_ylabel("Greedy optimality gap (%)")
    ax.set_title("(f) Greedy gap (feasible runs)", loc="left")

    for ax in axes.ravel():
        if ax is not axes[1, 0]:
            _set_ticks_to_values(ax, alphas)
            ax.set_xlabel(r"Latency weight $\alpha$ ($\beta=1-\alpha$)")
    labels = {"all_cloud": "All-Cloud (reference)"}
    _put_legend(fig, _n_handles(ns) + _method_handles(j_methods, labels))
    fig.supxlabel(_footer(data, omit=("alpha",)), fontsize=6.5, color="0.35")
    return [("fig_exp2_tradeoff", fig)]


# ----------------------------------------------------------------------- Experiment 3
def _heatmap(fig: Figure, ax: Any, table: pd.DataFrame, title: str, fmt: str) -> None:
    """Annotated heatmap: columns = bandwidth R, rows = RTT tau."""
    z = table.to_numpy(float)
    im = ax.imshow(z, origin="lower", aspect="auto", cmap="viridis")
    finite = z[np.isfinite(z)]
    vmin, vmax = (finite.min(), finite.max()) if finite.size else (0.0, 1.0)
    for (i, j), v in np.ndenumerate(z):
        if np.isfinite(v):
            frac = (v - vmin) / (vmax - vmin) if vmax > vmin else 0.0
            ax.text(j, i, format(v, fmt), ha="center", va="center", fontsize=5.5,
                    color="white" if frac < 0.6 else "black")
        else:
            ax.text(j, i, "n/a", ha="center", va="center", fontsize=5.5, color="0.4")
    ax.set_xticks(range(table.shape[1]))
    ax.set_xticklabels([f"{c:g}" for c in table.columns])
    ax.set_yticks(range(table.shape[0]))
    ax.set_yticklabels([f"{r:g}" for r in table.index])
    ax.set_xlabel("Uplink bandwidth $R$ (Mbps)")
    ax.set_ylabel(r"RTT $\tau$ (ms)")
    ax.set_title(title, loc="left")
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02)


@_styled
def fig_exp3_heatmaps(data: ExperimentData) -> list[tuple[str, Figure]]:
    """R x tau heatmaps (one figure per N): communication, latency, energy, objective, share."""
    agg_f = data.agg_feasible
    spec = [
        ("milp", "T_comm_s_mean", r"(a) MILP $T_{\mathrm{comm}}$ (s)", ".3f"),
        ("milp", "T_s_mean", "(b) MILP latency $T$ (s)", ".2f"),
        ("milp", "E_J_mean", "(c) MILP energy $E$ (J)", ".1f"),
        ("milp", "J_mean", "(d) MILP objective $J$ (-)", ".3f"),
        ("milp", "edge_ratio_pct_mean", "(e) MILP Edge share $P_E$ (%)", ".0f"),
        ("greedy", "greedy_gap_pct_mean", "(f) Greedy gap (%), feasible runs", ".1f"),
    ]
    out: list[tuple[str, Figure]] = []
    for n in data.n_values:
        fig, axes = plt.subplots(2, 3, figsize=(FIG_WIDTH_IN, 4.6), layout="constrained")
        for ax, (method, col, title, fmt) in zip(axes.ravel(), spec):
            sub = _rows(agg_f, method=method, N=n)
            table = sub.pivot_table(index="rtt_ms", columns="bandwidth_Mbps", values=col,
                                    aggfunc="first", dropna=False).sort_index().sort_index(axis=1)
            _heatmap(fig, ax, table, title, fmt)
        fig.suptitle(f"Network sensitivity, $N={n}$ (mean over instances)", fontsize=8)
        fig.supxlabel(_footer(data, omit=("bandwidth_Mbps", "rtt_ms")), fontsize=6.5, color="0.35")
        out.append((f"fig_exp3_heatmaps_N{n}", fig))
    return out


@_styled
def fig_exp3_lines(data: ExperimentData) -> list[tuple[str, Figure]]:
    """MILP objective, latency and Edge share versus R, one curve per RTT (row per N)."""
    agg_f, ns = data.agg_feasible, data.n_values
    bws = sorted(float(b) for b in data.agg["bandwidth_Mbps"].unique())
    taus = sorted(float(t) for t in data.agg["rtt_ms"].unique())
    fig, axes = plt.subplots(len(ns), 3, figsize=(FIG_WIDTH_IN, 2.4 * len(ns) + 0.6),
                             layout="constrained", squeeze=False)
    cols = (("J", "Objective $J$ (-)", "Objective"),
            ("T_s", "Completion latency $T$ (s)", "Latency"),
            ("edge_ratio_pct", "Tasks assigned to Edge $P_E$ (%)", "Edge share"))
    for r, n in enumerate(ns):
        for c, (col, ylabel, title) in enumerate(cols):
            ax = axes[r, c]
            for k, tau in enumerate(taus):
                d = _rows(agg_f, method="milp", N=n, rtt_ms=tau)
                _line(ax, d, "bandwidth_Mbps", f"{col}_mean", TAU_COLORS[k % len(TAU_COLORS)], 0,
                      f"{col}_std")
            _set_ticks_to_values(ax, bws, log=True)
            ax.set_xlabel("Uplink bandwidth $R$ (Mbps)")
            ax.set_ylabel(ylabel)
            ax.set_title(f"$N={n}$: {title}", loc="left")
    handles = [Line2D([0], [0], color=TAU_COLORS[k % len(TAU_COLORS)], marker="o",
                      label=rf"$\tau={t:g}$ ms") for k, t in enumerate(taus)]
    _put_legend(fig, handles)
    fig.supxlabel(_footer(data, omit=("bandwidth_Mbps", "rtt_ms")) + "; MILP only",
                  fontsize=6.5, color="0.35")
    return [("fig_exp3_lines", fig)]


@_styled
def fig_exp3_rho_C(data: ExperimentData) -> list[tuple[str, Figure]]:
    """Cloud computing capability rho_C: objective, latency and Edge share."""
    agg, agg_f, ns = data.agg, data.agg_feasible, data.n_values
    rhos = sorted(float(v) for v in agg["rho_C"].unique())
    methods = ("all_cloud", "greedy", "milp")
    fig, axes = plt.subplots(1, 3, figsize=(FIG_WIDTH_IN, 3.0), layout="constrained")
    cols = (("J", "Objective $J$ (-)", "(a) Objective"),
            ("T_s", "Completion latency $T$ (s)", "(b) Latency"),
            ("edge_ratio_pct", "Tasks assigned to Edge $P_E$ (%)", "(c) Edge share"))
    for ax, (col, ylabel, title) in zip(axes, cols):
        for m in methods:
            src = agg if m == "all_cloud" else agg_f
            for i, n in enumerate(ns):
                _line(ax, _rows(src, method=m, N=n), "rho_C", f"{col}_mean", METHOD_COLOR[m], i,
                      f"{col}_std", alpha=0.6 if m == "all_cloud" else 1.0)
        _set_ticks_to_values(ax, rhos, log=True, base=2)
        ax.set_xlabel(r"Cloud speed ratio $\rho_C$ (-)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left")
    labels = {"all_cloud": "All-Cloud (reference)"}
    _put_legend(fig, _n_handles(ns) + _method_handles(methods, labels))
    fig.supxlabel(_footer(data, omit=("rho_C",)), fontsize=6.5, color="0.35")
    return [("fig_exp3_rho_C", fig)]


# ----------------------------------------------------------------------- Experiment 4
@_styled
def fig_exp4_deadline(data: ExperimentData) -> list[tuple[str, Figure]]:
    """Deadline factor kappa: feasibility, objective, latency and Edge share."""
    agg, agg_f, ns = data.agg, data.agg_feasible, data.n_values
    kappas = sorted(float(k) for k in agg["kappa"].unique())
    fig, axes = plt.subplots(2, 2, figsize=(FIG_WIDTH_IN, 4.8), layout="constrained")

    ax = axes[0, 0]
    feas_methods = _methods_present(agg)
    for m in feas_methods:
        for i, n in enumerate(ns):
            _line(ax, _rows(agg, method=m, N=n), "kappa", "feasibility_rate_pct",
                  METHOD_COLOR[m], i)
    ax.set_ylabel("Instance feasibility rate FR (%)")
    ax.set_ylim(-5, 105)
    ax.set_title("(a) Feasibility", loc="left")

    panels = (
        (axes[0, 1], "J", "Normalized objective $J$ (-)", "(b) Objective"),
        (axes[1, 0], "T_s", "Completion latency $T$ (s)", "(c) Latency"),
        (axes[1, 1], "edge_ratio_pct", "Tasks assigned to Edge $P_E$ (%)", "(d) Edge share"),
    )
    for ax, col, ylabel, title in panels:
        for m in ("greedy", "milp"):
            for i, n in enumerate(ns):
                _line(ax, _rows(agg_f, method=m, N=n), "kappa", f"{col}_mean", METHOD_COLOR[m], i,
                      f"{col}_std")
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left")

    for ax in axes.ravel():
        _set_ticks_to_values(ax, kappas)
        ax.set_xlabel(r"Deadline factor $\kappa$ ($D_{\max}=\kappa T_{\min}+\varepsilon$)")
    _put_legend(fig, _n_handles(ns) + _method_handles(feas_methods))
    fig.supxlabel(_footer(data, omit=("kappa",)) + "; (b)-(d): feasible runs only",
                  fontsize=6.5, color="0.35")
    return [("fig_exp4_deadline", fig)]


# ---------------------------------------------------------------------- generation
FIGURE_BUILDERS: dict[str, tuple[Callable[[ExperimentData], list[tuple[str, Figure]]], ...]] = {
    "exp1_baseline": (fig_exp1_metrics, fig_exp1_feasibility_runtime),
    "exp2_tradeoff": (fig_exp2_tradeoff,),
    "exp3_network": (fig_exp3_heatmaps, fig_exp3_lines),
    "exp3_rho_C": (fig_exp3_rho_C,),
    "exp4_deadline": (fig_exp4_deadline,),
}
EXPERIMENT_GROUPS: dict[str, tuple[str, ...]] = {
    "exp1": ("exp1_baseline",),
    "exp2": ("exp2_tradeoff",),
    "exp3": ("exp3_network", "exp3_rho_C"),
    "exp4": ("exp4_deadline",),
}
EXPERIMENT_GROUPS["all"] = tuple(n for g in ("exp1", "exp2", "exp3", "exp4") for n in EXPERIMENT_GROUPS[g])


def save_figure(fig: Figure, figures_dir: Path, stem: str, formats: Sequence[str]) -> list[Path]:
    """Save one figure in every requested format."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for fmt in formats:
        path = figures_dir / f"{stem}.{fmt}"
        fig.savefig(path, bbox_inches="tight")
        paths.append(path)
    return paths


def generate_figures(
    data_dir: str | Path,
    figures_dir: str | Path,
    experiment: str = "all",
    formats: Sequence[str] = DEFAULT_FORMATS,
) -> list[Path]:
    """Create all figures of 'exp1' | 'exp2' | 'exp3' | 'exp4' | 'all' from the saved CSVs."""
    if experiment not in EXPERIMENT_GROUPS:
        raise ValueError(f"experiment must be one of {sorted(EXPERIMENT_GROUPS)}, got {experiment!r}")
    bad = [f for f in formats if f not in ("png", "pdf", "svg")]
    if bad or not formats:
        raise ValueError(f"formats must be a non-empty subset of png/pdf/svg, got {list(formats)}")
    data_dir, figures_dir = Path(data_dir), Path(figures_dir)

    written: list[Path] = []
    for name in EXPERIMENT_GROUPS[experiment]:
        data = load_experiment(data_dir, name)
        for builder in FIGURE_BUILDERS[name]:
            for stem, fig in builder(data):
                written.extend(save_figure(fig, figures_dir, stem, formats))
                plt.close(fig)
                logger.info("saved %s", stem)
    return written


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point (python -m src.visualization ...)."""
    ap = argparse.ArgumentParser(description="Generate figures from results/data/*.csv")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--experiment", default="all", choices=sorted(EXPERIMENT_GROUPS))
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--figures-dir", default=None)
    ap.add_argument("--formats", nargs="+", default=list(DEFAULT_FORMATS))
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    with open(args.config, "r", encoding="utf-8") as fh:
        out_cfg = yaml.safe_load(fh)["output"]
    paths = generate_figures(
        args.data_dir or out_cfg["data_dir"], args.figures_dir or out_cfg["figures_dir"],
        args.experiment, args.formats,
    )
    print(f"{len(paths)} files written:")
    for p in paths:
        print(f"  {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

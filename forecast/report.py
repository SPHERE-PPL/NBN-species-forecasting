"""Load finished runs and draw PNG figures for the report.

    python -m forecast plot                       # all runs in outputs/runs -> outputs/figures
    python -m forecast plot outputs/runs/hgb_pooled outputs/runs/prevalence --out figs/

Figures compare models by *skill against the prevalence baseline* (1 - deviance / baseline
deviance), because raw deviance scales with the number of recorded cells and so cannot be
compared across species. They need a `prevalence` run; without one, raw deviance is shown.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .config import SPECIES_REGIONS

BASELINE = "prevalence"

# Reference palette (dataviz skill): categorical slots in fixed order, chart ink, blue ramp.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
MARKERS = ["o", "s", "D", "^", "v", "P", "X", "*"]   # secondary encoding so colour never works alone
INK, INK_2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SURFACE, CONTEXT = "#e1e0d9", "#c3c2b7", "#fcfcfb", "#f0efec"
BLUE_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

SHORT = {
    "Euplagia_quadripunctaria": "Jersey Tiger",
    "Fratercula_arctica": "Puffin",
    "Haliaeetus_albicilla": "White-tailed Eagle",
    "Lutra_lutra": "Otter",
    "Pandion_haliaetus": "Osprey",
    "Pipistrellus_pipistrellus": "Common pipistrelle",
    "Sciurus_vulgaris": "Red Squirrel",
    "Triturus_cristatus": "Great Crested Newt",
    "Vipera_berus": "Adder",
}


@dataclass
class Run:
    name: str
    path: Path
    cfg: dict
    created: float
    scores: pd.DataFrame | None
    preds: pd.DataFrame | None
    forecast: pd.DataFrame | None
    importances: pd.DataFrame | None


def _read(path: Path, **kw):
    return pd.read_csv(path, **kw) if path.exists() else None


def _read_preds(path: Path):
    """Predictions keyed by `resolution` and `cell_id` (the 5 km grid_id or the 10 km cell_10km).

    Runs from before the 10 km species only have grid_id; their rows are 5 km cells.
    """
    df = _read(path)
    if df is not None and "cell_id" not in df.columns:
        df = df.rename(columns={"grid_id": "cell_id"}).assign(resolution=5)
    return df


def load_runs(paths) -> list[Run]:
    runs = []
    for p in map(Path, paths):
        cfg_file = p / "config.yaml"
        if not cfg_file.exists():
            continue
        with open(cfg_file) as f:
            cfg = yaml.safe_load(f)
        fy = cfg.get("forecast_year", 2026)
        runs.append(Run(
            name=p.name, path=p, cfg=cfg, created=cfg_file.stat().st_mtime,
            scores=_read(p / "backtest_scores.csv"),
            preds=_read_preds(p / "backtest_predictions.csv"),
            forecast=_read_preds(p / f"forecast_{fy}.csv"),
            importances=_read(p / "feature_importances.csv", index_col=0),
        ))
    # Oldest first: a run keeps its colour slot when newer runs are added.
    return sorted(runs, key=lambda r: r.created)


def run_styles(runs: list[Run]) -> dict[str, tuple[str, str]]:
    """Colour + marker per run, following the run (creation order), never its rank."""
    models = [r for r in runs if r.name != BASELINE]
    if len(models) > len(SERIES):
        print(f"Note: {len(models)} runs; only the first {len(SERIES)} get their own colour.")
    return {r.name: (SERIES[i % len(SERIES)], MARKERS[i % len(MARKERS)]) for i, r in enumerate(models)}


def skill_table(runs: list[Run], by_year: bool = False) -> tuple[pd.DataFrame, str]:
    """Rows = species (or species-year), columns = runs. Skill vs prevalence if available."""
    keys = ["species", "year"] if by_year else ["species"]
    dev = {}
    for r in runs:
        if r.scores is not None:
            dev[r.name] = r.scores.groupby(keys)["deviance"].mean()
    dev = pd.DataFrame(dev)
    if BASELINE in dev:
        base = dev.pop(BASELINE)
        return dev.apply(lambda c: 1 - c / base), "skill"
    return dev, "deviance"


# --------------------------------------------------------------------------- matplotlib

def _style():
    import matplotlib as mpl
    mpl.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": "sans-serif", "font.size": 9,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK_2,
        "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK_2, "ytick.labelcolor": INK_2,
        "legend.frameon": False, "legend.fontsize": 8.5, "text.color": INK,
    })


def _cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("blue_ramp", BLUE_RAMP)


def _species_order(species) -> list[str]:
    return [s for s in SPECIES_REGIONS if s in set(species)]


def fig_skill(runs, styles, out: Path):
    import matplotlib.pyplot as plt
    table, kind = skill_table(runs)
    if table.empty:
        return None
    species = _species_order(table.index)[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(species) + 1.6))
    n = len(table.columns)
    for k, name in enumerate(table.columns):
        c, m = styles.get(name, (INK_2, "o"))
        vals = table[name].reindex(species)
        dodge = (k - (n - 1) / 2) * min(0.14, 0.6 / max(n, 1))   # small vertical offset per run
        ax.scatter(vals, np.arange(len(species)) + dodge, s=46, color=c, marker=m, label=name, zorder=3,
                   edgecolor=SURFACE, linewidth=1)
    if kind == "skill":
        ax.axvline(0, color=INK_2, linewidth=1, zorder=2)
        ax.text(0, -0.75, " prevalence baseline", color=INK_2, fontsize=8, va="center")
        ax.set_ylim(-1, len(species) - 0.5)
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        ax.set_xlabel("Deviance reduction vs prevalence baseline (higher is better)")
        mean = table.mean()
        title = f"Best mean skill: {mean.idxmax()} (species average {mean.max():.0%} lower deviance than prevalence)"
    else:
        ax.set_xlabel("Mean backtest deviance (lower is better)")
        title = "Backtest deviance by species"
    ax.set_yticks(range(len(species)), [SHORT.get(s, s) for s in species])
    ax.grid(axis="y", visible=False)
    ax.set_title(title)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16 if kind == "skill" else -0.12),
              ncol=min(4, len(table.columns)))
    fig.tight_layout()
    path = out / "skill_by_species.png"
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path


def fig_skill_by_year(runs, styles, out: Path):
    import matplotlib.pyplot as plt
    table, kind = skill_table(runs, by_year=True)
    if table.empty:
        return None
    species = _species_order(table.index.get_level_values(0))
    fig, axes = plt.subplots(3, 3, figsize=(10, 8), sharex=True)
    for ax, sp in zip(axes.flat, species):
        sub = table.loc[sp]
        for name in table.columns:
            c, m = styles.get(name, (INK_2, "o"))
            ax.plot(sub.index, sub[name], color=c, marker=m, markersize=4, linewidth=1.6, label=name)
        if kind == "skill":
            ax.axhline(0, color=INK_2, linewidth=0.9)
            ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        ax.set_title(SHORT.get(sp, sp), fontsize=9.5)
        ax.set_xticks(sub.index)
    for ax in list(axes.flat)[len(species):]:
        ax.axis("off")
    fig.suptitle("Skill vs prevalence baseline by backtest year" if kind == "skill" else "Deviance by year",
                 x=0.01, ha="left", fontweight="bold", color=INK)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(5, len(labels)))
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    path = out / "skill_by_year.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


CAL_BINS = [0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0001]


def calibration_bins(y: np.ndarray, p: np.ndarray) -> pd.DataFrame:
    b = np.digitize(p, CAL_BINS) - 1
    df = pd.DataFrame({"b": b, "y": y, "p": p}).groupby("b").agg(p=("p", "mean"), obs=("y", "mean"), n=("y", "size"))
    return df.reset_index(drop=True)


def fig_calibration(run: Run, out: Path):
    import matplotlib.pyplot as plt
    if run.preds is None:
        return None
    species = _species_order(run.preds["species"].unique())
    fig, axes = plt.subplots(3, 3, figsize=(10, 9))
    for ax, sp in zip(axes.flat, species):
        g = run.preds[run.preds["species"] == sp]
        cb = calibration_bins(g["y"].to_numpy(), g["p"].to_numpy())
        hi = max(cb["p"].max(), cb["obs"].max(), 0.02) * 1.1
        ax.plot([0, hi], [0, hi], color=AXIS, linewidth=1)
        ax.plot(cb["p"], cb["obs"], color=SERIES[0], linewidth=1.6, zorder=2)
        ax.scatter(cb["p"], cb["obs"], s=12 + 60 * np.sqrt(cb["n"] / cb["n"].max()), color=SERIES[0],
                   edgecolor=SURFACE, linewidth=1, zorder=3)
        ax.set_xlim(0, hi)
        ax.set_ylim(0, hi)
        ax.set_title(f"{SHORT.get(sp, sp)}\n{int(g['y'].sum())} recorded of {len(g):,} cell-years", fontsize=9)
    for ax in list(axes.flat)[len(species):]:
        ax.axis("off")
    fig.supxlabel("Mean predicted probability (bin)", color=INK_2, fontsize=9)
    fig.supylabel("Share of cells recorded", color=INK_2, fontsize=9)
    fig.suptitle(f"Calibration, {run.name}: backtest years pooled; on the diagonal = calibrated, "
                 "dot size = cells in bin", x=0.01, ha="left", fontweight="bold", color=INK, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    path = out / f"calibration_{run.name}.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def _grid_image(cells: pd.DataFrame, values: pd.Series) -> np.ndarray:
    """2D array (rows north-up) over the bounding box of `cells`, NaN outside. `values` is indexed by cell_id."""
    img = np.full((cells["row"].max() + 1, cells["col"].max() + 1), np.nan)
    v = values.reindex(cells["cell_id"]).to_numpy()
    img[cells["row"].to_numpy(), cells["col"].to_numpy()] = v
    return img


def _map_panel(ax, cells, target_ids, values: pd.Series, vmax, recorded=None, title=""):
    """Draw the target cells by value on grey context cells, recorded cells as dots.

    `cells` is the 5 km or the 10 km grid (load_cells); ids are its cell_id values.
    """
    reg = cells[cells["cell_id"].isin(target_ids)]
    r0, r1 = reg["row"].min() - 2, reg["row"].max() + 3
    c0, c1 = reg["col"].min() - 2, reg["col"].max() + 3
    ctx = cells[(cells["row"].between(r0, r1 - 1)) & (cells["col"].between(c0, c1 - 1))]
    land = _grid_image(cells, pd.Series(1.0, index=cells["cell_id"]))[r0:r1, c0:c1]
    from matplotlib.colors import ListedColormap
    ax.imshow(land, origin="lower", cmap=ListedColormap([CONTEXT]), interpolation="nearest")
    img = _grid_image(cells, values)[r0:r1, c0:c1]
    im = ax.imshow(img, origin="lower", cmap=_cmap(), vmin=0, vmax=vmax, interpolation="nearest")
    if recorded is not None and len(recorded):
        rc = ctx.set_index("cell_id").reindex(recorded).dropna()
        ax.scatter(rc["col"] - c0, rc["row"] - r0, s=5, color=INK, linewidth=0, zorder=3)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, fontsize=9)
    return im


def fig_maps(run: Run, cells: dict[int, pd.DataFrame], out: Path, year: int | None = None):
    """Forecast map (year=None) or a backtest year with that year's recorded cells as dots.

    `cells` maps a resolution (5, 10) to its grid; each species is drawn on the cells it is scored on.
    """
    import matplotlib.pyplot as plt
    if year is None:
        df, label = run.forecast, f"{run.cfg.get('forecast_year', 2026)} forecast"
    else:
        if run.preds is None:
            return None
        df, label = run.preds[run.preds["year"] == year], f"{year} backtest (dots = recorded that year)"
    if df is None or df.empty:
        return None
    species = _species_order(df["species"].unique())
    fig, axes = plt.subplots(3, 3, figsize=(11, 10))
    for ax, sp in zip(axes.flat, species):
        g = df[df["species"] == sp]
        res = int(g["resolution"].iloc[0])
        vals = g.set_index("cell_id")["p"]
        vmax = max(float(vals.quantile(0.99)), 0.01)
        rec = g.loc[g["y"] == 1, "cell_id"].to_numpy() if year is not None else None
        title = f"{SHORT.get(sp, sp)} ({res} km)\nmean p {vals.mean():.3f}"
        if rec is not None:
            title += f" · {len(rec)} recorded"
        im = _map_panel(ax, cells[res], vals.index, vals, vmax, rec, title)
        cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
        cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=7, colors=INK_2)
    for ax in list(axes.flat)[len(species):]:
        ax.axis("off")
    fig.suptitle(f"{run.name}: P(recorded), {label}. Each panel has its own colour scale",
                 x=0.01, ha="left", fontweight="bold", color=INK, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    path = out / f"map_{run.name}_{'forecast' if year is None else year}.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def importance_by_group(imp: pd.DataFrame) -> pd.Series:
    col = "mean" if "mean" in imp else imp.columns[0]
    s = imp[col]
    return s.groupby(s.index.str.split("__").str[0]).sum().sort_values()


def fig_importance(run: Run, out: Path):
    import matplotlib.pyplot as plt
    if run.importances is None:
        return None
    grp = importance_by_group(run.importances)
    top = run.importances["mean" if "mean" in run.importances else run.importances.columns[0]].nlargest(12)[::-1]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1, 1.4]})
    for ax, s in ((a1, grp), (a2, top)):
        ax.barh(range(len(s)), s.to_numpy(), color=SERIES[0], height=0.7)
        ax.set_yticks(range(len(s)), s.index)
        ax.grid(axis="y", visible=False)
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        for i, v in enumerate(s.to_numpy()):
            ax.text(v, i, f" {v:.0%}", va="center", fontsize=7.5, color=INK_2)
    a1.set_title("By feature group")
    a2.set_title("Top 12 features")
    fig.suptitle(f"{run.name}: impurity importance in the final model ({grp.idxmax()} leads with {grp.max():.0%})",
                 x=0.01, ha="left", fontweight="bold", color=INK, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    path = out / f"importance_{run.name}.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def data_summary(data_dir: str, last_year: int) -> dict:
    """Per species x region x year: records and occupied cells (from the processed files)."""
    from .data import load_dataset
    ds = load_dataset(data_dir, last_label_year=last_year)
    regions = ds.cells["region"].to_numpy()
    names = sorted(set(regions))
    years = list(range(ds.year0, ds.year0 + ds.n_years))
    rec, occ = {}, {}
    for s, sp in enumerate(ds.species):
        rec[sp] = {r: ds.counts[s][regions == r].sum(0).tolist() for r in names}
        occ[sp] = {r: (ds.counts[s][regions == r] > 0).sum(0).tolist() for r in names}
    return {"ds": ds, "years": years, "regions": names, "records": rec, "cells": occ}


def fig_data_overview(summary: dict, out: Path, start: int = 1990):
    import matplotlib.pyplot as plt
    years = np.array(summary["years"])
    keep = years >= start
    fig, axes = plt.subplots(3, 3, figsize=(10, 8), sharex=True)
    for ax, sp in zip(axes.flat, SPECIES_REGIONS):
        region = SPECIES_REGIONS[sp]
        v = np.array(summary["cells"][sp][region])[keep]
        ax.bar(years[keep], v, color=SERIES[0], width=0.8)
        ax.set_title(f"{SHORT[sp]} ({region})", fontsize=9)
        ax.grid(axis="x", visible=False)
    fig.supylabel("Target-region cells with a record", color=INK_2, fontsize=9)
    fig.suptitle(f"Occupied 5 km cells per year in each species' target region, {start}–{years.max()}",
                 x=0.01, ha="left", fontweight="bold", color=INK, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    path = out / "data_target_cells_by_year.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def make_figures(runs: list[Run], data_dir: str, out: Path, map_years=(2025,), with_data=True) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    from .data import load_cells
    _style()
    out.mkdir(parents=True, exist_ok=True)
    styles = run_styles(runs)
    paths = [fig_skill(runs, styles, out), fig_skill_by_year(runs, styles, out)]
    cells = {5: load_cells(data_dir, 5), 10: load_cells(data_dir, 10)}
    for r in runs:
        paths += [fig_calibration(r, out), fig_maps(r, cells, out), fig_importance(r, out)]
        paths += [fig_maps(r, cells, out, year=y) for y in map_years]
    if with_data:
        last = max((r.cfg.get("forecast_year", 2026) for r in runs), default=2026) - 1
        paths.append(fig_data_overview(data_summary(data_dir, last), out))
    return [p for p in paths if p is not None]

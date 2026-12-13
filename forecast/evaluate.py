"""Scoring: binomial deviance over all target-region cells, as the contest specifies.

For the 10 km species the scored cells are those with more than half their area in the
region (`scored_rows`); the backtest and forecast files also hold the other border cells.

Each species is scored at its own resolution (5 km, or 10 km for Osprey and Adder), so a
10 km species sums its deviance over far fewer cells. The cross-species mean still weights
every species equally, as the contest asks.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def binomial_deviance(y: np.ndarray, p: np.ndarray, eps: float = 1e-15) -> float:
    """Sum over cells of -2 * [y log p + (1 - y) log(1 - p)]."""
    p = np.clip(p, eps, 1 - eps)
    return float(-2 * np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))


def scored_rows(pred: pd.DataFrame, data_dir, rule: str = "majority") -> pd.Series:
    """True for the rows the contest scores. 5 km species: every row (all are target-region
    cells). 10 km species: only cells with more than half their area in the target region
    (the organisers' rule, issue #2); forecasts and backtests also cover the other border
    cells that touch the region, so a file never misses a cell that is scored."""
    from .config import SPECIES_REGIONS
    from .data import scored_cells_10km

    keep = pd.Series(True, index=pred.index)
    ten = pred["resolution"] == 10 if "resolution" in pred else pd.Series(False, index=pred.index)
    for sp in pred.loc[ten, "species"].unique():
        m = ten & (pred["species"] == sp)
        keep[m] = pred.loc[m, "cell_id"].isin(scored_cells_10km(data_dir, SPECIES_REGIONS[str(sp)], rule))
    return keep


def score_predictions(pred: pd.DataFrame) -> pd.DataFrame:
    """pred has species, year, y, p (+ resolution), one row per target cell -> one row per species-year."""
    rows = []
    for (sp, year), g in pred.groupby(["species", "year"], observed=True):
        y, p = g["y"].to_numpy(), g["p"].to_numpy()
        rows.append({
            "species": sp,
            "year": year,
            "resolution": int(g["resolution"].iloc[0]) if "resolution" in g else 5,
            "deviance": binomial_deviance(y, p),
            "n_cells": len(g),
            "n_recorded": int(y.sum()),
            "mean_p": float(p.mean()),
            "auc": _auc(y, p),
        })
    return pd.DataFrame(rows)


def summarise(scores: pd.DataFrame) -> pd.DataFrame:
    """Per-species mean over backtest years, plus the contest's equal-weight mean across species."""
    per_sp = scores.groupby("species", observed=True).agg(
        deviance=("deviance", "mean"), auc=("auc", "mean"),
        n_recorded=("n_recorded", "mean"), mean_p=("mean_p", "mean"),
    )
    per_sp.loc["MEAN (all species)"] = per_sp.mean()
    return per_sp


def _auc(y, p):
    if y.min() == y.max():
        return np.nan
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, p))

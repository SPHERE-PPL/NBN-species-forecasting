"""Average and calibrate finished runs, fitted only on earlier years.

    python -m forecast blend -c configs/blend.yaml

Inputs are the backtest and 2026 predictions of finished runs (`blend.members`, names in
outputs/runs). Each run's backtest prediction for year T used only data up to T-1, so its
predictions for earlier years are honest out-of-sample evidence. For every year T scored
(and for the forecast year) the blend is fitted on the members' predictions for the
`blend.window` years before T, then applied to year T:

1. Weights: per species, the convex weights on the members' log-odds that give the lowest
   deviance on the window (a grid in steps of `weight_step`; one member gets weight 1).
2. Calibration (`calibrate`: false | slope | full): per species, p = sigmoid(a * z + b) on the
   weighted log-odds z, fitted on the window with a penalty `penalty * ((a - 1)^2 + b^2)` that
   keeps rare species close to the uncalibrated values (a = 1, b = 0). `slope` fits a only:
   it makes the model more or less confident without moving its overall level, which shifts
   from year to year with recording.
3. Clip: probabilities are kept inside [c, 1 - c], with c chosen from `clips` on the window
   (one c for all species).

Two guards for rare species, whose window may hold only a handful of records:
- `shrink` (0-1) pulls the fitted weights towards equal weights: w = (1 - shrink) * w_fit +
  shrink / M. `min_records`: when the window has fewer recorded cells than this, the
  species gets equal weights.
- `species_runs` replaces the blend for a species with one run's predictions, e.g. the
  prevalence baseline for Puffin, which has almost no records in its target region.

Weights, calibration and scores use only the cells the contest scores (`evaluate.scored_rows`);
the forecast covers every target cell.

Each step can be turned off. `variants.csv` scores every combination, so the gain from each
step is visible. The output is an ordinary run folder (outputs/runs/<run_name>/) with
backtest scores, the forecast and submission files, so `compare`, the dashboard and
`--publish`-style copying all work on it.
"""
from __future__ import annotations

import itertools
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.optimize import minimize

from .evaluate import score_predictions, scored_rows
from .pipeline import _print_summary, log, write_scores

KEY = ["species", "cell_id", "year"]
EPS = 1e-6


def _logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def _sigmoid(z):
    return 1 / (1 + np.exp(-z))


def _dev(y, p):
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return float(-2 * np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))


def load_members(runs_dir: Path, names: list[str], forecast_year: int) -> pd.DataFrame:
    """One row per (species, cell, year) with every member's p in columns p0, p1, ..."""
    base = None
    for i, n in enumerate(names):
        d = runs_dir / n
        bt = pd.read_csv(d / "backtest_predictions.csv")
        fc = pd.read_csv(d / f"forecast_{forecast_year}.csv").assign(y=-1)
        df = pd.concat([bt, fc], ignore_index=True).rename(columns={"p": f"p{i}"})
        if base is None:
            base = df
        else:
            base = base.merge(df[KEY + [f"p{i}"]], on=KEY, how="inner")
    return base


_SIMPLEX: dict = {}


def _simplex(m: int, step: float) -> np.ndarray:
    """Every weight vector on the simplex grid, as rows [K, m] (in itertools.product order)."""
    key = (m, step)
    if key not in _SIMPLEX:
        k = int(round(1 / step))

        def comps(n, parts):        # compositions of n into `parts` non-negative parts, lexicographic
            if parts == 1:
                yield (n,)
                return
            for first in range(n + 1):
                for rest in comps(n - first, parts - 1):
                    yield (first, *rest)
        _SIMPLEX[key] = np.array(list(comps(k, m)), float) / k
    return _SIMPLEX[key]


def _best_weights(Z, y, W, chunk: int = 512) -> np.ndarray:
    """The row of W with the lowest deviance of sigmoid(Z @ w); ties go to the first row."""
    pos = y == 1
    best_dev, best_i = np.inf, 0
    for j in range(0, len(W), chunk):
        z = Z @ W[j:j + chunk].T                                # [n, k]
        # -2 log-likelihood, with p clipped to [1e-15, 1 - 1e-15] as in _dev.
        p = np.clip(_sigmoid(z), 1e-15, 1 - 1e-15)
        dev = -2 * (np.log(p[pos]).sum(0) + np.log1p(-p[~pos]).sum(0))
        i = int(np.argmin(dev))
        if dev[i] < best_dev:
            best_dev, best_i = dev[i], j + i
    return W[best_i]


def fit_species(Z, y, cfg):
    """Weights, (a, b) for one species from window rows Z [n, M] (log-odds) and labels y."""
    m = Z.shape[1]
    if cfg["weights"] and m > 1 and y.sum() >= cfg.get("min_records", 0):
        best = _best_weights(Z, y, _simplex(m, cfg["weight_step"]))
        best = (1 - cfg.get("shrink", 0.0)) * best + cfg.get("shrink", 0.0) / m
    else:
        best = np.full(m, 1 / m)
    a, b = 1.0, 0.0
    if cfg["calibrate"] and len(y):
        z = Z @ best
        lam = cfg["penalty"]

        if cfg["calibrate"] == "slope":
            # Sharpen or soften around each cell's own odds, without moving the overall level.
            def f(x):
                return _dev(y, _sigmoid(x[0] * z)) + lam * (x[0] - 1) ** 2
            a = minimize(f, [1.0], method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-4}).x[0]
        else:
            def f(ab):
                return _dev(y, _sigmoid(ab[0] * z + ab[1])) + lam * ((ab[0] - 1) ** 2 + ab[1] ** 2)
            a, b = minimize(f, [1.0, 0.0], method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-4}).x
    return best, float(a), float(b)


def blend_year(df, T, years_avail, cfg, M):
    """Predictions for year T, fitted on the window of years before it."""
    win = [y for y in years_avail if T - cfg["window"] <= y < T]
    if not win:
        raise ValueError(f"No earlier years to fit the blend for {T}")
    pcols = [f"p{i}" for i in range(M)]
    tr_all = df[df["year"].isin(win) & df["scored"]]
    out, params, fitted = [], [], []
    for sp, g in df[df["year"] == T].groupby("species", observed=True):
        tr = tr_all[tr_all["species"] == sp]
        Zw = _logit(tr[pcols].to_numpy())
        yw = tr["y"].to_numpy()
        w, a, b = fit_species(Zw, yw, cfg)
        out.append(g.assign(p=_sigmoid(a * (_logit(g[pcols].to_numpy()) @ w) + b)))
        fitted.append((yw, _sigmoid(a * (Zw @ w) + b)))
        params.append({"year": T, "species": sp, **{f"w{i}": float(v) for i, v in enumerate(w)}, "a": a, "b": b})
    res = pd.concat(out, ignore_index=True)
    # Clip floor chosen on the window, one value for all species.
    clips = cfg["clips"] if cfg["clip"] else cfg["clips"][:1]
    c = min(clips, key=lambda c: sum(_dev(yw, np.clip(pw, c, 1 - c)) for yw, pw in fitted))
    res["p"] = np.clip(res["p"], c, 1 - c)
    for p in params:
        p["clip"] = c
    return res, params


def _override(pred: pd.DataFrame, runs_dir: Path, species_runs: dict, years) -> pd.DataFrame:
    """Replace p for the species in species_runs by that run's prediction (backtest or forecast)."""
    for sp, run in (species_runs or {}).items():
        d = runs_dir / run
        other = pd.concat([pd.read_csv(d / "backtest_predictions.csv", usecols=["species", "cell_id", "year", "p"]),
                           *[pd.read_csv(f, usecols=["species", "cell_id", "year", "p"])
                             for f in d.glob("forecast_*.csv")]], ignore_index=True)
        other = other[(other["species"] == sp) & other["year"].isin(years)].set_index(["cell_id", "year"])["p"]
        m = pred["species"] == sp
        idx = pd.MultiIndex.from_frame(pred.loc[m, ["cell_id", "year"]])
        p = other.reindex(idx).to_numpy()
        if np.isnan(p).any():
            raise ValueError(f"{run} has no prediction for {int(np.isnan(p).sum())} {sp} cell-years")
        pred.loc[m, "p"] = p
    return pred


def run_blend(cfg: dict) -> Path:
    b = {"window": 3, "weights": True, "weight_step": 0.1, "calibrate": "slope", "penalty": 2.0,
         "clip": True, "clips": [1e-4, 3e-4, 1e-3, 3e-3, 1e-2], "shrink": 0.0, "min_records": 0,
         "species_runs": {}, **cfg["blend"]}
    runs_dir = Path(cfg["output_dir"])
    names, fy = b["members"], cfg["forecast_year"]
    M = len(names)
    df = load_members(runs_dir, names, fy)
    df["scored"] = scored_rows(df, cfg["data_dir"]).to_numpy()
    years_avail = sorted(y for y in df["year"].unique() if y != fy)
    eval_years = [y for y in cfg["backtest_years"] if y in years_avail]
    log(f"Blend '{cfg['run_name']}': {M} members {names}, window {b['window']}, "
        f"years available {years_avail[0]}-{years_avail[-1]}")

    def score(preds):
        p = _override(pd.concat(preds, ignore_index=True), runs_dir, b["species_runs"], eval_years)
        return score_predictions(p[p["scored"]]).groupby("year")["deviance"].mean()

    # Every combination of the three steps, scored on the evaluation years.
    variants = []
    for wts, cal, clip in itertools.product([False, True] if M > 1 else [False], [False, "slope", "full"], [False, True]):
        v = {**b, "weights": wts, "calibrate": cal, "clip": clip}
        if not clip:
            v["clips"] = [cfg["clip"][0]]
        by_year = score([blend_year(df, T, years_avail, v, M)[0] for T in eval_years])
        variants.append({"weights": wts, "calibrate": cal, "clip": clip,
                         **{f"dev_{y}": by_year.get(y) for y in eval_years},
                         "mean_2021_23": by_year.reindex([2021, 2022, 2023]).mean(),
                         "mean_2024_25": by_year.reindex([2024, 2025]).mean(), "mean_all": by_year.mean()})
    var = pd.DataFrame(variants)

    out = runs_dir / cfg["run_name"]
    out.mkdir(parents=True, exist_ok=True)
    var.to_csv(out / "variants.csv", index=False)
    log("Variants (mean deviance over species):\n" + var.round(2).to_string(index=False))

    preds, params = [], []
    for T in [*eval_years, fy]:
        r, p = blend_year(df, T, years_avail, b, M)
        preds.append(r)
        params += p
    allp = _override(pd.concat(preds, ignore_index=True), runs_dir, b["species_runs"], [*eval_years, fy])
    pd.DataFrame(params).assign(**{"members": ",".join(names)}).to_csv(out / "blend_params.csv", index=False)
    cols = ["species", "resolution", "cell_id", "region", "lon", "lat", "year", "target_inside"]
    bt = allp[allp["year"] != fy]
    bt[cols + ["y", "p"]].to_csv(out / "backtest_predictions.csv", index=False)
    summary = write_scores(bt, out, cfg["data_dir"])
    _print_summary("Blend backtest (mean over years):", summary)
    fc = allp[allp["year"] == fy]
    fc[cols + ["p"]].to_csv(out / f"forecast_{fy}.csv", index=False)

    # Submission files: the first member's files with the blended probability.
    src = runs_dir / names[0] / "submission"
    (out / "submission").mkdir(exist_ok=True)
    col = f"occurrence_probability_{fy}"
    for f in sorted(src.glob("*.csv")):
        sub = pd.read_csv(f)
        idc = "cell_10km" if "cell_10km" in sub.columns else "grid_id"
        sp = next(s for s in fc["species"].unique() if f.name.startswith(f"forecast_{s.lower()}_"))
        p = fc[fc["species"] == sp].set_index("cell_id")["p"]
        sub[col] = p.reindex(sub[idc]).to_numpy()
        if sub[col].isna().any():
            raise ValueError(f"{f.name}: {sub[col].isna().sum()} cells have no blended probability")
        if idc == "cell_10km":       # the cells the organisers score (more than half in the region)
            from .config import SPECIES_REGIONS
            from .data import scored_cells_10km
            flag = sub[idc].isin(scored_cells_10km(cfg["data_dir"], SPECIES_REGIONS[sp]))
            if "in_region" in sub:
                sub["in_region"] = flag
            else:
                sub.insert(sub.columns.get_loc("grid_ids_5km") + 1, "in_region", flag)
        sub.to_csv(out / "submission" / f.name, index=False)

    run_cfg = {"run_name": cfg["run_name"], "model": {"name": "blend", "pooled": True, "params": b},
               "features": {"groups": [], "per_species": {}}, "backtest_years": eval_years,
               "forecast_year": fy, "clip": cfg["clip"], "grid_10km": cfg["grid_10km"]}
    with open(out / "config.yaml", "w") as f:
        yaml.safe_dump(run_cfg, f, sort_keys=False)
    log(f"Wrote {out}")
    return out

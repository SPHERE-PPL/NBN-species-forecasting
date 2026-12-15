"""Block-bootstrap intervals and history strata for backtest predictions.

    python -m forecast uncertainty --baseline outputs/runs/persistence --runs outputs/runs/blend_all [--name final]
    python -m forecast uncertainty --pair hist hist+nbr+range --pair ... --name ladder

A source is a run folder (its backtest_predictions.csv) or a feature-group set whose
predictions `python -m forecast evaluate --save-preds` kept in outputs/experiments/preds/.

1. Paired block bootstrap (intervals.csv). Neighbouring cells are not independent, so cells
   are resampled in blocks: squares of `--block-km` on the grid (50 km = 10 x 10 cells at 5 km,
   5 x 5 at 10 km). One resample draws as many blocks as there are, with replacement; every
   backtest year of a drawn block comes with it, which also keeps each cell's years together.
   Both sources of a pair are scored on the same resample, and
       delta = deviance(b) / deviance(a) - 1      (negative: b is better)
   per species. Two nine-species rows, each species resampled on its own:
       mean     the mean of the species' deltas (every species' % change counts equally, so
                a species with a tiny deviance, such as Puffin, moves it as much as Osprey)
       contest  the change in the contest score itself, the mean over species of deviance
                per year: sum_s D_b(s) / sum_s D_a(s) - 1; diff is the same in deviance units
                (b minus a). This is the row to quote for "is b better on the contest score".
   The 95 % interval is the 2.5th to 97.5th percentile over `--n-boot` resamples;
   p_better is the share of resamples in which b has the lower deviance.
2. History strata (strata.csv, for --runs). Each cell-year T is
       persistent  the cell has a record in T-5 .. T-1
       nearby      not persistent, but one of its 8 neighbours has
       new         neither
   Deviance per stratum (mean per backtest year), its share of the species' deviance, records,
   mean prediction, and the delta against the baseline in the same stratum with its interval.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import SPECIES_RESOLUTION_KM
from .experiments import _key
from .pipeline import log

STRATA = ["persistent", "nearby", "new"]
WINDOW = 5
EPS = 1e-15


def cell_deviance(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Each cell's term of the binomial deviance (evaluate.binomial_deviance sums these)."""
    p = np.clip(p, EPS, 1 - EPS)
    return -2 * (y * np.log(p) + (1 - y) * np.log(1 - p))


class Sources:
    """Predictions of runs and saved group sets: species, cell_id, year, y, p."""

    def __init__(self, preds_dir: Path, data_dir=None):
        self.preds_dir = preds_dir
        self.data_dir = data_dir
        self._runs: dict[str, pd.DataFrame] = {}
        self._sets: dict[str, pd.DataFrame] = {}

    def label(self, src: str) -> str:
        return Path(src).name if Path(src).is_dir() else _key(src.split("+"))

    def get(self, src: str, species: str) -> pd.DataFrame | None:
        if Path(src).is_dir():
            if src not in self._runs:
                self._runs[src] = pd.read_csv(Path(src) / "backtest_predictions.csv",
                                              usecols=["species", "cell_id", "year", "y", "p"])
            df = self._runs[src]
            df = df[df["species"] == species]
        else:
            if species not in self._sets:
                f = self.preds_dir / f"{species}.parquet"
                self._sets[species] = pd.read_parquet(f) if f.exists() else pd.DataFrame(columns=["groups"])
            df = self._sets[species]
            df = df[df["groups"] == _key(src.split("+"))]
        if len(df) and self.data_dir is not None and SPECIES_RESOLUTION_KM[species] == 10:
            # Only the 10 km cells the contest scores (more than half the cell in the region).
            from .config import SPECIES_REGIONS
            from .data import scored_cells_10km
            df = df[df["cell_id"].isin(scored_cells_10km(self.data_dir, SPECIES_REGIONS[species]))]
        return df[["cell_id", "year", "y", "p"]] if len(df) else None


class Grid:
    """Per resolution: 50 km block and history stratum of every (cell, year)."""

    def __init__(self, cfg: dict, block_km: int):
        from .data import data_options, load_dataset

        self.ds, self.block = {}, {}
        for res in sorted(set(SPECIES_RESOLUTION_KM.values())):
            ds = load_dataset(cfg["data_dir"], last_label_year=cfg["forecast_year"] - 1, resolution=res,
                              options=data_options(cfg))
            k = max(1, block_km // res)
            c = ds.cells
            self.ds[res] = ds
            blk = (c["row"].to_numpy() // k).astype(int) * 100_000 + (c["col"].to_numpy() // k).astype(int)
            self.block[res] = pd.Series(blk, index=c["cell_id"].to_numpy())

    def blocks(self, species: str, cell_id: np.ndarray) -> np.ndarray:
        b = self.block[SPECIES_RESOLUTION_KM[species]].reindex(cell_id).to_numpy()
        if np.isnan(b).any():
            raise ValueError(f"{species}: some predicted cells are not in the grid")
        return b.astype(np.int64)

    def strata(self, species: str, cell_id: np.ndarray, year: np.ndarray, y: np.ndarray) -> np.ndarray:
        ds = self.ds[SPECIES_RESOLUTION_KM[species]]
        s = ds.species.index(species)
        occ = np.asarray(ds.counts[s]) > 0                          # cells x years
        pos = pd.Series(np.arange(len(ds.cells)), index=ds.cells["cell_id"].to_numpy()).reindex(cell_id).to_numpy()
        out = np.empty(len(cell_id), dtype=object)
        for T in np.unique(year):
            t = ds.year_index(int(T))
            rec = occ[:, max(0, t - WINDOW):t].any(axis=1)
            near = (ds.neighbours @ rec.astype(np.int32)) > 0
            lab = np.where(rec, "persistent", np.where(near, "nearby", "new"))
            m = year == T
            out[m] = lab[pos[m]]
            if t < occ.shape[1] and not np.array_equal(occ[pos[m], t], y[m].astype(bool)):
                raise ValueError(f"{species} {T}: labels in the predictions do not match the records")
        return out


def _paired(a: pd.DataFrame, b: pd.DataFrame, years) -> pd.DataFrame:
    """Both sources' predictions for `years` (runs may have backtested different year ranges)."""
    a, b = a[a["year"].isin(years)], b[b["year"].isin(years)]
    m = a.merge(b, on=["cell_id", "year"], suffixes=("_a", "_b"))
    if len(m) != len(a) or len(m) != len(b) or not (m["y_a"] == m["y_b"]).all():
        raise ValueError("the two sources do not cover the same target cells and labels")
    return m


def _boot(block: np.ndarray, dev_a: np.ndarray, dev_b: np.ndarray, n_boot: int, rng, totals: bool = False):
    """Point delta and n_boot resampled deltas, resampling whole blocks. With totals, also the
    point and resampled total deviances of a and b."""
    ids, inv = np.unique(block, return_inverse=True)
    da, db = np.bincount(inv, dev_a, len(ids)), np.bincount(inv, dev_b, len(ids))
    w = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=n_boot)
    ta, tb = w @ da, w @ db
    out = (db.sum() / da.sum() - 1, tb / ta - 1)
    return (*out, (da.sum(), db.sum(), ta, tb)) if totals else out


def _summary(point, draws) -> dict:
    return {"delta_pct": 100 * point, "lo": 100 * np.percentile(draws, 2.5), "hi": 100 * np.percentile(draws, 97.5),
            "p_better": float((draws < 0).mean())}


def run_uncertainty(cfg: dict, pairs: list[tuple[str, str]], strata_for: list[str], baseline: str | None,
                    name: str, block_km: int = 50, n_boot: int = 2000, seed: int = 0) -> Path:
    sel = cfg["selection"]
    year_sets = {"all": list(cfg["backtest_years"]), "search": list(sel["search_years"]),
                 "holdout": list(sel["holdout_years"])}
    out = Path(cfg["output_dir"]).parent / "experiments" / "uncertainty" / name
    out.mkdir(parents=True, exist_ok=True)
    src = Sources(Path(cfg["output_dir"]).parent / "experiments" / "preds", cfg["data_dir"])
    grid = Grid(cfg, block_km)
    rng = np.random.default_rng(seed)

    rows = []
    for a, b in pairs:
        for ys_name, ys in year_sets.items():
            draws = []
            for sp in cfg["species"]:
                pa, pb = src.get(a, sp), src.get(b, sp)
                if pa is None or pb is None:
                    continue
                m = _paired(pa, pb, ys)
                blk = grid.blocks(sp, m["cell_id"].to_numpy())
                point, d, tot = _boot(blk, cell_deviance(m["y_a"].to_numpy(), m["p_a"].to_numpy()),
                                      cell_deviance(m["y_b"].to_numpy(), m["p_b"].to_numpy()), n_boot, rng, True)
                n_years = m["year"].nunique()
                draws.append((point, d, *(t / n_years for t in tot)))
                rows.append({"a": src.label(a), "b": src.label(b), "species": sp, "years": ys_name,
                             **_summary(point, d), "n_blocks": len(np.unique(blk)), "records": int(m["y_a"].sum())})
            if draws:
                rows.append({"a": src.label(a), "b": src.label(b), "species": "mean", "years": ys_name,
                             **_summary(np.mean([x[0] for x in draws]), np.mean([x[1] for x in draws], axis=0)),
                             "n_species": len(draws)})
                ka, kb = sum(x[2] for x in draws), sum(x[3] for x in draws)
                ta, tb = sum(x[4] for x in draws), sum(x[5] for x in draws)
                n = len(draws)
                rows.append({"a": src.label(a), "b": src.label(b), "species": "contest", "years": ys_name,
                             **_summary(kb / ka - 1, tb / ta - 1), "n_species": n,
                             "score_a": ka / n, "score_b": kb / n, "diff": (kb - ka) / n,
                             "diff_lo": np.percentile((tb - ta) / n, 2.5), "diff_hi": np.percentile((tb - ta) / n, 97.5)})
        log(f"{src.label(a)} -> {src.label(b)}: done")
    pd.DataFrame(rows).to_csv(out / "intervals.csv", index=False)

    if strata_for:
        srows = []
        for sp in cfg["species"]:
            base = src.get(baseline, sp) if baseline else None
            for s in strata_for:
                p = src.get(s, sp)
                if p is None:
                    continue
                n_years = p["year"].nunique()
                st = grid.strata(sp, p["cell_id"].to_numpy(), p["year"].to_numpy(), p["y"].to_numpy())
                dev = cell_deviance(p["y"].to_numpy(), p["p"].to_numpy())
                if base is not None:
                    m = _paired(base, p, year_sets["all"])
                    m_st = grid.strata(sp, m["cell_id"].to_numpy(), m["year"].to_numpy(), m["y_a"].to_numpy())
                    blk = grid.blocks(sp, m["cell_id"].to_numpy())
                    da = cell_deviance(m["y_a"].to_numpy(), m["p_a"].to_numpy())
                    db = cell_deviance(m["y_b"].to_numpy(), m["p_b"].to_numpy())
                for k in STRATA:
                    i = st == k
                    r = {"source": src.label(s), "species": sp, "stratum": k, "cell_years": int(i.sum()),
                         "records": int(p["y"].to_numpy()[i].sum()),
                         "record_rate": float(p["y"].to_numpy()[i].mean()) if i.any() else np.nan,
                         "mean_p": float(p["p"].to_numpy()[i].mean()) if i.any() else np.nan,
                         "deviance": dev[i].sum() / n_years, "share": dev[i].sum() / dev.sum()}
                    if base is not None and s != baseline:
                        j = m_st == k
                        if j.any() and da[j].sum() > 0:
                            point, d = _boot(blk[j], da[j], db[j], n_boot, rng)
                            r.update({"baseline": src.label(baseline), "baseline_deviance": da[j].sum() / n_years,
                                      **_summary(point, d)})
                    srows.append(r)
        pd.DataFrame(srows).to_csv(out / "strata.csv", index=False)
    log(f"Wrote {out}")
    return out

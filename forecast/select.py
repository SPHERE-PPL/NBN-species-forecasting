"""Per-species feature-group selection: greedy stepwise search with a held-out check.

    python -m forecast select -c configs/select_hgb.yaml

For each species, starting from `selection.start_groups`, every round tries adding each
candidate group that is out and dropping each group that is in. Each try is a full
rolling backtest over `selection.search_years` with one model for that species. The best
try is kept only if it lowers the species' mean deviance by at least `min_gain_pct` percent
AND lowers it in at least `min_years_better` of the search years; otherwise the search
stops. The chosen set is then scored on `selection.holdout_years`, which the search never
saw, against the start set; it is adopted only if it is better there too.

The feature panel is built once with every candidate group, so a try only refits the model
on a subset of columns. Tries within a round run in parallel (`n_jobs` processes with
`threads_per_job` threads each).

With `selection.pooled_groups`, a pooled model (one model for all species, using those
groups) is also scored on the same years. Each species then keeps its own model only if
that beat the pooled model on the search years; the others use the pooled model, which still
trains on every species. This choice also uses only the search years.

Writes outputs/selection/<run_name>/: search_log.csv (every try), selection.yaml (per
species: start and chosen sets, search and holdout scores, adopted or not), and a run config
(selection.write_config) that `python -m forecast run` can use.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed

from .config import REPO_ROOT
from .evaluate import binomial_deviance
from .models import make_model
from .evaluate import score_predictions
from .pipeline import POOLED, columns_for_groups, fit_predict, log, prepare


def pooled_scores(cfg, panel, groups, years) -> pd.DataFrame:
    """Deviance per species (rows) and year (columns) of one pooled model using `groups`."""
    pcfg = {**cfg, "model": {**cfg["model"], "pooled": True},
            "features": {**cfg["features"], "per_species": {}}}
    panel.columns[POOLED] = columns_for_groups(panel.X.columns, groups, pcfg)
    pred = pd.concat([fit_predict(pcfg, panel, T - 1, T) for T in years], ignore_index=True)
    return score_predictions(pred).pivot(index="species", columns="year", values="deviance")


def _backtest(X, y, year, is_target, cols, years, cfg, threads, keep_p=False):
    """Deviance per year for one species using only columns `cols` (indices into X).
    With keep_p, also the predicted probability of every target cell, one array per year."""
    from threadpoolctl import threadpool_limits

    rule = cfg["train_regions"]
    region_ok = {"all": np.ones_like(is_target), "target": is_target, "exclude_target": ~is_target}[rule]
    out, ps = [], []
    with threadpool_limits(threads):
        for T in years:
            tr = (year >= cfg["train_start"]) & (year <= T - 1) & (y >= 0) & region_ok
            te = (year == T) & is_target
            model = make_model(cfg["model"], cfg["seed"])
            model.fit(X[np.ix_(tr, cols)], y[tr], None, None)
            p = np.clip(model.predict(X[np.ix_(te, cols)], None), *cfg["clip"])
            out.append(binomial_deviance(y[te], p))
            ps.append(p.astype(np.float32))
    return (out, ps) if keep_p else out


class SpeciesSearch:
    """Data and cached scores for one species."""

    def __init__(self, sp, panel, cfg):
        sel = cfg["selection"]
        m = (panel.meta["species"] == sp).to_numpy()
        self.sp, self.cfg, self.sel = sp, cfg, sel
        self.X = panel.X.to_numpy(np.float32)[m]
        self.y = panel.y[m]
        self.year = panel.meta["year"].to_numpy()[m]
        self.is_target = panel.meta["is_target"].to_numpy()[m]
        self.cell = panel.meta["cell_id"].to_numpy()[m]
        self.col_group = np.array([c.split("__", 1)[0] for c in panel.X.columns])
        self.cache: dict[tuple, list[float]] = {}

    def cols(self, groups):
        return np.flatnonzero(np.isin(self.col_group, list(groups)))

    def score(self, sets, years, pool):
        """Deviance per year for each group set (cached), evaluating the new ones in parallel."""
        keys = [(tuple(sorted(g)), tuple(years)) for g in sets]
        todo = list(dict.fromkeys(k for k in keys if k not in self.cache))
        res = pool(delayed(_backtest)(self.X, self.y, self.year, self.is_target, self.cols(g), list(yrs),
                                      self.cfg, self.sel["threads_per_job"]) for g, yrs in todo)
        self.cache.update(zip(todo, res))
        return [self.cache[k] for k in keys]

    def predictions(self, sets, years, pool):
        """Like score, but not cached and also returning the target-cell predictions: per set,
        (deviance per year, DataFrame year / cell_id / y / p)."""
        res = pool(delayed(_backtest)(self.X, self.y, self.year, self.is_target, self.cols(g), list(years),
                                      self.cfg, self.sel["threads_per_job"], True) for g in sets)
        out = []
        for g, (devs, ps) in zip(sets, res):
            self.cache[(tuple(sorted(g)), tuple(years))] = devs
            te = [(self.year == T) & self.is_target for T in years]
            out.append((devs, pd.DataFrame({
                "year": np.concatenate([np.full(m.sum(), T, np.int16) for T, m in zip(years, te)]),
                "cell_id": np.concatenate([self.cell[m] for m in te]),
                "y": np.concatenate([self.y[m] for m in te]).astype(np.int8),
                "p": np.concatenate(ps)})))
        return out


def search_species(ss: SpeciesSearch, pool, log_rows: list) -> dict:
    sel = ss.sel
    years = sel["search_years"]
    cand = list(sel["candidate_groups"])
    current = [g for g in sel["start_groups"] if g in cand]
    (cur,) = ss.score([current], years, pool)
    log_rows.append(dict(species=ss.sp, round=0, move="start", groups="+".join(current),
                         **{f"dev_{y}": d for y, d in zip(years, cur)}, mean=np.mean(cur),
                         gain_pct=0.0, years_better=0, accepted=True))
    for rnd in range(1, sel["max_rounds"] + 1):
        moves = [("add", g) for g in cand if g not in current]
        moves += [("drop", g) for g in current if len(current) > 1]
        sets = [current + [g] if op == "add" else [x for x in current if x != g] for op, g in moves]
        scores = ss.score(sets, years, pool)
        best = None
        for (op, g), s, devs in zip(moves, sets, scores):
            gain = 100 * (np.mean(cur) - np.mean(devs)) / np.mean(cur)
            better = int(sum(d < c for d, c in zip(devs, cur)))
            ok = gain >= sel["min_gain_pct"] and better >= sel["min_years_better"]
            log_rows.append(dict(species=ss.sp, round=rnd, move=f"{op} {g}", groups="+".join(s),
                                 **{f"dev_{y}": d for y, d in zip(years, devs)}, mean=np.mean(devs),
                                 gain_pct=gain, years_better=better, accepted=False))
            if ok and (best is None or gain > best[0]):
                best = (gain, s, devs, len(log_rows) - 1)
        if best is None:
            break
        log_rows[best[3]]["accepted"] = True
        _, current, cur, _ = best
        log(f"  {ss.sp} round {rnd}: {log_rows[best[3]]['move']} -> {np.mean(cur):.1f} ({best[0]:+.2f}%)")

    start = [g for g in sel["start_groups"] if g in cand]
    hold = sel["holdout_years"]
    h_start, h_sel = ss.score([start, current], hold, pool)
    adopted = sorted(current) != sorted(start) and np.mean(h_sel) < np.mean(h_start)
    return {
        "start": start,
        "selected": current,
        "adopted": bool(adopted),
        "use": current if adopted else start,
        "search_mean": {"start": float(np.mean(ss.cache[(tuple(sorted(start)), tuple(years))])),
                        "selected": float(np.mean(cur))},
        "search": {"start": [float(x) for x in ss.cache[(tuple(sorted(start)), tuple(years))]],
                   "selected": [float(x) for x in cur]},
        "holdout": {"start": [float(x) for x in h_start], "selected": [float(x) for x in h_sel]},
        "holdout_mean": {"start": float(np.mean(h_start)), "selected": float(np.mean(h_sel))},
    }


def run_selection(cfg: dict) -> Path:
    sel = cfg["selection"]
    cfg = {**cfg, "model": {**cfg["model"], "pooled": False},
           "backtest_years": sorted(set(sel["search_years"]) | set(sel["holdout_years"]))}
    if cfg["negative_sample_rate"] < 1:
        raise ValueError("selection does not support negative_sample_rate < 1")
    out = Path(cfg["output_dir"]).parent / "selection" / cfg["run_name"]
    out.mkdir(parents=True, exist_ok=True)
    pooled_groups = sel.get("pooled_groups")
    groups = list(dict.fromkeys([*sel["candidate_groups"], *sel["start_groups"], *(pooled_groups or [])]))
    log(f"Selection '{cfg['run_name']}': {len(cfg['species'])} species, {len(sel['candidate_groups'])} "
        f"candidate groups, search {sel['search_years']}, holdout {sel['holdout_years']}")

    results, log_rows = {}, []
    with Parallel(n_jobs=sel["n_jobs"]) as pool:
        for panel in prepare(cfg, groups=groups):
            log(f"Panel {panel.resolution} km: {len(panel.X):,} rows x {panel.X.shape[1]} features")
            if pooled_groups:
                t0 = time.time()
                ps = pooled_scores(cfg, panel, pooled_groups, cfg["backtest_years"])
                log(f"Pooled model ({'+'.join(pooled_groups)}) scored in {time.time() - t0:.0f}s")
            for sp in panel.species:
                t0 = time.time()
                ss = SpeciesSearch(sp, panel, cfg)
                results[sp] = search_species(ss, pool, log_rows)
                r = results[sp]
                if pooled_groups:
                    # Own model or the pooled one: decided on the search years only.
                    own = r["search"]["selected" if r["adopted"] else "start"]
                    pooled = [float(ps.loc[sp, y]) for y in sel["search_years"]]
                    r["pooled"] = {"search": pooled,
                                   "holdout": [float(ps.loc[sp, y]) for y in sel["holdout_years"]]}
                    r["own_model"] = bool(np.mean(own) < np.mean(pooled))
                    log(f"{sp}: search own {np.mean(own):.1f} vs pooled {np.mean(pooled):.1f} -> "
                        f"{'own model' if r['own_model'] else 'pooled model'}")
                log(f"{sp}: {'+'.join(r['selected'])} | holdout {r['holdout_mean']['start']:.1f} -> "
                    f"{r['holdout_mean']['selected']:.1f} | {'ADOPTED' if r['adopted'] else 'kept start set'} "
                    f"({len(ss.cache)} backtests, {time.time() - t0:.0f}s)")
                pd.DataFrame(log_rows).to_csv(out / "search_log.csv", index=False)

    with open(out / "selection.yaml", "w") as f:
        yaml.safe_dump({"selection": sel, "model": {k: cfg["model"][k] for k in ("name", "params") if k in cfg["model"]},
                        "species": results}, f, sort_keys=False)

    model = {k: cfg["model"][k] for k in ("name", "params") if k in cfg["model"]}
    if pooled_groups:
        run_cfg = {"run_name": cfg["run_name"], "model": {**model, "pooled": True},
                   "features": {"groups": list(pooled_groups),
                                "per_species": {sp: r["use"] for sp, r in results.items() if r["own_model"]}}}
    else:
        run_cfg = {"run_name": cfg["run_name"], "model": {**model, "pooled": False},
                   "features": {"groups": list(sel["start_groups"]),
                                "per_species": {sp: r["use"] for sp, r in results.items()}}}
    path = Path(sel.get("write_config") or out / "run_config.yaml")
    path = path if path.is_absolute() else REPO_ROOT / path
    with open(path, "w") as f:
        f.write(f"# Written by `python -m forecast select` ({out.relative_to(REPO_ROOT)}).\n"
                "# Per-species feature groups; species whose chosen set did not beat the start set on\n"
                "# the holdout years keep the start set. With selection.pooled_groups, a species gets\n"
                "# its own model only if that beat the pooled model on the search years.\n")
        yaml.safe_dump(run_cfg, f, sort_keys=False)
    log(f"Wrote {out / 'selection.yaml'}, {out / 'search_log.csv'} and {path}")
    return out

"""Every evaluated (model, feature set, species, year) -> deviance, gathered in one table.

Sources:
- runs (outputs/runs/*): each species' groups follow the run config (features.per_species,
  else features.groups; `species` one-hot is not counted as a group);
- feature searches (outputs/selection/*/search_log.csv and selection.yaml);
- extra evaluations (outputs/experiments/*.csv), written by `python -m forecast evaluate`.

    python -m forecast evaluate -c configs/select_hgb_mixed.yaml --species Lutra_lutra \
        --groups hist+nbr+rivers --neighbours

evaluates one set (and, with --neighbours, every set one group away from it) with one model
per species on `backtest_years`, and appends the scores to outputs/experiments/evaluate.csv,
so the dashboard's Experiments tab can show them.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

COLUMNS = ["source", "model", "pooled", "species", "groups", "year", "deviance"]
NOT_GROUPS = {"species"}          # one-hot species id: part of every pooled model, not a choice


def model_label(model: dict) -> str:
    """Model name plus its non-default params, so runs with different settings stay apart."""
    params = dict(model.get("params") or {})
    for opt in ("recency_half_life", "detection"):           # model options that change the fit
        if model.get(opt):
            params[opt] = model[opt]
    return model["name"] + (" " + json.dumps(params, sort_keys=True, separators=(",", ":")) if params else "")


def _key(groups) -> str:
    return "+".join(sorted(g for g in groups if g not in NOT_GROUPS))


def run_groups(d: Path, cfg: dict) -> dict:
    """Groups each species' model actually used, from the run's saved columns (so groups removed
    with features.exclude do not count). Key "_pooled" is the pooled model's."""
    def groups_of(cols):
        return _key(dict.fromkeys(c.split("__", 1)[0] for c in cols))
    by_sp = d / "features_by_species.yaml"
    out = {}
    if by_sp.exists():
        out = {sp: groups_of(cols) for sp, cols in yaml.safe_load(by_sp.read_text()).items()}
    if "_pooled" not in out and (d / "features.txt").exists():
        cols = (d / "features.txt").read_text().split()
        if cfg["features"].get("per_species"):          # pooled model's columns are not saved separately
            cols = [c for c in cols if c.split("__", 1)[0] in cfg["features"]["groups"]]
        out["_pooled"] = groups_of(cols)
    return out


def _from_runs(runs_dir: Path) -> list[pd.DataFrame]:
    out = []
    for d in sorted(p for p in runs_dir.glob("*") if (p / "backtest_scores.csv").exists()):
        cfg = yaml.safe_load((d / "config.yaml").read_text())
        model = cfg["model"]
        if model["name"] == "prevalence":
            continue
        per_sp = cfg["features"].get("per_species") or {}
        scores = pd.read_csv(d / "backtest_scores.csv")
        own = scores["species"].map(lambda s: s in per_sp or not model.get("pooled", True))
        used = run_groups(d, cfg)
        groups = scores["species"].map(lambda s: used.get(s, used.get("_pooled", "")))
        out.append(pd.DataFrame({
            "source": f"run:{d.name}", "model": model_label(model), "pooled": ~own,
            "species": scores["species"], "groups": groups, "year": scores["year"], "deviance": scores["deviance"],
        }))
    return out


def _from_selections(sel_dir: Path) -> list[pd.DataFrame]:
    out = []
    for d in sorted(p for p in sel_dir.glob("*") if (p / "search_log.csv").exists()):
        info = yaml.safe_load((d / "selection.yaml").read_text()) if (d / "selection.yaml").exists() else {}
        model = model_label(info.get("model") or {"name": "hgb"})
        log = pd.read_csv(d / "search_log.csv")
        dev_cols = [c for c in log.columns if c.startswith("dev_")]
        long = log.melt(id_vars=["species", "groups"], value_vars=dev_cols, var_name="year", value_name="deviance")
        long["year"] = long["year"].str[4:].astype(int)
        long["groups"] = long["groups"].map(lambda g: _key(g.split("+")))
        rows = [long]
        sel = info.get("selection") or {}
        for sp, r in (info.get("species") or {}).items():           # holdout scores of start / chosen sets
            for which in ("start", "selected"):
                for y, v in zip(sel.get("holdout_years", []), r["holdout"][which]):
                    rows.append(pd.DataFrame([{"species": sp, "groups": _key(r[which]), "year": y, "deviance": v}]))
        df = pd.concat(rows, ignore_index=True)
        out.append(df.assign(source=f"search:{d.name}", model=model, pooled=False))
    return out


def _from_extra(exp_dir: Path) -> list[pd.DataFrame]:
    """Evaluation tables in outputs/experiments; other CSVs there (e.g. nested_selection.csv) are skipped."""
    tables = (pd.read_csv(f) for f in sorted(exp_dir.glob("*.csv")))
    return [t.assign(groups=t["groups"].map(lambda g: _key(g.split("+"))))
            for t in tables if set(COLUMNS) <= set(t.columns)]


def collect(output_root: str | Path) -> pd.DataFrame:
    """All evaluations; one row per (model, pooled, species, groups, year), first source wins."""
    root = Path(output_root)
    parts = _from_runs(root / "runs") + _from_selections(root / "selection") + _from_extra(root / "experiments")
    if not parts:
        return pd.DataFrame(columns=COLUMNS)
    df = pd.concat(parts, ignore_index=True)[COLUMNS]
    df["pooled"] = df["pooled"].astype(bool)
    return df.drop_duplicates(["model", "pooled", "species", "groups", "year"]).reset_index(drop=True)


def run_registry(runs_dir: str | Path) -> list[dict]:
    """One entry per run: model, pooled, feature groups (per species where they differ)."""
    out = []
    for d in sorted(p for p in Path(runs_dir).glob("*") if (p / "config.yaml").exists()):
        cfg = yaml.safe_load((d / "config.yaml").read_text())
        used = run_groups(d, cfg)
        pooled = bool(cfg["model"].get("pooled", True))
        per_sp = cfg["features"].get("per_species") or {}
        out.append({
            "name": d.name,
            "model": model_label(cfg["model"]),
            "pooled": pooled,
            "groups": [g for g in used.get("_pooled", "").split("+") if g],
            "per_species": {sp: g.split("+") for sp, g in used.items() if sp != "_pooled" and (sp in per_sp or not pooled)},
            "exclude": cfg["features"].get("exclude") or [],
            "train_start": cfg.get("train_start"),
        })
    return out


# ------------------------------------------------------------------ evaluate CLI

def _save_preds(path: Path, frames: list[pd.DataFrame]) -> None:
    """Add these group sets' predictions to path, replacing earlier rows of the same sets."""
    new = pd.concat(frames, ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        old = pd.read_parquet(path)
        new = pd.concat([old[~old["groups"].isin(set(new["groups"]))], new], ignore_index=True)
    new[["groups", "year", "cell_id", "y", "p"]].to_parquet(path, index=False)


def evaluate(cfg: dict, species: list[str], sets: list[list[str]], neighbours: bool, candidates: list[str],
             save_preds: bool = False) -> Path:
    """Backtest group sets with one model per species and append them to outputs/experiments/evaluate.csv.
    With save_preds, also keep every target cell's prediction in outputs/experiments/preds/<species>.parquet
    (columns groups, year, cell_id, y, p), which `python -m forecast uncertainty` reads."""
    from joblib import Parallel

    from .pipeline import log, prepare
    from .select import SpeciesSearch

    sel = cfg["selection"]
    cfg = {**cfg, "model": {**cfg["model"], "pooled": False}}
    years = list(cfg["backtest_years"])
    todo = {}
    for sp in species:
        want = [list(s) for s in sets]
        if neighbours:
            for s in sets:
                want += [s + [g] for g in candidates if g not in s] + [[x for x in s if x != g] for g in s if len(s) > 1]
        todo[sp] = want
    groups = list(dict.fromkeys([*candidates, *(g for s in sets for g in s)]))
    out = Path(cfg["output_dir"]).parent / "experiments" / "evaluate.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with Parallel(n_jobs=sel["n_jobs"]) as pool:
        for panel in prepare({**cfg, "species": species}, groups=groups):
            for sp in panel.species:
                ss = SpeciesSearch(sp, panel, cfg)
                if save_preds:
                    both = ss.predictions(todo[sp], years, pool)
                    res = [devs for devs, _ in both]
                    _save_preds(out.parent / "preds" / f"{sp}.parquet",
                                [pr.assign(groups=_key(s)) for s, (_, pr) in zip(todo[sp], both)])
                else:
                    res = ss.score(todo[sp], years, pool)
                for s, devs in zip(todo[sp], res):
                    rows += [{"source": "evaluate", "model": model_label(cfg["model"]), "pooled": False, "species": sp,
                              "groups": _key(s), "year": y, "deviance": d} for y, d in zip(years, devs)]
                log(f"{sp}: {len(todo[sp])} sets x {len(years)} years")
    new = pd.DataFrame(rows, columns=COLUMNS)
    if out.exists():
        new = pd.concat([pd.read_csv(out), new], ignore_index=True)
    new.drop_duplicates(["model", "pooled", "species", "groups", "year"], keep="last").to_csv(out, index=False)
    log(f"Wrote {out}")
    return out

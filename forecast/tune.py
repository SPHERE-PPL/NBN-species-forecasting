"""Random search over model settings, chosen on the search years, checked on the holdout years.

    python -m forecast tune -c configs/tune_hgb.yaml

Each trial is one setting of `tune.space` (one value drawn per key; keys starting with
`model.` set model options such as recency_half_life, the rest are model params). Trial 0 is
the config's own model, as the reference. Every trial is a full rolling backtest over
`selection.search_years` with the config's features and pooling. The best trial on those
years is then scored on `selection.holdout_years` next to the reference, so the gain can be
checked on years the search never saw.

Writes outputs/tuning/<run_name>/: trials.csv (every trial, mean deviance per year) and
best.yaml, plus a run config (tune.write_config) with the best settings.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .config import REPO_ROOT
from .evaluate import score_predictions
from .pipeline import fit_predict, log, prepare


def _apply(cfg: dict, trial: dict) -> dict:
    model = {**cfg["model"], "params": {**(cfg["model"].get("params") or {})}}
    for k, v in trial.items():
        if k.startswith("model."):
            model[k[6:]] = v
        else:
            model["params"][k] = v
    return {**cfg, "model": model}


def backtest_means(cfg: dict, panels, years) -> dict[int, float]:
    """Contest score (mean deviance over species) per year."""
    pred = pd.concat([fit_predict(cfg, p, T - 1, T) for T in years for p in panels], ignore_index=True)
    s = score_predictions(pred)
    return s.groupby("year")["deviance"].mean().to_dict()


def run_tuning(cfg: dict) -> Path:
    t = cfg["tune"]
    sel = cfg["selection"]
    search, hold = list(sel["search_years"]), list(sel["holdout_years"])
    out = Path(cfg["output_dir"]).parent / "tuning" / cfg["run_name"]
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(t.get("seed", 0))
    space = t["space"]
    trials = [{}]
    seen = {"{}"}
    while len(trials) < t["n_trials"] + 1:
        tr = {k: v[rng.integers(len(v))] for k, v in space.items()}
        key = json.dumps(tr, sort_keys=True)
        if key not in seen:
            seen.add(key)
            trials.append(tr)

    panels = prepare(cfg)
    log(f"Tuning '{cfg['run_name']}': {len(trials)} trials on {search}, best checked on {hold}")
    rows = []
    for i, tr in enumerate(trials):
        t0 = time.time()
        sc = backtest_means(_apply(cfg, tr), panels, search)
        rows.append({"trial": i, "settings": json.dumps(tr, sort_keys=True), **{f"dev_{y}": sc[y] for y in search},
                     "mean": float(np.mean([sc[y] for y in search]))})
        pd.DataFrame(rows).to_csv(out / "trials.csv", index=False)
        log(f"  trial {i:2d}: {rows[-1]['mean']:.2f}  {tr or '(reference)'}  ({time.time() - t0:.0f}s)")

    df = pd.DataFrame(rows)
    best = int(df.loc[df["mean"].idxmin(), "trial"])
    hold_ref = backtest_means(_apply(cfg, trials[0]), panels, hold)
    hold_best = backtest_means(_apply(cfg, trials[best]), panels, hold) if best else hold_ref
    res = {
        "best_trial": best,
        "best_settings": trials[best],
        "search": {"reference": float(df.loc[0, "mean"]), "best": float(df.loc[best, "mean"])},
        "holdout": {"reference": float(np.mean(list(hold_ref.values()))), "best": float(np.mean(list(hold_best.values())))},
        "holdout_by_year": {"reference": {int(k): float(v) for k, v in hold_ref.items()},
                            "best": {int(k): float(v) for k, v in hold_best.items()}},
    }
    res["adopted"] = bool(best and res["holdout"]["best"] < res["holdout"]["reference"])
    with open(out / "best.yaml", "w") as f:
        yaml.safe_dump(res, f, sort_keys=False)
    log(f"Best trial {best}: search {res['search']['reference']:.2f} -> {res['search']['best']:.2f}, "
        f"holdout {res['holdout']['reference']:.2f} -> {res['holdout']['best']:.2f} "
        f"({'ADOPTED' if res['adopted'] else 'kept reference'})")

    if t.get("write_config"):
        m = _apply(cfg, trials[best] if res["adopted"] else {})["model"]
        run_cfg = {"run_name": t.get("run_name_out", cfg["run_name"]), "features": {"groups": cfg["features"]["groups"],
                   "per_species": cfg["features"].get("per_species") or {}}, "model": m}
        path = REPO_ROOT / t["write_config"]
        with open(path, "w") as f:
            f.write(f"# Written by `python -m forecast tune` ({out.relative_to(REPO_ROOT)}).\n")
            yaml.safe_dump(run_cfg, f, sort_keys=False)
        log(f"Wrote {path}")
    return out

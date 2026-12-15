"""Build a single self-contained HTML dashboard (no external libraries, works offline).

    python -m forecast dashboard            # all runs in outputs/runs -> outputs/dashboard.html

Data is packed compactly: probabilities as integers x 10,000 aligned to each region's
cell list, recorded cells as index lists. The page itself is forecast/dashboard_template.html.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import REPO_ROOT, SPECIES_REGIONS, SPECIES_RESOLUTION_KM, load_config
from .data import CLIMATE, LANDUSE, TERRAIN, data_options
from .eda_data import (cap_effects, cell_years, effort_series, env_nodes, env_profile, literature_csv, load_literature,
                       load_sources, monthly_counts, raw_summary, record_views, run_settings)
from .report import BASELINE, SHORT, data_summary, importance_by_group, load_runs, run_styles

TEMPLATE = Path(__file__).with_name("dashboard_template.html")
FRAMEWORK = Path(__file__).with_name("framework.yaml")
FW_STATUS = ("done", "partial", "running", "planned", "blocked", "dropped")
ENV_MAP_VARS = CLIMATE + LANDUSE + TERRAIN   # soil: topsoil (0-5 cm) layers are added below
P_SCALE = 10_000
# Modelled, scored and submitted on 10 km cells (issue SPHERE-PPL/NBN-species-forecasting#2).
TEN_KM = [sp for sp, km in SPECIES_RESOLUTION_KM.items() if km == 10]


def _sig(a: np.ndarray, digits: int = 4) -> list:
    """Round to `digits` significant figures; NaN -> None (JSON null)."""
    out = []
    for v in a:
        if v is None or not np.isfinite(v):
            out.append(None)
        else:
            out.append(float(f"{v:.{digits}g}"))
    return out


def experiments_payload(run_dirs) -> dict:
    """Every evaluated (model, feature set, species) with its deviance per year, the feature groups
    with a one-line description, and the run registry, for the Experiments tab."""
    from .experiments import collect, run_registry
    from .features import FEATURE_GROUPS

    root = Path(run_dirs[0]).resolve().parent.parent if run_dirs else REPO_ROOT / "outputs"
    ev = collect(root)
    models = sorted(ev[["model", "pooled"]].drop_duplicates().itertuples(index=False, name=None))
    m_idx = {m: i for i, m in enumerate(models)}
    sp_idx = {sp: i for i, sp in enumerate(SPECIES_REGIONS)}
    evals = []
    for (model, pooled, sp, groups), g in ev.groupby(["model", "pooled", "species", "groups"], sort=False):
        if sp not in sp_idx:
            continue
        evals.append([m_idx[(model, pooled)], sp_idx[sp], groups,
                      {str(int(y)): round(float(d), 3) for y, d in zip(g["year"], g["deviance"])},
                      sorted(set(g["source"]))])
    sel = load_config()["selection"]
    doc = lambda fn: ((fn.__doc__ or "").strip().split("\n\n")[0]).replace("\n", " ").replace("    ", " ")
    return {
        "models": [{"label": m, "pooled": bool(p)} for m, p in models],
        "groups": [[g, " ".join(doc(fn).split())] for g, fn in FEATURE_GROUPS.items() if g != "species"],
        "start": list(sel["start_groups"]),
        "search_years": list(sel["search_years"]),
        "holdout_years": list(sel["holdout_years"]),
        "evals": evals,
        "registry": run_registry(root / "runs"),
        **uncertainty_payload(root / "experiments" / "uncertainty"),
    }


def uncertainty_payload(unc: Path) -> dict:
    """Block-bootstrap intervals and history strata from `python -m forecast uncertainty`
    (outputs/experiments/uncertainty/<name>/), for the Features tab."""
    intervals = []
    for f in sorted(unc.glob("*/intervals.csv")):
        d = pd.read_csv(f)
        intervals += [[f.parent.name, r.a, r.b, r.species, r.years, round(r.delta_pct, 2), round(r.lo, 2), round(r.hi, 2)]
                      for r in d.itertuples()]
    strata = []
    f = unc / "final" / "strata.csv"
    if f.exists():
        d = pd.read_csv(f)
        cols = ["source", "species", "stratum", "cell_years", "records", "record_rate", "mean_p", "share",
                "baseline", "delta_pct", "lo", "hi"]
        strata = json.loads(d[[c for c in cols if c in d]].round(4).to_json(orient="records"))
    return {"intervals": intervals, "strata": strata}


def framework_payload(literature: list[dict]) -> dict:
    """forecast/framework.yaml (Pipeline › SDM framework and the Features tab), checked: every ref
    is a literature id, every status is known, and every `done` item's groups exist."""
    import yaml

    from .features import FEATURE_GROUPS

    fw = yaml.safe_load(FRAMEWORK.read_text(encoding="utf-8"))
    ids = {e["id"] for e in literature}
    problems = []

    def check(where, d):
        if d.get("status") and d["status"] not in FW_STATUS:
            problems.append(f"{where}: status {d['status']!r} is not one of {FW_STATUS}")
        refs = [*(d.get("refs") or []), *(d.get("basis_refs") or []), *(d.get("species_refs") or [])]
        problems.extend(f"{where}: unknown literature id {r!r}" for r in refs if r not in ids)

    for st in fw["steps"]:
        check(f"step {st['id']}", st)
        for t in st.get("tiles") or []:
            check(f"step {st['id']} / {t['title']}", t)
    item_keys = {"name", "groups", "status", "external", "priority", "note", "refs"}
    for d in fw["directions"]:
        for it in d["items"]:
            check(f"direction {d['id']} / {it['name']}", it)
            if set(it) - item_keys:   # usually an unquoted comma inside a {name: ...} flow mapping
                problems.append(f"direction {d['id']} / {it['name']}: unknown keys {sorted(set(it) - item_keys)}")
            missing = [g for g in it.get("groups") or [] if g not in FEATURE_GROUPS]
            if missing and it.get("status") == "done":
                problems.append(f"direction {d['id']} / {it['name']}: groups {missing} are not in forecast/features.py")
    for e in fw["experiments"]:
        check(f"experiment {e['id']}", e)
    dirs = {d["id"] for d in fw["directions"]}
    for step in fw["ablation"]["ladder"]:
        problems.extend(f"ablation: unknown group {g!r}" for g in step["groups"] if g not in FEATURE_GROUPS)
        if step.get("direction") not in dirs:
            problems.append(f"ablation: block {step['label']!r} needs a direction from {sorted(dirs)}")
    if problems:
        raise ValueError("forecast/framework.yaml:\n  " + "\n  ".join(problems))
    fw["built_groups"] = [g for g in FEATURE_GROUPS if g != "species"]
    return fw


def build_payload(run_dirs, data_dir: str) -> dict:
    runs = load_runs(run_dirs)
    fy = max((r.cfg.get("forecast_year", 2026) for r in runs), default=2026)
    summ = data_summary(data_dir, fy - 1)
    ds = summ["ds"]
    cells = ds.cells.copy()
    cells["col"] = (cells["grid_id"] - 1) % 132
    cells["row"] = (cells["grid_id"] - 1) // 132
    regions = summ["regions"]
    region_code = cells["region"].map({r: i for i, r in enumerate(regions)}).to_numpy()

    # Cells of each target region, in a fixed order that all per-cell arrays follow.
    region_cells = {r: np.flatnonzero(cells["region"].to_numpy() == r).tolist() for r in set(SPECIES_REGIONS.values())}
    # grid_id -> position within its target region's cell list
    region_pos = {r: pd.Series(np.arange(len(ix)), index=cells["grid_id"].to_numpy()[ix])
                  for r, ix in region_cells.items()}
    # 10 km species: the scored 10 km cells (block index = cell_10km - 1), from data.load_dataset.
    views = record_views(data_dir, fy - 1, ds, TEN_KM)
    target10 = {sp: views[sp]["10"]["target_blocks"] for sp in TEN_KM}

    def cell_list(sp):
        """Per-cell arrays of a species follow this order: cell_id -> position, and the cell count."""
        if sp in target10:
            b = np.asarray(target10[sp])
            return pd.Series(np.arange(len(b)), index=b + 1), len(b)
        reg = SPECIES_REGIONS[sp]
        return region_pos[reg], len(region_cells[reg])

    # ---- Data tab
    # The 10 km species' own record files (the v2 10 km files), as the run config names them.
    ten_km_files = {sp: ((data_options()["species_files"] or {}).get(sp) or {}).get("10km") for sp in TEN_KM}
    occ = ds.counts > 0
    years = summ["years"]
    species_data = {}
    for s, sp in enumerate(ds.species):
        n_years = occ[s].sum(1)
        idx = np.flatnonzero(n_years)
        last = np.array([years[np.flatnonzero(occ[s, i])[-1]] for i in idx])
        species_data[sp] = {
            "records": summ["records"][sp],
            "cells": summ["cells"][sp],
            "map": {"idx": idx.tolist(), "nyears": n_years[idx].tolist(), "last": last.tolist()},
            "total_records": int(ds.counts[s].sum()),
        }

    env_last = max(ds.env)
    soil_top = [c for c in ds.soil_cols if "0_5cm" in c]
    env_vars = ENV_MAP_VARS + soil_top
    dynamic = CLIMATE + LANDUSE
    env = {
        "year": env_last,
        "vars": env_vars,
        "dynamic": dynamic,
        "map": {v: _sig(ds.env[env_last][v].to_numpy(), 4) for v in env_vars},
        # Yearly means for the dynamic variables: UK and per region.
        "series": {
            v: {
                "UK": _sig(np.array([ds.env[y][v].mean() for y in sorted(ds.env)]), 4),
                **{r: _sig(np.array([ds.env[y][v][region_code == i].mean() for y in sorted(ds.env)]), 4)
                   for i, r in enumerate(regions)},
            }
            for v in dynamic
        },
        "years": sorted(ds.env),
    }

    # ---- Results tab
    styles = run_styles(runs)
    recorded = {}          # species -> year -> positions (within the species' cell list) recorded that year
    skipped = set()        # (run, species) with no predictions at the species' contest resolution
    out_runs = []
    for r in runs:
        entry = {
            "name": r.name,
            "model": r.cfg["model"]["name"],
            "pooled": bool(r.cfg["model"].get("pooled", True)),
            "baseline": r.name == BASELINE,
            "color_slot": None,
            "scores": [],
            "pred": {},
            "importance": None,
            "settings": run_settings(r.cfg),
        }
        if r.name in styles:
            entry["color_slot"] = list(styles).index(r.name)
        if r.scores is not None:
            entry["scores"] = r.scores[["species", "year", "deviance", "n_cells", "n_recorded", "mean_p", "auc"]] \
                .replace({np.nan: None}).to_dict(orient="records")
        frames = []
        if r.preds is not None:
            frames.append(r.preds)
        if r.forecast is not None:
            frames.append(r.forecast.assign(y=np.nan))
        for df in frames:
            for (sp, year), g in df.groupby(["species", "year"]):
                want = SPECIES_RESOLUTION_KM[sp]
                g = g[g["resolution"] == want]
                if g.empty:
                    skipped.add((r.name, sp))
                    continue
                pos, n = cell_list(sp)
                at = pos.reindex(g["cell_id"]).to_numpy(dtype=float)
                p = np.full(n, np.nan)
                ok = ~np.isnan(at)
                p[at[ok].astype(int)] = g["p"].to_numpy()[ok]
                entry["pred"].setdefault(sp, {})[str(int(year))] = [None if np.isnan(v) else int(round(v * P_SCALE)) for v in p]
                if "y" in g and g["y"].notna().all():
                    rec = sorted(at[ok & (g["y"].to_numpy() == 1)].astype(int).tolist())
                    recorded.setdefault(sp, {})[str(int(year))] = rec
        if r.importances is not None:
            col = "mean" if "mean" in r.importances else r.importances.columns[0]
            top = r.importances[col].nlargest(15)
            grp = importance_by_group(r.importances)[::-1]
            entry["importance"] = {"groups": [[k, float(v)] for k, v in grp.items()],
                                   "top": [[k, float(v)] for k, v in top.items()]}
        out_runs.append(entry)
    for name, sp in sorted(skipped):
        print(f"Note: {name} has no {SPECIES_RESOLUTION_KM[sp]} km predictions for {sp}; Results leaves them out.")

    return {
        "forecast_year": fy,
        "p_scale": P_SCALE,
        "species": list(SPECIES_REGIONS),
        "short": SHORT,
        "target": SPECIES_REGIONS,
        "regions": regions,
        "cells": {"grid_id": cells["grid_id"].tolist(), "row": cells["row"].tolist(), "col": cells["col"].tolist(),
                  "region": region_code.tolist()},
        "region_cells": region_cells,
        "years": years,
        "species_data": species_data,
        "env": env,
        "runs": out_runs,
        "recorded": recorded,
        "profile": {
            "cy": cell_years(ds),
            "env": env_nodes(ds, env_vars, dynamic),
            # All 26 organiser predictors (every soil depth), for the Predictors profile.
            "env_profile": env_profile(ds, TERRAIN + list(ds.soil_cols) + CLIMATE + LANDUSE),
            "months": monthly_counts(data_dir, ds.species, years[0], years[-1], files=ten_km_files),
            "views": views,
        },
        "bias": {
            "raw": raw_summary(data_dir, ds.species, years[0], years[-1]),
            "cap": cap_effects(data_dir, years[0], years[-1]),
            "effort": effort_series(ds, SPECIES_REGIONS),
        },
        "region_sizes": {r: int((cells["region"] == r).sum()) for r in regions},
        "ten_km": TEN_KM,
        "literature": (lit := load_literature()),
        "framework": framework_payload(lit),
        "sources": load_sources(data_dir),
        "experiments": experiments_payload([str(d) for d in run_dirs]),
    }


def build_dashboard(run_dirs, data_dir: str, out: Path) -> Path:
    payload = build_payload(run_dirs, data_dir)
    blob = json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    html = TEMPLATE.read_text(encoding="utf-8").replace("/*__DATA__*/null", blob)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    # One row per literature finding, for review outside the dashboard.
    literature_csv(payload["literature"], out.parent / "literature_evidence.csv", SHORT)
    return out

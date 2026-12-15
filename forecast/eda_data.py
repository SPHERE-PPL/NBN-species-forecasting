"""Extra dashboard data for the EDA views: Species profile, Pipeline and Literature.

Everything here is display data. It reads the Dataset built by `data.load_dataset()` and the
processed species files, and does not change how the pipeline models or scores.

- cell_years: which cells were recorded in which years, for the year-range maps.
- record_views: the 10 km species at 10 km and with every record at 5 km.
- env_nodes: environment layers every 5 years, quantised to one byte per cell.
- monthly_counts: records per year and month, for the seasonality chart.
- raw_summary: filtering funnel, coordinate precision and datasets, from the raw downloads.
- cap_effects: hotspots and the records-per-cell cap, from data/sampling_bias/.
- effort_series: occupied cells against the other species' cells (an effort proxy).
- load_literature: forecast/literature.yaml, the literature notes shown next to figures.
- run_settings: the config values the Pipeline tab shows for each run.

No 2026 data is used: years stop at the last label year (2025).
"""
from __future__ import annotations

import base64
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

LITERATURE = Path(__file__).with_name("literature.yaml")
SOURCES = Path(__file__).resolve().parent.parent / "data_sources.yaml"
NO_DATA_GROUPS = {"species", "trend"}    # one-hot species id and the year itself: no dataset behind them
ENV_NODE_STEP = 5      # environment layers kept every 5 years, plus the last year
NA_BYTE = 255          # quantised value used for a missing environment value


def cell_years(ds) -> dict:
    """Per species: parallel lists of cell index and year offset (from ds.year0) with a record."""
    out = {}
    for s, sp in enumerate(ds.species):
        cells, years = np.nonzero(ds.counts[s] > 0)
        out[sp] = {"c": cells.astype(int).tolist(), "y": years.astype(int).tolist()}
    return out


def _record_view(ds, s: int, keys: np.ndarray, target: np.ndarray) -> dict:
    """One species' records in `ds` for the profile page. `keys` is the map key of each cell:
    the 5 km cell index, or the 10 km block index (cell_10km - 1). `target` marks the target cells."""
    occ = ds.counts[s] > 0                                 # [C, Y]
    cells, years = np.nonzero(occ)
    ever = occ.any(1)
    return {
        "cy": {"c": keys[cells].astype(int).tolist(), "y": years.astype(int).tolist()},
        "total_records": int(ds.counts[s].sum()),
        "uk_records": ds.counts[s].sum(0).astype(int).tolist(),
        "target_cells": occ[target].sum(0).astype(int).tolist(),
        "ever_cells": int(ever.sum()),
        "ever_target": int((ever & target).sum()),
        "n_target": int(target.sum()),
    }


def record_views(data_dir: str | Path, last_year: int, ds5, species: list[str]) -> dict:
    """The other ways to view the 10 km species' records, both loaded by `data.load_dataset()`:

    - "10": the contest 10 km grid (the v2 10 km files); target cells follow the run's border rule.
    - "5all": 5 km cells with every record, including those only placed to a 10 km square
      (`max_uncertainty_5km: null`). The default 5 km view keeps records within 5 km.

    10 km keys are block indices, cell_10km - 1, which the page draws as 2 x 2 cells of 5 km.
    """
    from .data import data_options, load_dataset
    if not species:
        return {}
    opts = data_options()
    ds10 = load_dataset(data_dir, last_year, resolution=10, options=opts)
    ds_all = load_dataset(data_dir, last_year, resolution=5, options={**opts, "max_uncertainty_5km": None})
    if not (ds_all.cells["grid_id"].to_numpy() == ds5.cells["grid_id"].to_numpy()).all() or ds10.year0 != ds5.year0:
        raise ValueError("The 10 km and all-records datasets do not line up with the 5 km dataset")
    blocks = ds10.cells["cell_id"].to_numpy() - 1
    idx5 = np.arange(len(ds_all.cells))
    regions5 = ds_all.cells["region"].to_numpy()
    out = {}
    for sp in species:
        mask10 = ds10.target_mask[sp]
        out[sp] = {
            "10": _record_view(ds10, ds10.species.index(sp), blocks, mask10)
                  | {"target_blocks": blocks[mask10].astype(int).tolist(), "n_cells": int(len(ds10.cells)),
                     "border_rule": opts["grid_10km"]["border_rule"]},
            "5all": _record_view(ds_all, ds_all.species.index(sp), idx5, regions5 == ds_all.target_region[sp]),
        }
    return out


def env_nodes(ds, variables: list[str], dynamic: list[str]) -> dict:
    """Environment layers for the map: dynamic variables every few years, static ones once.

    Values are quantised to 0..254 between each variable's min and max over all kept years
    (255 = missing), then base64-encoded. The colour scale uses the 1st and 99th percentiles,
    so one year's map can be compared with another's.
    """
    years = sorted(ds.env)
    nodes = sorted(set(y for y in years if (y - years[0]) % ENV_NODE_STEP == 0) | {years[-1]})
    out = {"years": nodes, "vars": {}}
    for v in variables:
        static = v not in dynamic
        keep = [years[-1]] if static else nodes
        stack = np.stack([ds.env[y][v].to_numpy(dtype=float) for y in keep])
        finite = stack[np.isfinite(stack)]
        lo, hi = float(finite.min()), float(finite.max())
        c0, c1 = (float(x) for x in np.percentile(finite, [1, 99]))
        span = hi - lo or 1.0
        q = {}
        for y, row in zip(keep, stack):
            b = np.full(row.shape, NA_BYTE, dtype=np.uint8)
            ok = np.isfinite(row)
            b[ok] = np.clip(np.round((row[ok] - lo) / span * 254), 0, 254).astype(np.uint8)
            q["static" if static else str(y)] = base64.b64encode(b.tobytes()).decode("ascii")
        out["vars"][v] = {"static": static, "lo": lo, "hi": hi, "c0": c0, "c1": c1, "q": q}
    return out


def _spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 10:
        return None
    return float(pd.Series(a[ok]).rank().corr(pd.Series(b[ok]).rank()))


def env_profile(ds, variables: list[str], early=(1970, 1979), late=(2016, 2025)) -> dict:
    """How each organiser-provided predictor behaves over space and time, measured on the data.

    Per variable: in how many consecutive year pairs the map changes (0 = static), the share of
    cells missing, the temporal/spatial variation ratio (mean over cells of the across-year SD,
    divided by the SD across cells of each cell's mean), and the UK mean in an early and a late decade.
    Plus Spearman correlations between soil depths of one property and between the land-use pair.
    """
    years = sorted(ds.env)
    out = {"years": [years[0], years[-1]], "early": list(early), "late": list(late), "vars": {}}
    for v in variables:
        stack = np.stack([ds.env[y][v].to_numpy(dtype=float) for y in years])   # [Y, C]
        changes = sum(not np.allclose(stack[i], stack[i - 1], equal_nan=True) for i in range(1, len(years)))
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)   # cells missing in every year
            cell_mean = np.nanmean(stack, axis=0)
            temporal = float(np.nanmean(np.nanstd(stack, axis=0)))
            spatial = float(np.nanstd(cell_mean))
            ye = [i for i, y in enumerate(years) if early[0] <= y <= early[1]]
            yl = [i for i, y in enumerate(years) if late[0] <= y <= late[1]]
            m_early = float(np.nanmean(stack[ye])) if ye else None
            m_late = float(np.nanmean(stack[yl])) if yl else None
        last = stack[-1]
        fin = last[np.isfinite(last)]
        out["vars"][v] = {
            "changes": int(changes), "n_pairs": len(years) - 1,
            "missing": float(np.mean(~np.isfinite(last))),
            "ratio": round(temporal / spatial, 4) if spatial else 0.0,
            "early": _sig1(m_early), "late": _sig1(m_late),
            "p1": _sig1(float(np.percentile(fin, 1))), "p99": _sig1(float(np.percentile(fin, 99))),
        }
    last = ds.env[years[-1]]
    soil = [v for v in variables if v.endswith("_mean_1000")]
    depth_rho = {}
    for prop in sorted({v.split("_")[0] for v in soil}):
        cols = [v for v in soil if v.startswith(prop + "_")]
        pairs = [(a, b) for i, a in enumerate(cols) for b in cols[i + 1:]]
        depth_rho[prop] = [[a, b, _spearman(last[a].to_numpy(float), last[b].to_numpy(float))] for a, b in pairs]
    out["soil_depth_rho"] = depth_rho
    if {"anthrop_lu", "nature_lu"} <= set(variables):
        a, n = last["anthrop_lu"].to_numpy(float), last["nature_lu"].to_numpy(float)
        s = a + n
        out["landuse"] = {"rho": _spearman(a, n), "sum_median": float(np.nanmedian(s)), "sum_p25": float(np.nanpercentile(s, 25))}
    return out


def _sig1(v, digits: int = 4):
    return None if v is None or not np.isfinite(v) else float(f"{v:.{digits}g}")


def monthly_counts(data_dir: str | Path, species: list[str], year0: int, year1: int,
                   files: dict[str, str] | None = None) -> dict:
    """Per species: records per (year, month) from the processed files, years year0..year1.

    `files` names another file per species (e.g. the v2 10 km file the run reads).
    Returns {"y0": year0, "n": [[12 counts] per year], "no_month": count}. Records without a month
    are counted separately, so the chart can say how many it leaves out.
    """
    out = {}
    for sp in species:
        name = (files or {}).get(sp) or f"{sp.lower()}_processed.csv"
        path = Path(data_dir) / "NBN-atlas" / "species" / sp / name
        df = pd.read_csv(path, usecols=["Year", "Month"])
        df = df[df["Year"].between(year0, year1)]
        has = df["Month"].between(1, 12)
        grid = np.zeros((year1 - year0 + 1, 12), dtype=int)
        np.add.at(grid, (df.loc[has, "Year"].astype(int).to_numpy() - year0,
                         df.loc[has, "Month"].astype(int).to_numpy() - 1), 1)
        out[sp] = {"y0": year0, "n": grid.tolist(), "no_month": int((~has).sum())}
    return out


# ------------------------------------------------------------------ Data & bias

RAW_COLS = {
    "Year": "year", "Identification verification status": "verif", "Dataset ID": "ds_id",
    "Dataset name": "ds_name", "Occurrence ID": "occ", "Latitude (WGS84)": "lat",
    "Longitude (WGS84)": "lon", "Coordinate Uncertainty (m)": "unc",
}
ACCEPTED = {"Accepted", "Accepted - considered correct", "Accepted - correct"}
V2_MAX_UNC = 7072      # v2 rule: up to a 10 km square (half-diagonal 7071 m)
OLD_MAX_UNC = 5000     # the organisers' processed files
# Coordinate precision bins (upper edges, m), matching OSGR grid-reference sizes:
# 1-10 m refs, 100 m, 1 km (707 m), 2 km tetrad (1414 m), 10 km square (7071 m).
PREC_EDGES = [10, 100, 1000, 2000, 5000, V2_MAX_UNC]
PREC_LABELS = ["≤ 10 m", "≤ 100 m", "≤ 1 km", "≤ 2 km (tetrad)", "≤ 5 km", "10 km square", "> 10 km", "Missing"]
TOP_DATASETS = 8


def _species_dir(data_dir, sp) -> Path:
    return Path(data_dir) / "NBN-atlas" / "species" / sp


def _rows(path: Path) -> int | None:
    return len(pd.read_csv(path, usecols=["Year"])) if path.exists() else None


def _prec_bin(unc: pd.Series) -> np.ndarray:
    b = np.searchsorted(PREC_EDGES, unc.to_numpy(dtype=float), side="left")
    b[unc.isna().to_numpy()] = len(PREC_LABELS) - 1
    return b


def raw_summary(data_dir: str | Path, species: list[str], year0: int, year1: int) -> dict:
    """Per species, from the raw NBN download: the filtering funnel, coordinate precision by year,
    and records by dataset and year.

    Precision and datasets use the records left after the year, verification, duplicate and
    coordinate steps, so they show what the uncertainty filter then removes. Years stop at year1
    (2025); the raw count is the whole download, as a reference.
    """
    out = {"prec_labels": PREC_LABELS, "y0": year0, "species": {}}
    for sp in species:
        d = _species_dir(data_dir, sp)
        raws = sorted(d.glob("records-*.csv"))
        if not raws:
            continue
        df = pd.read_csv(raws[-1], usecols=list(RAW_COLS), low_memory=False).rename(columns=RAW_COLS)
        steps = [["Raw download (all years)", len(df)]]
        df = df[df["year"].between(year0, year1)]
        steps.append([f"Year {year0}–{year1}", len(df)])
        df = df[df["verif"].isin(ACCEPTED)]
        steps.append(["Verified identification", len(df)])
        df = df.drop_duplicates(["ds_id", "occ"])
        steps.append(["Unique (dataset, occurrence ID)", len(df)])
        df = df.dropna(subset=["lat", "lon"])
        steps.append(["Has coordinates", len(df)])
        steps.append([f"Uncertainty ≤ {V2_MAX_UNC:,} m (v2 rule)", int((df["unc"] <= V2_MAX_UNC).sum())])
        steps.append([f"Uncertainty ≤ {OLD_MAX_UNC:,} m (organisers' rule)", int((df["unc"] <= OLD_MAX_UNC).sum())])
        files = [["Organisers' processed file", _rows(d / f"{sp.lower()}_processed.csv")],
                 ["v2 file, 5 km grid", _rows(d / f"{sp.lower()}_processed_5km_v2.csv")],
                 ["v2 file, 10 km grid", _rows(d / f"{sp.lower()}_processed_10km_v2.csv")]]

        years = df["year"].astype(int).to_numpy() - year0
        n_years = year1 - year0 + 1
        prec = np.zeros((n_years, len(PREC_LABELS)), dtype=int)
        np.add.at(prec, (years, _prec_bin(df["unc"])), 1)

        names = df.groupby("ds_id")["ds_name"].first()
        totals = df["ds_id"].value_counts()
        top = list(totals.index[:TOP_DATASETS])
        key = np.where(df["ds_id"].isin(top), df["ds_id"], "__other__")
        by_year = pd.crosstab(key, years).reindex(columns=range(n_years), fill_value=0)
        kept_old = (df["unc"] <= OLD_MAX_UNC).groupby(key).mean()
        ds_rows = []
        for k in top + (["__other__"] if len(totals) > len(top) else []):
            ys = np.flatnonzero(by_year.loc[k].to_numpy())
            ds_rows.append({
                "id": None if k == "__other__" else k,
                "name": f"Other {len(totals) - len(top)} datasets" if k == "__other__" else str(names[k]),
                "n": by_year.loc[k].astype(int).tolist(),
                "total": int(by_year.loc[k].sum()),
                "first": int(year0 + ys[0]), "last": int(year0 + ys[-1]),
                "kept_old": float(round(kept_old[k], 4)),
            })
        out["species"][sp] = {"steps": steps, "files": files, "prec": prec.tolist(),
                              "datasets": ds_rows, "n_datasets": int(len(totals))}
    return out


def _p_year_lost(n_cell: np.ndarray, n_year: np.ndarray, cap: int) -> np.ndarray:
    """P(a pooled draw of `cap` of a cell's records keeps none from this year).
    Same formula as code/sampling_bias_v2.py."""
    from scipy.special import gammaln
    n_cell, n_year = n_cell.astype(float), n_year.astype(float)
    rest = n_cell - n_year
    p = np.zeros_like(n_cell)
    ok = (n_cell > cap) & (rest >= cap)
    a, b = rest[ok], n_cell[ok]
    p[ok] = np.exp(gammaln(a + 1) - gammaln(a - cap + 1) - gammaln(b + 1) + gammaln(b - cap + 1))
    return p


CAPS = [10, 20, 50, 100, 200, 500, 1000]


def cap_effects(data_dir: str | Path, year0: int, year1: int, caps=CAPS) -> dict | None:
    """Hotspots and the records-per-cell cap, from data/sampling_bias/cell_year_counts.csv.

    Per species: a concentration (Lorenz) curve of records over cells, and for each cap the
    expected records kept and recorded cell-years lost per year under the pooled cap
    (the organisers' old `slice_head(n = cap)` per cell). A per cell-year cap never loses a
    recorded cell-year, so it needs no figures.
    """
    path = Path(data_dir) / "sampling_bias" / "cell_year_counts.csv"
    if not path.exists():
        return None
    cy = pd.read_csv(path)
    cy = cy[cy["Year"].between(year0, year1)]
    n_years = year1 - year0 + 1
    out = {"caps": caps, "y0": year0, "species": {}}
    for sp, g in cy.groupby("species"):
        per_cell = g.groupby("cell_id")["records"].sum().sort_values(ascending=False).to_numpy()
        cum = np.concatenate([[0], np.cumsum(per_cell)]) / per_cell.sum()
        pick = np.unique(np.round(np.linspace(0, len(per_cell), 101)).astype(int))
        n_cell = g.groupby("cell_id")["records"].transform("sum").to_numpy()
        n = g["records"].to_numpy()
        yi = g["Year"].to_numpy() - year0
        recorded = np.bincount(yi, minlength=n_years)
        by_cap = {}
        for cap in caps:
            lost = _p_year_lost(n_cell, n, cap)
            kept = (n * np.minimum(n_cell, cap) / n_cell).sum()
            by_cap[str(cap)] = {
                "kept": float(round(kept / n.sum(), 4)),
                "lost": float(round(lost.sum(), 1)),
                "lost_year": [float(round(v, 2)) for v in np.bincount(yi, weights=lost, minlength=n_years)],
                "cells_over": int((per_cell > cap).sum()),
            }
        k1 = max(1, int(np.ceil(len(per_cell) * 0.01)))
        out["species"][sp] = {
            "resolution": g["resolution"].iat[0],
            "records": int(n.sum()), "cells": int(len(per_cell)), "cell_years": int(len(g)),
            "top1": float(round(per_cell[:k1].sum() / per_cell.sum(), 4)), "top1_cells": k1,
            "median": float(np.median(per_cell)), "max": int(per_cell[0]),
            "lorenz": [[float(round(i / len(per_cell), 4)), float(round(cum[i], 4))] for i in pick],
            "recorded_year": recorded.astype(int).tolist(),
            "caps": by_cap,
        }
    return out


def effort_series(ds, target: dict[str, str]) -> dict:
    """Per species and year: cells with a record of the species, and cells with a record of any
    of the other species (the recording-effort proxy), in the target region and across the UK.
    Reads the Dataset the pipeline uses, so it follows whatever load_dataset() loads."""
    occ = ds.counts > 0                                   # [S, C, Y]
    regions = ds.cells["region"].to_numpy()
    out = {}
    for s, sp in enumerate(ds.species):
        others = np.delete(occ, s, axis=0).any(0)         # [C, Y]
        entry = {}
        for scope, mask in (("target", regions == target[sp]), ("uk", np.ones(len(regions), bool))):
            entry[scope] = {
                "species": occ[s][mask].sum(0).astype(int).tolist(),
                "effort": others[mask].sum(0).astype(int).tolist(),
                "both": (occ[s] & others)[mask].sum(0).astype(int).tolist(),
            }
        out[sp] = entry
    return out


PUB_TYPES = ("peer_reviewed_article", "government_report", "conference_proceedings", "genome_article")
VERIFICATION = ("verified", "partially_verified", "unverified")
SPECIES_MATCH = ("target", "multi", "other")
REGION_MATCH = ("contest", "uk", "mixed", "outside_uk")
SCALES = ("site", "landscape", "regional")
EVIDENCE = ("tested_predictor", "mechanism", "data_bias", "context")
LAYER_MATCH = ("same", "proxy")
STRENGTH_ORDER = ("strong", "moderate", "weak", "bias", "none")


def evidence_strength(evidence: str, species_match, region_match, scale) -> str:
    """How much a finding supports using a feature. Rules are listed in forecast/literature.yaml."""
    if evidence == "data_bias":
        return "bias"
    if evidence == "context":
        return "none"
    sp_ok = species_match in ("target", "multi")
    reg_ok = region_match in ("contest", "uk", "mixed")
    scale_ok = scale in ("landscape", "regional")
    if evidence == "tested_predictor":
        if sp_ok and reg_ok and scale_ok:
            return "strong"
        return "moderate" if sp_ok and (reg_ok or scale_ok) else "weak"
    return "moderate" if sp_ok and reg_ok else "weak"  # mechanism


def _check(value, allowed, what, pid):
    if value is not None and value not in allowed:
        raise ValueError(f"literature.yaml: {pid!r} {what} must be one of {allowed} or null, got {value!r}")


def load_literature(path: Path = LITERATURE) -> list[dict]:
    """Literature notes. Each entry needs an id, a citation and at least one point.

    Optional metadata is filled with None or [] so the dashboard sees one schema.
    """
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        entries = yaml.safe_load(f) or []
    seen = set()
    for e in entries:
        for key in ("id", "short", "title", "points"):
            if not e.get(key):
                raise ValueError(f"literature.yaml: entry {e.get('id', '?')!r} has no {key!r}")
        if e["id"] in seen:
            raise ValueError(f"literature.yaml: duplicate id {e['id']!r}")
        seen.add(e["id"])
        if e.get("pub_type") not in PUB_TYPES:
            raise ValueError(f"literature.yaml: {e['id']!r} pub_type must be one of {PUB_TYPES}")
        e.setdefault("verification_status", "unverified")
        if e["verification_status"] not in VERIFICATION:
            raise ValueError(f"literature.yaml: {e['id']!r} verification_status must be one of {VERIFICATION}")
        # YAML reads bare dates as date objects; the payload is JSON.
        e["last_verified"] = str(e["last_verified"]) if e.get("last_verified") else None
        e["core"] = bool(e.get("core", False))
        for key in ("authors", "year", "journal", "doi", "region", "period", "scope", "methods",
                    "limitations", "read_note", "relevance", "relevance_note"):
            e.setdefault(key, None)
        for key in ("species", "links", "features"):
            e[key] = e.get(key) or []
        for key, allowed in (("species_match", SPECIES_MATCH), ("region_match", REGION_MATCH), ("scale", SCALES)):
            e.setdefault(key, None)
            _check(e[key], allowed, key, e["id"])
        by_id = {}
        for p in e["points"]:
            if not isinstance(p.get("figures"), list):
                raise ValueError(f"literature.yaml: a point in {e['id']!r} has no figures list")
            if p.get("evidence") not in EVIDENCE:
                raise ValueError(f"literature.yaml: point {e['id']}/{p.get('id')} evidence must be one of {EVIDENCE}")
            p["layers"] = p.get("layers") or []
            for lay in p["layers"]:
                _check(lay.get("match"), LAYER_MATCH, "layers[].match", f"{e['id']}/{p.get('id')}")
            # `env` (one layer the figure links switch to) is the first listed layer.
            p["env"] = p["layers"][0]["layer"] if p["layers"] else None
            p["strength"] = evidence_strength(p["evidence"], e["species_match"], e["region_match"], e["scale"])
            by_id[p.get("id")] = p
        for f in e["features"]:
            ids = f.get("evidence_points") or []
            missing = [i for i in ids if i not in by_id]
            if missing:
                raise ValueError(f"literature.yaml: feature {e['id']}/{f.get('name')} cites unknown points {missing}")
            f["evidence_points"] = ids
            found = [by_id[i]["strength"] for i in ids]
            f["strength"] = min(found, key=STRENGTH_ORDER.index) if found else "none"
    return entries


def literature_csv(entries: list[dict], path: Path, short: dict[str, str] | None = None) -> Path:
    """Write the evidence classification as a table: one row per finding (point) of each paper.

    UTF-8 with a byte-order mark so Excel shows accents and dashes correctly.
    """
    short = short or {}
    rows = []
    for e in entries:
        uses = {}
        for f in e["features"]:
            for pid in f["evidence_points"]:
                uses.setdefault(pid, []).append(f["name"])
        best = min((p["strength"] for p in e["points"]), key=STRENGTH_ORDER.index, default="none")
        for p in e["points"]:
            rows.append({
                "paper_id": e["id"], "paper": e["short"], "year": e["year"], "authors": e["authors"],
                "title": e["title"], "journal": e["journal"], "doi": e["doi"], "pub_type": e["pub_type"],
                "core": e["core"], "verification_status": e["verification_status"], "last_verified": e["last_verified"],
                "species": "; ".join(e["species"]) or "general",
                "species_name": "; ".join(short.get(s, s) for s in e["species"]) or "General",
                "relevance_note_label": e["relevance"], "species_match": e["species_match"],
                "region_match": e["region_match"], "study_region": e["region"], "scale": e["scale"],
                "paper_best_strength": best,
                "point_id": p.get("id"), "topic": p["topic"], "evidence": p["evidence"], "strength": p["strength"],
                "layers": "; ".join(f"{lay['layer']} ({lay['match']})" for lay in p["layers"]),
                "finding_title": p["title"], "published_finding": " ".join(str(p["text"]).split()),
                "our_interpretation": " ".join(str(p.get("compare") or "").split()),
                "proposed_features": "; ".join(uses.get(p.get("id"), [])),
            })
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def load_sources(data_dir: str | Path | None = None, path: Path = SOURCES) -> dict:
    """data_sources.yaml, checked: every feature group and every extra_data/ file must have a source.
    With data_dir, also the NBN Atlas data partners and their record counts per species, from
    each species download's citation.csv (data_citations.csv when those are missing)."""
    from .features import FEATURE_GROUPS

    with open(path, encoding="utf-8") as f:
        sources = yaml.safe_load(f) or []
    for e in sources:
        for key in ("id", "name", "kind", "citation", "licence"):
            if not e.get(key):
                raise ValueError(f"data_sources.yaml: entry {e.get('id', '?')!r} has no {key!r}")
    covered = {g for e in sources for g in e.get("groups") or []}
    missing = set(FEATURE_GROUPS) - NO_DATA_GROUPS - covered
    if missing:
        raise ValueError(f"data_sources.yaml: no source for feature group(s) {sorted(missing)}")
    extra = path.parent / "extra_data"
    listed = {f for e in sources for f in e.get("files") or []}
    unlisted = [f"extra_data/{p.name}" for p in sorted(extra.glob("*")) if p.is_file() and p.name != "SOURCES.md"
                and f"extra_data/{p.name}" not in listed]
    if unlisted:
        raise ValueError(f"data_sources.yaml: no source for {unlisted}")
    for e in sources:
        if "accessed" in e:
            e["accessed"] = str(e["accessed"])

    providers = []
    files = sorted(Path(data_dir).glob("NBN-atlas/species/*/citation.csv")) if data_dir else []
    if files:
        cit = pd.concat([pd.read_csv(f, encoding="utf-8-sig").assign(species=f.parent.name) for f in files])
        n = cit.pivot_table(index="UID", columns="species", values="Number of Records in Download", aggfunc="sum")
        first = cit.drop_duplicates("UID").set_index("UID")
    else:
        first = pd.read_csv(path.parent / "data_citations.csv", encoding="utf-8-sig").set_index("UID")
        n = pd.DataFrame(index=first.index)
    for uid, r in first.iterrows():
        counts = {sp: int(v) for sp, v in n.loc[uid].items() if pd.notna(v) and v > 0} if len(n.columns) else {}
        providers.append({"uid": uid, "name": r["Name"], "citation": r["Citation"] if pd.notna(r["Citation"]) else "",
                          "doi": r["DOI"] if pd.notna(r["DOI"]) else "",
                          "rights": " ".join(str(r["Rights"]).split()) if pd.notna(r["Rights"]) else "",
                          "records": counts})
    providers.sort(key=lambda p: -sum(p["records"].values()))
    return {"sources": sources, "providers": providers}


def run_settings(cfg: dict) -> dict:
    """The run config values the Pipeline tab shows."""
    f, m = cfg.get("features", {}), cfg.get("model", {})
    return {
        "model": m.get("name"),
        "pooled": bool(m.get("pooled", True)),
        "calibration": m.get("calibration", "none"),
        "params": m.get("params") or {},
        "groups": f.get("groups", []),
        "include": f.get("include") or [],
        "exclude": f.get("exclude") or [],
        "train_start": cfg.get("train_start"),
        "backtest_years": cfg.get("backtest_years", []),
        "forecast_year": cfg.get("forecast_year"),
        "train_regions": cfg.get("train_regions", "all"),
        "negative_sample_rate": cfg.get("negative_sample_rate", 1.0),
    }

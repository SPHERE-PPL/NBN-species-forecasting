"""Hotspot concentration and the effect of a records-per-cell cap, for all nine species.

    python code/sampling_bias_v2.py            # cap = 100, as in the organisers' R script
    python code/sampling_bias_v2.py --cap 50

Uses the v2 filters from process_species_v2.py (1970-2025, verified, unique
(dataset, occurrence ID), uncertainty <= 7072 m). Osprey and Adder are counted on the
contest 10 km grid, the other seven species on the 5 km grid.

Three scenarios are compared:
- no_cap          every record kept (v2)
- cap_pooled      at most `cap` records per cell, drawn from all years together
                  (the old R script: group_by(grid_id) |> slice_head(n = 100))
- cap_cell_year   at most `cap` records per cell and year

The pooled cap is a random draw, so its figures are exact expectations, not one draw:
a cell with N records keeps min(N, cap), and a year with n of them loses all of them
with probability C(N - n, cap) / C(N, cap).

Outputs, in data/sampling_bias/:
- cell_year_counts.csv  species, resolution, cell_id, Year, records
                        (enough to recompute every figure for any cap)
- cap_comparison.csv    one row per species and scenario
- cap_by_year.csv       recorded cell-years and records per species, year and scenario
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy.special import gammaln

from process_species_v2 import DATA, SPECIES_DIR, build_lookups, load_grid, process_species

OUT_DIR = DATA / "sampling_bias"
TEN_KM = {"Pandion_haliaetus", "Vipera_berus"}
COMMON = {
    "Euplagia_quadripunctaria": "Jersey tiger",
    "Fratercula_arctica": "Atlantic puffin",
    "Haliaeetus_albicilla": "White-tailed eagle",
    "Lutra_lutra": "Otter",
    "Pandion_haliaetus": "Osprey",
    "Pipistrellus_pipistrellus": "Common pipistrelle",
    "Sciurus_vulgaris": "Red squirrel",
    "Triturus_cristatus": "Great crested newt",
    "Vipera_berus": "Adder",
}
SCENARIOS = ["no_cap", "cap_pooled", "cap_cell_year"]


def cell_year_counts() -> pd.DataFrame:
    """Records per cell and year for every species, at its contest resolution."""
    grid, x0, y0 = load_grid()
    lookup, cells = build_lookups(grid, x0, y0)
    parts = []
    for sp in sorted(p.name for p in SPECIES_DIR.iterdir() if p.is_dir()):
        out, _ = process_species(sp, grid, lookup, cells, x0, y0)
        if sp in TEN_KM:
            res, key = "10 km", "cell_10km"
        else:
            res, key = "5 km", "grid_id"
            out = out[out["in_5km_grid"]]
        cy = out.groupby([key, "Year"]).size().rename("records").reset_index()
        cy = cy.rename(columns={key: "cell_id"})
        cy.insert(0, "resolution", res)
        cy.insert(0, "species", sp)
        parts.append(cy)
    df = pd.concat(parts, ignore_index=True)
    df["cell_id"] = df["cell_id"].astype(int)
    return df


def p_year_lost(n_cell: np.ndarray, n_year: np.ndarray, cap: int) -> np.ndarray:
    """P(a pooled draw of `cap` from a cell's records keeps none of this year's records)."""
    n_cell = n_cell.astype(float)
    n_year = n_year.astype(float)
    rest = n_cell - n_year
    p = np.zeros_like(n_cell)
    ok = (n_cell > cap) & (rest >= cap)
    a, b = rest[ok], n_cell[ok]
    p[ok] = np.exp(gammaln(a + 1) - gammaln(a - cap + 1) - gammaln(b + 1) + gammaln(b - cap + 1))
    return p


def apply_scenarios(cy: pd.DataFrame, cap: int) -> pd.DataFrame:
    """Add expected kept records and P(cell-year still recorded) for each scenario."""
    cy = cy.copy()
    n_cell = cy.groupby(["species", "cell_id"])["records"].transform("sum").to_numpy()
    n = cy["records"].to_numpy()
    cy["records_no_cap"] = n.astype(float)
    cy["present_no_cap"] = 1.0
    cy["records_cap_pooled"] = n * np.minimum(n_cell, cap) / n_cell
    cy["present_cap_pooled"] = 1.0 - p_year_lost(n_cell, n, cap)
    cy["records_cap_cell_year"] = np.minimum(n, cap).astype(float)
    cy["present_cap_cell_year"] = 1.0
    return cy


def concentration(per_cell: pd.Series) -> dict:
    v = per_cell.sort_values(ascending=False).to_numpy()
    k = max(1, int(np.ceil(len(v) * 0.01)))
    return {
        "cells": len(v),
        "top1pct_cells": k,
        "top1pct_share": v[:k].sum() / v.sum(),
        "top10_share": v[:10].sum() / v.sum(),
        "median_per_cell": float(np.median(v)),
        "max_per_cell": float(v[0]),
    }


def summarise(cy: pd.DataFrame, cap: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, by_year = [], []
    for sp, g in cy.groupby("species"):
        total, total_cy = g["records_no_cap"].sum(), len(g)
        for sc in SCENARIOS:
            rec, pres = g[f"records_{sc}"], g[f"present_{sc}"]
            row = {
                "species": sp, "common_name": COMMON.get(sp, sp), "resolution": g["resolution"].iat[0],
                "scenario": sc, "cap": None if sc == "no_cap" else cap,
                "records": rec.sum(), "records_kept_pct": rec.sum() / total,
                "cell_years_recorded": pres.sum(), "cell_years_lost": total_cy - pres.sum(),
                "cell_years_lost_pct": (total_cy - pres.sum()) / total_cy,
            }
            row.update(concentration(rec.groupby(g["cell_id"]).sum()))
            rows.append(row)
            yr = pd.DataFrame({"records": rec, "cell_years_recorded": pres, "Year": g["Year"]})
            yr = yr.groupby("Year").sum().reset_index()
            yr.insert(0, "scenario", sc)
            yr.insert(0, "species", sp)
            by_year.append(yr)
    return pd.DataFrame(rows), pd.concat(by_year, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cap", type=int, default=100, help="records per cell (default 100)")
    cap = ap.parse_args().cap

    cy = cell_year_counts()
    comp, by_year = summarise(apply_scenarios(cy, cap), cap)

    OUT_DIR.mkdir(exist_ok=True)
    cy.to_csv(OUT_DIR / "cell_year_counts.csv", index=False)
    comp.to_csv(OUT_DIR / "cap_comparison.csv", index=False, float_format="%.6g")
    by_year.to_csv(OUT_DIR / "cap_by_year.csv", index=False, float_format="%.6g")

    pd.set_option("display.width", 250)
    show = comp.pivot(index="common_name", columns="scenario",
                      values=["records_kept_pct", "cell_years_lost", "cell_years_lost_pct", "top1pct_share"])
    print(f"cap = {cap}\n{show.round(3).to_string()}")


if __name__ == "__main__":
    main()

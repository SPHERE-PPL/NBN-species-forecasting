"""Rebuild the processed occurrence files for all nine species from the raw NBN downloads (v2).

    python code/process_species_v2.py            # NBN_DATA_DIR=... to read another data folder

Adder (Vipera berus) and Osprey (Pandion haliaetus) are modelled and validated at
10 km (organisers, issue #2). Most of their records are blurred to 10 km squares
(coordinate uncertainty 7071 m), so the organisers' <= 5 km filter removed nearly all
of them. The other seven species are rebuilt too (5 km file only), because the
organisers' files also have the 100-record cap and drop_na() listed below: they lose
5-30% of recorded cell-years. The pipeline reads the 5 km v2 files with
max_uncertainty_5km (5000 m), so 5 km species keep only records placed within 5 km.

Differences from code/env-data-processing.R (upstream main, 2026-11-27):
- Years are limited to 1970-2025 explicitly. The R script has no upper bound; 2026
  records only disappeared because their env values were NA and drop_na() removed
  them. 1970 records were lost the same way (no 1969 climate layer).
- Coordinate uncertainty <= 7072 m, so records blurred to a 10 km square stay. This
  matches the truth filter (grid_size <= 10 km). Upstream removed the filter entirely.
- No environment values are extracted per record and there is no drop_na(): the
  pipeline reads environment from data/env_predictors/gridded/.
- No 100-records-per-cell cap. The target is "recorded in this cell and year", and a
  cap applied across all years can turn a recorded cell-year into a false 0.
- Duplicates are dropped on (Dataset ID, Occurrence ID). Occurrence IDs are only unique
  within a dataset: every shared ID in these downloads belongs to a different record
  from another dataset, so distinct(Occurrence.ID) deleted real records.
- Records whose point falls outside every 5 km cell (mostly coastal cells that the
  gpkg leaves out) are kept in the 10 km file when their 10 km cell exists, flagged
  in_5km_grid = False. They have no grid_id and are not in the 5 km file.

Outputs (the organisers' *_processed.csv files are left untouched):
- data/NBN-atlas/species/<Species>/<species>_processed_5km_v2.csv
- data/NBN-atlas/species/<Species>/<species>_processed_10km_v2.csv
- data/grids/grid_5km_to_10km.csv   one row per 5 km cell
- data/grids/cells_10km.csv         one row per 10 km cell, with target-region flags (touches_, inside_,
                                    and majority_: more than half of its area in the region, the organisers' rule)
- data/processed_v2_funnel.csv      records kept after each step

10 km cells follow the organisers' method (b): a 10 km grid laid from the lower-left
corner of the uk_grid_5km.gpkg bounding box, NOT the OSGR 10 km squares. Each 10 km
cell holds up to four 5 km cells.
"""
from __future__ import annotations

import os
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("NBN_DATA_DIR") or REPO / "data")
SPECIES_DIR = DATA / "NBN-atlas" / "species"
GRID_FILE = DATA / "uk_grid_5km.gpkg"
GRID_OUT = DATA / "grids"

SPECIES = {                              # species -> target region
    "Euplagia_quadripunctaria": "South East", "Fratercula_arctica": "South East",
    "Haliaeetus_albicilla": "South East", "Lutra_lutra": "South East",
    "Pandion_haliaetus": "Scotland", "Pipistrellus_pipistrellus": "South East",
    "Sciurus_vulgaris": "South East", "Triturus_cristatus": "South East",
    "Vipera_berus": "South East",
}
TEN_KM = {"Pandion_haliaetus", "Vipera_berus"}   # modelled at 10 km: also write the 10 km file
TARGET_REGIONS = ["South East", "Scotland"]

YEAR_MIN, YEAR_MAX = 1970, 2025          # 2026 is the forecast year: never used
MAX_UNCERTAINTY_M = 7072                 # half-diagonal of a 10 km square is 7071.07 m
ACCEPTED = {"Accepted", "Accepted - considered correct", "Accepted - correct"}

CELL_5KM = 5000.0
CELL_10KM = 10000.0
GRID_NCOL = 132                          # grid_id = 132 * (row + 2) + col + 1
GRID_ROW_OFFSET = 2                      # the gpkg bbox starts two 5 km rows above grid_id's origin

# Raw column -> output column (the dotted names match the R script's read.csv names).
RAW_COLS = {
    "NBN Atlas record ID": "NBN.Atlas.record.ID",
    "Occurrence ID": "Occurrence.ID",
    "Scientific name": "Scientific.name",
    "Event Date": "Event.Date",
    "Day": "Day",
    "Month": "Month",
    "Year": "Year",
    "Latitude (WGS84)": "Latitude..WGS84.",
    "Longitude (WGS84)": "Longitude..WGS84.",
    "Coordinate Uncertainty (m)": "Coordinate.Uncertainty..m.",
    "Identification verification status": "Identification.verification.status",
    "Dataset ID": "Dataset.ID",
    "Dataset name": "Dataset.name",
}
OUT_COLS = ["NBN.Atlas.record.ID", "Occurrence.ID", "Scientific.name", "Event.Date", "Day", "Month", "Year",
            "Latitude..WGS84.", "Longitude..WGS84.", "Coordinate.Uncertainty..m.", "Dataset.ID", "Dataset.name"]


def slug(region: str) -> str:
    return region.lower().replace(" ", "_")


# ---------------------------------------------------------------- grids

def load_grid() -> tuple[gpd.GeoDataFrame, float, float]:
    grid = gpd.read_file(GRID_FILE)
    if grid.crs.to_epsg() != 27700:
        raise ValueError(f"{GRID_FILE.name} is not in EPSG:27700")
    x0, y0 = grid.total_bounds[:2]
    b = grid.geometry.bounds
    col = np.floor((b.maxx - x0) / CELL_5KM - 1e-6).astype(int)   # maxx: one edge cell is clipped on its west side
    row = np.floor((b.miny - y0) / CELL_5KM + 1e-6).astype(int)
    expected = GRID_NCOL * (row + GRID_ROW_OFFSET) + col + 1
    if not (grid["grid_id"] == expected).all():
        raise ValueError("grid_id no longer follows 132 * (row + 2) + col + 1; check the gpkg")
    grid["col_5km"], grid["row_5km"] = col, row
    grid["ix_10km"], grid["iy_10km"] = col // 2, row // 2
    return grid, x0, y0


def build_lookups(grid: gpd.GeoDataFrame, x0: float, y0: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    ncol10 = int(grid["ix_10km"].max()) + 1
    grid["cell_10km"] = grid["iy_10km"] * ncol10 + grid["ix_10km"] + 1
    lookup = grid[["grid_id", "Region", "col_5km", "row_5km", "cell_10km", "ix_10km", "iy_10km"]] \
        .sort_values("grid_id").reset_index(drop=True)

    cells = grid.groupby("cell_10km").agg(
        ix_10km=("ix_10km", "first"),
        iy_10km=("iy_10km", "first"),
        n_cells_5km=("grid_id", "size"),
        n_cells_5km_with_region=("Region", "count"),
    )
    cells["x_min"] = x0 + cells["ix_10km"] * CELL_10KM
    cells["y_min"] = y0 + cells["iy_10km"] * CELL_10KM
    cells["x_centre"] = cells["x_min"] + CELL_10KM / 2
    cells["y_centre"] = cells["y_min"] + CELL_10KM / 2
    centres = gpd.GeoSeries(gpd.points_from_xy(cells["x_centre"], cells["y_centre"]), crs=27700).to_crs(4326)
    cells["longitude"], cells["latitude"] = centres.x.round(6).values, centres.y.round(6).values

    regions = grid.groupby("cell_10km")["Region"]
    cells["regions"] = regions.agg(lambda s: ";".join(sorted(s.dropna().unique())))
    cells["majority_region"] = regions.agg(lambda s: s.mode().iloc[0] if s.notna().any() else None)
    for r in TARGET_REGIONS:
        n = regions.agg(lambda s, r=r: int((s == r).sum()))
        cells[f"n_cells_5km_{slug(r)}"] = n
        cells[f"touches_{slug(r)}"] = n > 0
        cells[f"inside_{slug(r)}"] = (n > 0) & (n == cells["n_cells_5km_with_region"])
    # The organisers' rule (issue #2, 2026-12-09): a 10 km cell is in a region if more than 50%
    # of its area is. Area in the region = area of its 5 km cells with that Region (a few
    # coastal 5 km cells are clipped, so this is not just 25 km2 per cell).
    area = grid.assign(_a=grid.geometry.area / 1e6)
    for r in TARGET_REGIONS:
        a = area[area["Region"] == r].groupby("cell_10km")["_a"].sum().reindex(cells.index, fill_value=0.0)
        cells[f"area_km2_{slug(r)}"] = a.round(3)
        cells[f"majority_{slug(r)}"] = a > 0.5 * (CELL_10KM / 1000) ** 2
    return lookup, cells.reset_index()


# ---------------------------------------------------------------- records

def process_species(sp: str, grid: gpd.GeoDataFrame, lookup: pd.DataFrame, cells: pd.DataFrame,
                    x0: float, y0: float) -> tuple[pd.DataFrame, list[dict]]:
    """All records that reach a 10 km cell; in_5km_grid marks those that also have a 5 km cell."""
    raw_file = sorted((SPECIES_DIR / sp).glob("records-*.csv"))[-1]
    df = pd.read_csv(raw_file, usecols=list(RAW_COLS), low_memory=False).rename(columns=RAW_COLS)
    funnel = [("raw download", len(df))]

    df = df[df["Year"].between(YEAR_MIN, YEAR_MAX)]
    funnel.append((f"year {YEAR_MIN}-{YEAR_MAX}", len(df)))
    df = df[df["Identification.verification.status"].isin(ACCEPTED)]
    funnel.append(("verified identification", len(df)))
    df = df.drop_duplicates(["Dataset.ID", "Occurrence.ID"], keep="first")
    funnel.append(("unique (dataset, occurrence ID)", len(df)))
    df = df.dropna(subset=["Latitude..WGS84.", "Longitude..WGS84."])
    funnel.append(("has coordinates", len(df)))
    df = df[df["Coordinate.Uncertainty..m."] <= MAX_UNCERTAINTY_M]
    funnel.append((f"coord. uncertainty <= {MAX_UNCERTAINTY_M} m", len(df)))

    pts = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df["Longitude..WGS84."], df["Latitude..WGS84."]),
                           crs=4326).to_crs(27700)
    joined = gpd.sjoin(pts, grid[["grid_id", "Region", "geometry"]], predicate="within", how="left")
    if joined.index.duplicated().any():
        raise AssertionError(f"{sp}: a point fell inside two 5 km cells")
    joined["in_5km_grid"] = joined["grid_id"].notna()

    # Method (b): the 10 km cell from the record's own point.
    ix = np.floor((joined.geometry.x.to_numpy() - x0) / CELL_10KM).astype(int)
    iy = np.floor((joined.geometry.y.to_numpy() - y0) / CELL_10KM).astype(int)
    cell_id = cells.set_index(["ix_10km", "iy_10km"])["cell_10km"]
    joined["cell_10km"] = cell_id.reindex(pd.MultiIndex.from_arrays([ix, iy])).to_numpy()

    out = pd.DataFrame(joined.drop(columns=["geometry", "index_right"]))
    out = out[out["cell_10km"].notna()].copy()
    out["cell_10km"] = out["cell_10km"].astype(int)
    out["grid_id"] = out["grid_id"].astype("Int64")
    funnel.append(("inside 5 km grid", int(out["in_5km_grid"].sum())))
    funnel.append(("inside 10 km grid", len(out)))

    # Inside the 5 km grid, the point's 10 km cell must be its 5 km cell's 10 km cell.
    inside = out[out["in_5km_grid"]]
    via_cell = lookup.set_index("grid_id")["cell_10km"].reindex(inside["grid_id"].astype(int)).to_numpy()
    if not (via_cell == inside["cell_10km"].to_numpy()).all():
        raise AssertionError(f"{sp}: point-based and cell-based 10 km cells disagree")

    out["Year"] = out["Year"].astype(int)
    out = out.sort_values(["Year", "cell_10km", "NBN.Atlas.record.ID"]).reset_index(drop=True)
    rows = [{"species": sp, "step": s, "records": n} for s, n in funnel]
    return out, rows


def check(sp: str, out: pd.DataFrame, lookup: pd.DataFrame) -> None:
    assert out["Year"].between(YEAR_MIN, YEAR_MAX).all(), f"{sp}: year outside {YEAR_MIN}-{YEAR_MAX}"
    assert not (out["Year"] == 2026).any(), f"{sp}: 2026 records leaked"
    on_grid = out[out["in_5km_grid"]]
    assert on_grid["grid_id"].isin(lookup["grid_id"]).all(), f"{sp}: unknown grid_id"
    assert out.loc[~out["in_5km_grid"], "grid_id"].isna().all()
    assert out["NBN.Atlas.record.ID"].is_unique, f"{sp}: duplicate records"
    assert (out["Coordinate.Uncertainty..m."] <= MAX_UNCERTAINTY_M).all()


def compare_with_old(sp: str, out: pd.DataFrame) -> None:
    old_file = SPECIES_DIR / sp / f"{sp.lower()}_processed.csv"
    old = pd.read_csv(old_file, usecols=["Year", "grid_id"]).dropna().astype(int)
    new = out[out["in_5km_grid"]]
    old_cy = set(map(tuple, old[["grid_id", "Year"]].drop_duplicates().to_numpy()))
    new_cy = set(map(tuple, new[["grid_id", "Year"]].astype(int).drop_duplicates().to_numpy()))
    print(f"  5 km cell-years recorded: old {len(old_cy):,} -> new {len(new_cy):,} "
          f"(in old but not new: {len(old_cy - new_cy)})")


def main() -> None:
    grid, x0, y0 = load_grid()
    lookup, cells = build_lookups(grid, x0, y0)
    assert (lookup.groupby("cell_10km").size() <= 4).all(), "a 10 km cell holds more than four 5 km cells"

    GRID_OUT.mkdir(exist_ok=True)
    lookup.to_csv(GRID_OUT / "grid_5km_to_10km.csv", index=False)
    cells.to_csv(GRID_OUT / "cells_10km.csv", index=False)
    print(f"grid: {len(lookup):,} 5 km cells -> {len(cells):,} 10 km cells "
          f"(origin x={x0:.3f}, y={y0:.3f})")
    for r in TARGET_REGIONS:
        s = slug(r)
        print(f"  {r}: 10 km cells touching {int(cells[f'touches_{s}'].sum())}, "
              f"fully inside {int(cells[f'inside_{s}'].sum())}")

    funnel_rows = []
    for sp in SPECIES:
        out, rows = process_species(sp, grid, lookup, cells, x0, y0)
        check(sp, out, lookup)
        funnel_rows += rows

        base = SPECIES_DIR / sp / sp.lower()
        five = out[out["in_5km_grid"]]
        five[OUT_COLS + ["grid_id", "Region", "cell_10km"]].to_csv(f"{base}_processed_5km_v2.csv", index=False)
        if sp in TEN_KM:
            out[OUT_COLS + ["cell_10km", "in_5km_grid", "grid_id", "Region"]].to_csv(
                f"{base}_processed_10km_v2.csv", index=False)

        s = slug(SPECIES[sp])
        tgt = cells.loc[cells[f"touches_{s}"], "cell_10km"]
        print(f"{sp}: {len(out):,} records at 10 km ({len(five):,} also at 5 km), "
              f"years {out['Year'].min()}-{out['Year'].max()}, {five['grid_id'].nunique():,} 5 km cells, "
              f"{out['cell_10km'].nunique():,} 10 km cells; "
              f"{int(out['cell_10km'].isin(tgt).sum()):,} records in 10 km cells touching {SPECIES[sp]}")
        compare_with_old(sp, out)

    pd.DataFrame(funnel_rows).to_csv(DATA / "processed_v2_funnel.csv", index=False)
    print(pd.DataFrame(funnel_rows).pivot(index="step", columns="species", values="records")
          .reindex([r["step"] for r in funnel_rows[: len(funnel_rows) // len(SPECIES)]]).to_string())


if __name__ == "__main__":
    main()

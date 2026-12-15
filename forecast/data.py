"""Load the env grids and species records into aligned arrays, at 5 km or 10 km.

Conventions (checked against code/env-data-processing.R):
- `gridden_env_{Y}.csv` holds climate/land use for year Y (its `env_year` column says Y-1;
  that label is off by one). Labels for year t are paired with file t-1.
- 5 km cells: the contest grid, keeping cells that have a Region. `grid_id` is a 1-based
  row-major index on a 132-column raster starting in the south-west, so the 8 neighbours
  of a cell are id +/- 1, +/- 131, +/- 132, +/- 133 (guarded at the column edges).
- 10 km cells (Osprey and Adder, issue #2): 2 x 2 blocks of 5 km cells, laid from the
  corner of uk_grid_5km.gpkg (data/grids/, see docs/data_processing_v2.md). `cell_10km`
  is row-major on a 66-column raster, so neighbours work the same way. A 10 km cell is kept
  when at least one of its 5 km children has a Region (and so has environment data).
  Its environment is the mean over those children (the maximum for elevation_range), and
  its region is the majority region of the children.
- Only `Year` and the cell id are read from the processed species files; environment
  values always come from the grids, so both sources share one set of column names.
- Every dataset holds all nine species, because effort features pool them. A species
  modelled at the other resolution only contributes effort.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import sparse

from .config import DEFAULT_CONFIG, SPECIES_REGIONS

GRID_NCOL = 132                  # columns of the 5 km raster
GRID_NCOL_10KM = 66              # columns of the 10 km raster
LFS_HEADER = b"version https://git-lfs"
UNCERTAINTY = "Coordinate.Uncertainty..m."
OPTION_KEYS = ("species_files", "max_uncertainty_5km", "grid_10km")

CLIMATE = ["groundfrost", "hurs", "pv", "rainfall", "sun", "tasmax", "tasmin"]
LANDUSE = ["anthrop_lu", "nature_lu"]
TERRAIN = ["mean_elevation", "elevation_range"]
NON_PREDICTORS = {"grid_id", "region", "longitude_wgs84", "latitude_wgs84", "env_year"}
# How a 10 km cell combines its 5 km children; every other predictor takes the mean.
AGG_10KM = {"elevation_range": "max"}


def clean_name(col: str) -> str:
    return re.sub(r"[^0-9a-zA-Z]+", "_", col).strip("_").lower()


def check_real_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing data file: {path}")
    with open(path, "rb") as f:
        if f.read(len(LFS_HEADER)) == LFS_HEADER:
            raise RuntimeError(
                f"{path} is a Git LFS pointer, not data. Run `git lfs install && git lfs pull`, "
                "or point data_dir / NBN_DATA_DIR at a folder holding the real files."
            )


def data_options(cfg: dict | None = None) -> dict:
    """The config keys that change how data is loaded (defaults from configs/default.yaml)."""
    if cfg is None:
        with open(DEFAULT_CONFIG) as f:
            cfg = yaml.safe_load(f)
    return {k: cfg[k] for k in OPTION_KEYS}


@dataclass
class Dataset:
    cells: pd.DataFrame                 # index 0..C-1: cell_id, region, lon, lat, row, col
                                        # (+ grid_id at 5 km, grid_ids_5km at 10 km)
    env: dict[int, pd.DataFrame]        # file year -> predictors (clean names), rows aligned to cells
    soil_cols: list[str]
    species: list[str]                  # all nine, in SPECIES_REGIONS order
    target_region: dict[str, str]
    counts: np.ndarray                  # [S, C, Y] int32 records per species, cell, year
    year0: int                          # year of counts[..., 0]
    neighbours: sparse.csr_matrix       # C x C, 1 where cells are 8-neighbours
    resolution: int                     # 5 or 10 (km)
    target_mask: dict[str, np.ndarray]  # species -> bool[C], cells scored for its target region
    target_mask_inside: dict[str, np.ndarray]  # the same under the "inside" border rule (= target_mask at 5 km)

    @property
    def n_years(self) -> int:
        return self.counts.shape[2]

    def year_index(self, year: int) -> int:
        return year - self.year0


def _load_env(env_dir: Path) -> tuple[pd.DataFrame, dict[int, pd.DataFrame], list[str]]:
    files = sorted(env_dir.glob("gridden_env_*.csv"))
    if not files:
        raise FileNotFoundError(f"No gridden_env_*.csv files in {env_dir}")
    env, cells = {}, None
    for f in files:
        check_real_file(f)
        year = int(re.search(r"(\d{4})", f.name).group(1))
        df = pd.read_csv(f)
        df.columns = [clean_name(c) for c in df.columns]
        df = df[df["region"].notna()].set_index("grid_id").sort_index()
        if cells is None:
            cells = (
                df[["region", "longitude_wgs84", "latitude_wgs84"]]
                .rename(columns={"longitude_wgs84": "lon", "latitude_wgs84": "lat"})
                .reset_index()
            )
        elif not np.array_equal(df.index.values, cells["grid_id"].values):
            raise ValueError(f"{f.name} has a different set of cells from the other env grids")
        env[year] = df[[c for c in df.columns if c not in NON_PREDICTORS]].reset_index(drop=True).astype("float32")
    first = env[min(env)]
    soil = [c for c in first.columns if c not in CLIMATE + LANDUSE + TERRAIN]
    return _with_grid_position(cells), env, soil


def _with_grid_position(cells5: pd.DataFrame) -> pd.DataFrame:
    """Add cell_id (= grid_id) and the row/col of the 5 km raster (row 0 = southernmost)."""
    out = cells5.copy()
    out.insert(0, "cell_id", out["grid_id"])
    out["row"] = (out["grid_id"] - 1) // GRID_NCOL
    out["col"] = (out["grid_id"] - 1) % GRID_NCOL
    return out


def _neighbours(ids: np.ndarray, ncol: int = GRID_NCOL) -> sparse.csr_matrix:
    """8-neighbour adjacency for 1-based row-major ids on an `ncol`-column raster."""
    pos = {g: i for i, g in enumerate(ids)}
    col = (ids - 1) % ncol
    rows, cols = [], []
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == dc == 0:
                continue
            ok_col = (col + dc >= 0) & (col + dc < ncol)
            nid = ids + dr * ncol + dc
            for i in np.flatnonzero(ok_col):
                j = pos.get(nid[i])
                if j is not None:
                    rows.append(i)
                    cols.append(j)
    n = len(ids)
    return sparse.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n, n))


def _read_grids(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """grid_5km_to_10km.csv (5 km -> 10 km lookup) and cells_10km.csv."""
    out = []
    for name in ("grid_5km_to_10km.csv", "cells_10km.csv"):
        path = data_dir / "grids" / name
        check_real_file(path)
        out.append(pd.read_csv(path))
    return out[0], out[1]


def _cells_10km(cells_10km: pd.DataFrame, lookup: pd.DataFrame, keep_ids) -> pd.DataFrame:
    c = cells_10km[cells_10km["cell_10km"].isin(keep_ids)].sort_values("cell_10km")
    # Every gpkg 5 km cell in each 10 km cell, so others can map our 10 km ids to their grid.
    children = (lookup.sort_values("grid_id").groupby("cell_10km")["grid_id"]
                .agg(lambda g: ";".join(map(str, g))))
    return pd.DataFrame({
        "cell_id": c["cell_10km"].to_numpy(),
        "region": c["majority_region"].to_numpy(),
        "lon": c["longitude"].to_numpy(),
        "lat": c["latitude"].to_numpy(),
        "row": c["iy_10km"].to_numpy(),
        "col": c["ix_10km"].to_numpy(),
        "grid_ids_5km": children.reindex(c["cell_10km"]).to_numpy(),
    })


def _target_mask_10km(cells_10km: pd.DataFrame, cell_ids: np.ndarray, region: str, rule: str) -> np.ndarray:
    prefix = {"touching": "touches", "inside": "inside", "majority": "majority"}[rule]
    col = f"{prefix}_{clean_name(region)}"
    if col not in cells_10km.columns:
        raise KeyError(f"cells_10km.csv has no {col!r} column for target region {region!r}")
    flag = cells_10km.set_index("cell_10km")[col]
    return flag.reindex(cell_ids, fill_value=False).to_numpy(dtype=bool)


def scored_cells_10km(data_dir: str | Path, region: str, rule: str = "majority") -> set[int]:
    """10 km cell ids the organisers score for a target region. Their rule (issue #2,
    2026-12-09): a cell is in a region if more than 50% of its area is ("majority")."""
    _, cells_10km = _read_grids(Path(data_dir))
    ids = cells_10km["cell_10km"].to_numpy()
    return set(ids[_target_mask_10km(cells_10km, ids, region, rule)].tolist())


def _species_file(data_dir: Path, sp: str, resolution: int, options: dict) -> Path | None:
    """The species' own file at this resolution; None means "use the 5 km file"."""
    files = (options["species_files"] or {}).get(sp) or {}
    name = files.get(f"{resolution}km")
    if name is None:
        if resolution == 10:
            return None
        name = f"{sp.lower()}_processed.csv"
    path = data_dir / "NBN-atlas" / "species" / sp / name
    check_real_file(path)
    return path


def _read_5km_records(path: Path, max_uncertainty) -> pd.DataFrame:
    """Year and grid_id of each record, dropping records less precise than max_uncertainty."""
    cols = pd.read_csv(path, nrows=0).columns
    use = ["Year", "grid_id"] + ([UNCERTAINTY] if max_uncertainty is not None and UNCERTAINTY in cols else [])
    occ = pd.read_csv(path, usecols=use)
    if len(use) == 3:
        occ = occ[occ[UNCERTAINTY] <= max_uncertainty]
    return occ[["Year", "grid_id"]].dropna()


def _species_records(data_dir: Path, sp: str, resolution: int, options: dict,
                     to_10km: pd.Series) -> pd.DataFrame:
    """Year and cell_id of each record of one species at this resolution."""
    path = _species_file(data_dir, sp, resolution, options)
    if resolution == 10 and path is not None:
        occ = pd.read_csv(path, usecols=["Year", "cell_10km", "in_5km_grid"])
        if not options["grid_10km"]["include_off_grid"]:
            occ = occ[occ["in_5km_grid"].astype(bool)]
        return occ.rename(columns={"cell_10km": "cell_id"})[["Year", "cell_id"]].dropna()
    if path is None:                    # 5 km species in a 10 km dataset: sum its 5 km records
        path = _species_file(data_dir, sp, 5, options)
    occ = _read_5km_records(path, options["max_uncertainty_5km"])
    if resolution == 10:
        occ = occ.assign(cell_id=occ["grid_id"].astype(int).map(to_10km)).dropna(subset=["cell_id"])
    else:
        occ = occ.rename(columns={"grid_id": "cell_id"})
    return occ[["Year", "cell_id"]]


def _aggregate_env_10km(env5: dict[int, pd.DataFrame], child_cell: np.ndarray, cell_ids: np.ndarray):
    """Combine each year's 5 km predictors over the children of every 10 km cell."""
    out = {}
    for year, df in env5.items():
        g = df.groupby(child_cell)
        agg = g.mean()
        for c, how in AGG_10KM.items():
            if c in agg.columns:
                agg[c] = g[c].agg(how)
        out[year] = agg.reindex(cell_ids).reset_index(drop=True).astype("float32")
    return out


def load_dataset(data_dir: str | Path, last_label_year: int, resolution: int = 5,
                 options: dict | None = None) -> Dataset:
    """Load all nine species at `resolution` km (effort features pool them even when a run models fewer).

    `options` holds the data keys of the run config (see `data_options`); None uses
    configs/default.yaml.
    """
    if resolution not in (5, 10):
        raise ValueError(f"resolution must be 5 or 10 km, not {resolution}")
    options = options or data_options()
    data_dir = Path(data_dir)
    species = list(SPECIES_REGIONS)
    cells, env, soil = _load_env(data_dir / "env_predictors" / "gridded")
    year0 = min(env)
    n_years = last_label_year - year0 + 1

    to_10km = None
    if resolution == 10:
        lookup, cells_10km = _read_grids(data_dir)
        to_10km = lookup.set_index("grid_id")["cell_10km"]
        child_cell = cells["grid_id"].map(to_10km)
        if child_cell.isna().any():
            raise ValueError("Some 5 km cells with environment data are missing from grid_5km_to_10km.csv")
        child_cell = child_cell.astype(int).to_numpy()
        cells = _cells_10km(cells_10km, lookup, np.unique(child_cell))
        env = _aggregate_env_10km(env, child_cell, cells["cell_id"].to_numpy())
        ids = cells["cell_id"].to_numpy()
        rule = options["grid_10km"]["border_rule"]
        target_mask = {sp: _target_mask_10km(cells_10km, ids, SPECIES_REGIONS[sp], rule) for sp in species}
        target_mask_inside = {sp: _target_mask_10km(cells_10km, ids, SPECIES_REGIONS[sp], "inside") for sp in species}
        ncol = GRID_NCOL_10KM
    else:
        target_mask = {sp: (cells["region"] == SPECIES_REGIONS[sp]).to_numpy() for sp in species}
        target_mask_inside = target_mask
        ncol = GRID_NCOL

    cell_index = pd.Index(cells["cell_id"].values)
    counts = np.zeros((len(species), len(cells), n_years), dtype=np.int32)
    for s, sp in enumerate(species):
        occ = _species_records(data_dir, sp, resolution, options, to_10km)
        ci = cell_index.get_indexer(occ["cell_id"].astype(int))
        yi = occ["Year"].astype(int).values - year0
        keep = (ci >= 0) & (yi >= 0) & (yi < n_years)
        np.add.at(counts[s], (ci[keep], yi[keep]), 1)

    return Dataset(
        cells=cells,
        env=env,
        soil_cols=soil,
        species=list(species),
        target_region={sp: SPECIES_REGIONS[sp] for sp in species},
        counts=counts,
        year0=year0,
        neighbours=_neighbours(cells["cell_id"].to_numpy(), ncol),
        resolution=resolution,
        target_mask=target_mask,
        target_mask_inside=target_mask_inside,
    )


def load_cells(data_dir: str | Path, resolution: int = 5) -> pd.DataFrame:
    """Just the grid cells (cell_id, region, lon, lat, row, col; grid_id at 5 km). Fast.

    The same cells, in the same order, as `load_dataset(...).cells` at that resolution.
    """
    data_dir = Path(data_dir)
    if resolution == 10:
        lookup, cells_10km = _read_grids(data_dir)
        keep = cells_10km.loc[cells_10km["n_cells_5km_with_region"] > 0, "cell_10km"]
        return _cells_10km(cells_10km, lookup, keep)
    if resolution != 5:
        raise ValueError(f"resolution must be 5 or 10 km, not {resolution}")
    env_dir = data_dir / "env_predictors" / "gridded"
    f = sorted(env_dir.glob("gridden_env_*.csv"))[-1]
    check_real_file(f)
    df = pd.read_csv(f, usecols=["grid_id", "Region", "Longitude..WGS84.", "Latitude..WGS84."])
    df = df[df["Region"].notna()].rename(columns={
        "Region": "region", "Longitude..WGS84.": "lon", "Latitude..WGS84.": "lat"})
    df = df.sort_values("grid_id").reset_index(drop=True)
    return _with_grid_position(df[["grid_id", "region", "lon", "lat"]])

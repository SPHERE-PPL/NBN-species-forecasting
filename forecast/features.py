"""Feature groups for the (species, cell, year) panel.

Every feature for label year t uses only information from years <= t-1, so the
backtest has no look-ahead. Each group is a function registered with @feature_group;
columns are named "<group>__<name>", which makes include/exclude globs easy.

To add a feature: add a column in an existing group, or register a new group and
list it in `features.groups` in your config.
"""
from __future__ import annotations

import fnmatch
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree

from .data import CLIMATE, LANDUSE, TERRAIN, Dataset

GroupFn = Callable[["Precomputed", int, int, dict], dict[str, np.ndarray]]
FEATURE_GROUPS: dict[str, GroupFn] = {}

# NBN taxon group used as each species' own recording-effort measure (taxeff group).
TAXON_GROUP = {
    "Euplagia_quadripunctaria": "moths",
    "Fratercula_arctica": "birds",
    "Haliaeetus_albicilla": "birds",
    "Lutra_lutra": "mammals",
    "Pandion_haliaetus": "birds",
    "Pipistrellus_pipistrellus": "bats",
    "Sciurus_vulgaris": "mammals",
    "Triturus_cristatus": "amphibians",
    "Vipera_berus": "reptiles",
}
OUTSIDE_GB = "Northern Ireland"     # Irish grid: no OS grid references or OS Open Rivers coverage


def feature_group(name: str):
    def deco(fn: GroupFn) -> GroupFn:
        FEATURE_GROUPS[name] = fn
        return fn
    return deco


class Precomputed:
    """Arrays shared by all feature groups, computed once per dataset."""

    def __init__(self, ds: Dataset, cap: int, extra_dir: str | Path | None = None):
        self.ds = ds
        self.extra_dir = Path(extra_dir) if extra_dir else None
        self._extras: dict = {}
        occ = ds.counts > 0                                   # [S, C, Y]
        self.occ = occ
        S, C, Y = occ.shape
        zeros = np.zeros((S, C, 1), dtype=np.int32)
        # cs[..., k] = sum over years [0, k); windows ending before year index i are cs[i] - cs[i-w].
        self.occ_cs = np.concatenate([zeros, occ.cumsum(2, dtype=np.int32)], axis=2)
        self.cnt_cs = np.concatenate([zeros, ds.counts.cumsum(2, dtype=np.int32)], axis=2)
        effort = ds.counts.sum(0)                             # [C, Y] records of all species
        self.eff_cs = np.concatenate([np.zeros((C, 1), np.int64), effort.cumsum(1)], axis=1)
        self.effort = effort
        self.n_species = occ.sum(0)                           # [C, Y]
        # since[s, c, i] = years between i and the last recorded year before i (capped).
        since = np.full((S, C, Y + 1), cap, dtype=np.int16)
        last = np.full((S, C), -10_000, dtype=np.int32)
        for i in range(Y + 1):
            since[:, :, i] = np.minimum(i - last, cap)
            if i < Y:
                last = np.where(occ[:, :, i], i, last)
        self.since = since
        A = ds.neighbours
        self.nbr = A
        self.deg = np.maximum(np.asarray(A.sum(1)).ravel(), 1).astype(np.float32)
        codes, self.region_names = pd.factorize(ds.cells["region"])
        self.region_code = codes
        self.region_size = np.bincount(codes).astype(np.float32)
        # Cell centres in km on the grid (row/col times the cell size), for distance features.
        self.xy_km = ds.cells[["col", "row"]].to_numpy(np.float64) * ds.resolution
        self._tree = cKDTree(self.xy_km)
        self._rings: dict[int, sparse.csr_matrix] = {}

    def window(self, cs: np.ndarray, i: int, w: int) -> np.ndarray:
        """Sum over the w years before year index i (fewer at the start of the record)."""
        return cs[..., i] - cs[..., max(i - w, 0)]

    def lag(self, arr: np.ndarray, i: int, k: int) -> np.ndarray:
        j = i - k
        if j < 0:
            return np.zeros(arr.shape[:-1], dtype=arr.dtype)
        return arr[..., j]

    def nbr_mean(self, x: np.ndarray) -> np.ndarray:
        return (self.nbr @ x.astype(np.float32)) / self.deg

    def region_mean(self, x: np.ndarray) -> np.ndarray:
        sums = np.bincount(self.region_code, weights=x.astype(np.float64))
        return (sums / self.region_size)[self.region_code]

    def region_sum(self, x: np.ndarray) -> np.ndarray:
        return np.bincount(self.region_code, weights=x.astype(np.float64))[self.region_code]

    def within(self, radius_km: float) -> sparse.csr_matrix:
        """C x C matrix, 1 where another cell's centre is within radius_km (row-normalised later)."""
        if radius_km not in self._rings:
            pairs = self._tree.query_pairs(radius_km, output_type="ndarray")
            n = len(self.xy_km)
            i = np.concatenate([pairs[:, 0], pairs[:, 1]])
            j = np.concatenate([pairs[:, 1], pairs[:, 0]])
            self._rings[radius_km] = sparse.csr_matrix((np.ones(len(i), np.float32), (i, j)), shape=(n, n))
        return self._rings[radius_km]

    def dist_to(self, mask: np.ndarray, cap_km: float) -> np.ndarray:
        """Distance (km, centre to centre) from every cell to the nearest cell in mask; cap_km if none."""
        if not mask.any():
            return np.full(len(mask), cap_km, np.float32)
        d, _ = cKDTree(self.xy_km[mask]).query(self.xy_km, distance_upper_bound=cap_km)
        return np.minimum(d, cap_km).astype(np.float32)

    def env_mean(self, first: int, last: int, col: str) -> np.ndarray:
        """Mean of an env column over file years first..last (only the years that exist)."""
        key = ("env_mean", first, last, col)
        if key not in self._extras:
            yrs = [y for y in range(first, last + 1) if y in self.ds.env]
            self._extras[key] = (np.mean([self.ds.env[y][col].to_numpy() for y in yrs], axis=0)
                                 if yrs else np.full(len(self.ds.cells), np.nan))
        return self._extras[key]

    # ---- extra covariates (extra_data/, built by code/get_extra_covariates.py), loaded on first use

    def _extra_file(self, name: str) -> Path:
        if self.extra_dir is None:
            raise ValueError("Set extra_data_dir in the config to use the taxeff / rivers feature groups")
        path = self.extra_dir / name
        if not path.exists():
            raise FileNotFoundError(f"{path} not found; build it with `python code/get_extra_covariates.py`")
        return path

    def _to_cells(self, by_grid: pd.Series) -> np.ndarray:
        """Map per-5 km-cell values onto this dataset's cells (10 km cells sum their children).
        Cells outside Great Britain (no OS grid reference) are NaN."""
        cells = self.ds.cells
        if self.ds.resolution == 5:
            out = by_grid.reindex(cells["grid_id"]).fillna(0).to_numpy(dtype=np.float64, copy=True)
        else:
            kids = cells["grid_ids_5km"].str.split(";")
            out = np.array([by_grid.reindex(np.asarray(k, dtype=int)).fillna(0).sum() for k in kids])
        out[(cells["region"] == OUTSIDE_GB).to_numpy()] = np.nan
        return out

    def river_km(self) -> np.ndarray:
        if "river_km" not in self._extras:
            r = pd.read_csv(self._extra_file("river_km_5km.csv")).set_index("grid_id")["river_km"]
            self._extras["river_km"] = self._to_cells(r).astype(np.float32)
        return self._extras["river_km"]

    def landcover(self) -> pd.DataFrame:
        """Static habitat / access columns per cell (OS Open Zoomstack). Area shares are averaged
        over a 10 km cell's four 5 km children; counts and lengths are summed."""
        if "landcover" not in self._extras:
            df = pd.read_csv(self._extra_file("landcover_5km.csv")).set_index("grid_id")
            k = (self.ds.resolution // 5) ** 2
            self._extras["landcover"] = pd.DataFrame(
                {c: self._to_cells(df[c]) / (k if c.endswith("_frac") else 1) for c in df.columns})
        return self._extras["landcover"]

    def static(self, name: str, col: str) -> np.ndarray:
        """One column of a per-5 km-cell file in extra_data/ (summed over a 10 km cell's children)."""
        key = ("static", name, col)
        if key not in self._extras:
            df = pd.read_csv(self._extra_file(name)).set_index("grid_id")
            self._extras[key] = self._to_cells(df[col])
        return self._extras[key]

    def by_year(self, name: str, col: str) -> np.ndarray:
        """[C, Y] one column of a per-cell-and-year file in extra_data/ (0 where absent)."""
        key = ("by_year", name, col)
        if key not in self._extras:
            df = pd.read_csv(self._extra_file(name))
            a = np.zeros((len(self.ds.cells), self.ds.n_years))
            for year, dy in df.groupby("year"):
                i = self.ds.year_index(int(year))
                if 0 <= i < self.ds.n_years:
                    a[:, i] = self._to_cells(dy.set_index("grid_id")[col])
            self._extras[key] = a
        return self._extras[key]

    def recorders(self, col: str) -> np.ndarray:
        """[C, Y] distinct recorders or datasets per cell and year, over the nine contest species."""
        if "recorders" not in self._extras:
            df = pd.read_csv(self._extra_file("recorders_5km.csv.gz"))
            ds, C = self.ds, len(self.ds.cells)
            arrays = {c: np.zeros((C, ds.n_years)) for c in ("n_recorders", "n_datasets")}
            for year, dy in df.groupby("year"):
                i = ds.year_index(int(year))
                if 0 <= i < ds.n_years:
                    for c in arrays:
                        arrays[c][:, i] = self._to_cells(dy.set_index("grid_id")[c])
            self._extras["recorders"] = arrays
        return self._extras["recorders"][col]

    def taxon_effort(self, group: str) -> np.ndarray:
        """[C, Y] NBN records of a taxon group per cell and year (aligned to ds years; NaN where
        the download does not cover the year or the cell is outside GB)."""
        if "taxeff" not in self._extras:
            df = pd.read_csv(self._extra_file("taxon_effort_5km.csv.gz"))
            ds, C = self.ds, len(self.ds.cells)
            arrays = {}
            for g, d in df.groupby("group"):
                a = np.full((C, ds.n_years), np.nan)
                for year, dy in d.groupby("year"):
                    i = ds.year_index(int(year))
                    if 0 <= i < ds.n_years:
                        a[:, i] = self._to_cells(dy.set_index("grid_id")["records"])
                arrays[g] = a
            self._extras["taxeff"] = arrays
        return self._extras["taxeff"][group]


def _env(pc: Precomputed, t: int, cols: list[str], prefix: str) -> dict[str, np.ndarray]:
    env_year = t - 1
    if env_year not in pc.ds.env:
        raise KeyError(f"No env grid for {env_year} (needed for label year {t})")
    df = pc.ds.env[env_year]
    return {f"{prefix}__{c}": df[c].values for c in cols}


@feature_group("climate")
def climate(pc, s, t, params):
    """Last year's climate in the cell (HadUK): frost, humidity, vapour pressure, rain, sun, max and min temperature."""
    return _env(pc, t, CLIMATE, "climate")


@feature_group("landuse")
def landuse(pc, s, t, params):
    """Last year's land use in the cell (LUH2): anthropogenic and natural fractions."""
    return _env(pc, t, LANDUSE, "landuse")


@feature_group("terrain")
def terrain(pc, s, t, params):
    """Elevation in the cell: mean and range."""
    return _env(pc, t, TERRAIN, "terrain")


@feature_group("soil")
def soil(pc, s, t, params):
    """Soil (SoilGrids): clay, nitrogen, pH, sand and organic carbon at three depths."""
    return _env(pc, t, pc.ds.soil_cols, "soil")


@feature_group("loc")
def loc(pc, s, t, params):
    """The cell centre's longitude and latitude."""
    c = pc.ds.cells
    return {"loc__lon": c["lon"].values, "loc__lat": c["lat"].values}


@feature_group("hist")
def hist(pc, s, t, params):
    """The species' own record in this cell before year t."""
    i = pc.ds.year_index(t)
    out = {}
    for k in params["lags"]:
        out[f"hist__occ_lag{k}"] = pc.lag(pc.occ[s], i, k)
    for w in params["windows"]:
        out[f"hist__occ_frac_{w}y"] = pc.window(pc.occ_cs[s], i, w) / w
        out[f"hist__log_count_{w}y"] = np.log1p(pc.window(pc.cnt_cs[s], i, w))
    out["hist__ever"] = pc.occ_cs[s, :, i] > 0
    out["hist__years_since_last"] = pc.since[s, :, i]
    return out


@feature_group("nbr")
def nbr(pc, s, t, params):
    """Share of the 8 neighbouring cells with records of the species."""
    i = pc.ds.year_index(t)
    out = {"nbr__occ_lag1": pc.nbr_mean(pc.lag(pc.occ[s], i, 1))}
    for w in params["windows"]:
        out[f"nbr__occ_frac_{w}y"] = pc.nbr_mean(pc.window(pc.occ_cs[s], i, w) / w)
    return out


@feature_group("region")
def region(pc, s, t, params):
    """How widespread the species was in the cell's region and the UK last year(s)."""
    i = pc.ds.year_index(t)
    prev1 = pc.lag(pc.occ[s], i, 1)
    out = {
        "region__prev_lag1": pc.region_mean(prev1),
        "region__uk_prev_lag1": np.full(prev1.shape, prev1.mean(), dtype=np.float32),
    }
    for w in params["windows"]:
        out[f"region__prev_{w}y"] = pc.region_mean(pc.window(pc.occ_cs[s], i, w) / w)
    return out


@feature_group("effort")
def effort(pc, s, t, params):
    """Recording effort: records of all nine species in and around the cell."""
    i = pc.ds.year_index(t)
    out = {
        "effort__log_records_lag1": np.log1p(pc.lag(pc.effort, i, 1)),
        "effort__n_species_lag1": pc.lag(pc.n_species, i, 1),
    }
    for w in params["windows"]:
        recs = pc.window(pc.eff_cs, i, w)
        out[f"effort__log_records_{w}y"] = np.log1p(recs)
        out[f"effort__nbr_log_records_{w}y"] = np.log1p(pc.nbr_mean(recs))
    return out


@feature_group("taxeff")
def taxeff(pc, s, t, params):
    """Recording effort from all NBN records: all species, and the species' own taxon group
    (e.g. bats for pipistrelle). Counts sum the years before t; shares divide each year's count
    by the region's total that year, which removes the growth in recording over time
    (as in Somekh 2026, lucysom/NBN-species-forecasting)."""
    i = pc.ds.year_index(t)
    out = {}
    for name, group in (("all", "all"), ("own", TAXON_GROUP[pc.ds.species[s]])):
        a = pc.taxon_effort(group)
        for w in (1, 3, 5):
            yrs = a[:, max(i - w, 0):i]
            recs = yrs.sum(1) if yrs.shape[1] == w else np.full(len(a), np.nan)   # NaN when NaN years fall inside
            out[f"taxeff__log_{name}_{w}y"] = np.log1p(recs)
        # +0.5 per cell in both parts keeps the share finite in regions with no records that year.
        shares = [(a[:, j] + 0.5) / pc.region_sum(np.nan_to_num(a[:, j]) + 0.5) for j in range(i - 3, i) if j >= 0]
        out[f"taxeff__log_share_{name}_3y"] = np.log(np.mean(shares, axis=0)) if len(shares) == 3 else np.full(len(a), np.nan)
        out[f"taxeff__nbr_log_{name}_3y"] = np.log1p(pc.nbr_mean(np.nan_to_num(a[:, max(i - 3, 0):i].sum(1))))
    return out


@feature_group("rivers")
def rivers(pc, s, t, params):
    """Kilometres of river in the cell (OS Open Rivers watercourse links)."""
    return {"rivers__river_km": pc.river_km()}


@feature_group("range")
def range_edge(pc, s, t, params):
    """Where the species' range is: distance to the nearest recorded cell, and the share of
    cells recorded within 15 and 30 km. Unlike `nbr`, these still say something beyond the
    8 neighbours, e.g. ahead of a spreading range."""
    i = pc.ds.year_index(t)
    out = {}
    for w in (1, 3, 5):
        occ = pc.window(pc.occ_cs[s], i, w) > 0
        out[f"range__dist_km_{w}y"] = pc.dist_to(occ, cap_km=300.0)
    occ3 = (pc.window(pc.occ_cs[s], i, 3) > 0).astype(np.float32)
    for r in (15, 30):
        A = pc.within(r)
        out[f"range__occ_frac_{r}km_3y"] = (A @ occ3) / np.maximum(np.asarray(A.sum(1)).ravel(), 1)
    return out


@feature_group("growth")
def growth(pc, s, t, params):
    """Whether the species is spreading or retreating, and where its recent core is.

    Trees cannot extrapolate a trend from `region` levels alone: a species going 1 -> 10 -> 13
    recorded cells (White-tailed eagle after the 2019 Isle of Wight release) looks like any
    species at 13. These give the change directly: log ratio of recorded cells last year
    against the year before, and the last 3 years against the 3 before, in the cell's region
    and in the UK; and the distance to the centre of the species' records in the region over
    the last 3 years (300 km when there are none), for a species that roams around a home area.
    """
    i = pc.ds.year_index(t)
    occ = pc.occ[s]
    lag = lambda k: pc.lag(occ, i, k).astype(np.float64)
    w1, w2 = lag(1) + lag(2) + lag(3), lag(4) + lag(5) + lag(6)
    out = {}
    for name, a, b in (("1y", lag(1), lag(2)), ("3y", w1, w2)):
        out[f"growth__region_log_ratio_{name}"] = np.log((pc.region_sum(a) + 1) / (pc.region_sum(b) + 1)).astype(np.float32)
        out[f"growth__uk_log_ratio_{name}"] = np.full(len(a), np.log((a.sum() + 1) / (b.sum() + 1)), np.float32)
    n_reg = np.bincount(pc.region_code, weights=w1, minlength=len(pc.region_names))
    cx = np.bincount(pc.region_code, weights=w1 * pc.xy_km[:, 0], minlength=len(n_reg)) / np.maximum(n_reg, 1)
    cy = np.bincount(pc.region_code, weights=w1 * pc.xy_km[:, 1], minlength=len(n_reg)) / np.maximum(n_reg, 1)
    r = pc.region_code
    d = np.hypot(pc.xy_km[:, 0] - cx[r], pc.xy_km[:, 1] - cy[r])
    out["growth__dist_core_km"] = np.where(n_reg[r] > 0, np.minimum(d, 300.0), 300.0).astype(np.float32)
    return out


@feature_group("climchg")
def climchg(pc, s, t, params):
    """Climate change at the cell: last year against the 10 years before it (anomaly), and the
    last 5 years against the 5 before those (trend)."""
    e = t - 1
    out = {}
    for c in CLIMATE:
        last = pc.ds.env[e][c].to_numpy()
        out[f"climchg__{c}_anom10"] = last - pc.env_mean(e - 10, e - 1, c)
        out[f"climchg__{c}_trend10"] = pc.env_mean(e - 4, e, c) - pc.env_mean(e - 9, e - 5, c)
    return out


@feature_group("lucchg")
def lucchg(pc, s, t, params):
    """Land-use change: last year's anthropogenic land use minus 5 and 10 years earlier.
    (The nature_lu changes are exactly the negatives of these, so they are left out.)"""
    e = t - 1
    out = {}
    for c in ("anthrop_lu",):
        last = pc.ds.env[e][c].to_numpy()
        for k in (5, 10):
            out[f"lucchg__{c}_chg{k}"] = last - pc.env_mean(e - k, e - k, c)
    return out


@feature_group("coast")
def coast(pc, s, t, params):
    """Coast: how many of the 8 neighbouring cells are sea (no grid cell), and the distance to
    the nearest such coastal cell."""
    n_land = np.asarray(pc.nbr.sum(1)).ravel()
    n_sea = (8 - n_land).astype(np.float32)
    return {"coast__n_sea_nbrs": n_sea, "coast__dist_km": pc.dist_to(n_sea > 0, cap_km=300.0)}


@feature_group("recorders")
def recorders(pc, s, t, params):
    """Recording effort as people and schemes, from the nine species' raw NBN records: distinct
    recorders and datasets per cell last year, and summed over the last 5 years. Needs extra_data/."""
    i = pc.ds.year_index(t)
    out = {}
    for name in ("n_recorders", "n_datasets"):
        a = pc.recorders(name)
        out[f"recorders__{name}_lag1"] = a[:, i - 1] if i >= 1 else np.zeros(len(a))
        out[f"recorders__log_{name}_5y"] = np.log1p(a[:, max(i - 5, 0):i].sum(1))
    return out


@feature_group("landcover")
def landcover(pc, s, t, params):
    """Habitat from OS Open Zoomstack (current snapshot, so the same every year): share of the
    cell that is woodland, surface water, foreshore, urban, greenspace or national park, and the
    number of ponds (water bodies under 1 ha). Needs extra_data/."""
    lc = pc.landcover()
    out = {f"landcover__{c}": lc[c].to_numpy() for c in lc.columns if c.endswith("_frac")}
    out["landcover__log_n_ponds"] = np.log1p(lc["n_ponds"].to_numpy())
    return out


@feature_group("access")
def access(pc, s, t, params):
    """How easy the cell is to reach, a driver of where people record: km of road, and of A / B
    roads and motorways (OS Open Zoomstack), and residents in 2021 (UKCEH). Needs extra_data/."""
    lc = pc.landcover()
    return {"access__log_road_km": np.log1p(lc["road_km"].to_numpy()),
            "access__log_major_road_km": np.log1p(lc["major_road_km"].to_numpy()),
            "access__log_population": np.log1p(pc.static("population_5km.csv", "population"))}


@feature_group("protected")
def protected(pc, s, t, params):
    """Share of the cell inside a Site of Special Scientific Interest (England, Scotland, Wales):
    habitat quality, and places recorders visit. Needs extra_data/."""
    k = (pc.ds.resolution // 5) ** 2
    return {"protected__sssi_frac": pc.static("sssi_5km.csv", "sssi_frac") / k}


@feature_group("gcnsurvey")
def gcnsurvey(pc, s, t, params):
    """Natural England great crested newt eDNA pond surveys (England, 2017-2019) done before year
    t: ponds surveyed, ponds with newt eDNA, the share positive and the mean Habitat Suitability
    Index (NaN where no pond was surveyed). Needs extra_data/."""
    i = pc.ds.year_index(t)
    f = "gcn_ponds_5km.csv"
    n, pos, hsi = (pc.by_year(f, c)[:, :i].sum(1) for c in ("n_surveyed", "n_present", "hsi_sum"))
    with np.errstate(invalid="ignore", divide="ignore"):
        return {"gcnsurvey__log_n_surveyed": np.log1p(n), "gcnsurvey__log_n_present": np.log1p(pos),
                "gcnsurvey__share_present": np.where(n > 0, pos / n, np.nan),
                "gcnsurvey__mean_hsi": np.where(n > 0, hsi / n, np.nan),
                "gcnsurvey__nbr_log_present": np.log1p(pc.nbr_mean(pos))}


@feature_group("trend")
def trend(pc, s, t, params):
    """The label year itself. Trees cannot extrapolate it, but it lets them separate eras."""
    return {"trend__year": np.full(len(pc.ds.cells), t, np.float32)}


@feature_group("rrate")
def rrate(pc, s, t, params):
    """Reporting rate: how often the species was recorded when anyone recorded in the cell. History
    alone mixes a population that persists with recorders who keep coming back; dividing by effort
    separates them. NaN where none of the nine species was recorded in the window."""
    i = pc.ds.year_index(t)
    if "visited_cs" not in pc._extras:                      # years with any record of the nine species
        visited = (pc.effort > 0).astype(np.int32)
        pc._extras["visited_cs"] = np.concatenate([np.zeros((len(visited), 1), np.int32), visited.cumsum(1)], axis=1)
    out = {}
    with np.errstate(invalid="ignore", divide="ignore"):
        for w in params["windows"]:
            visits = pc.window(pc._extras["visited_cs"], i, w)
            out[f"rrate__years_{w}y"] = np.where(visits > 0, pc.window(pc.occ_cs[s], i, w) / visits, np.nan)
            recs = pc.window(pc.eff_cs, i, w)
            out[f"rrate__records_{w}y"] = np.where(recs > 0, pc.window(pc.cnt_cs[s], i, w) / recs, np.nan)
    return out


@feature_group("taxrate")
def taxrate(pc, s, t, params):
    """Reporting rate against all NBN recording of the species' taxon group (bats, terrestrial
    mammals, moths, ...), not just the nine contest species as in `rrate`: the share of years
    with any record of the group in which the species was recorded, and the species' share of
    the group's records. A much broader measure of whether anyone who would have reported it
    was looking. NaN where the group has no record in the window."""
    i = pc.ds.year_index(t)
    group = TAXON_GROUP[pc.ds.species[s]]
    key = f"taxrate_cs_{group}"
    if key not in pc._extras:
        te = np.nan_to_num(pc.taxon_effort(group), nan=0.0)          # [C, Y] group records
        z = np.zeros((len(te), 1))
        pc._extras[key] = (np.concatenate([z, (te > 0).cumsum(1)], axis=1),
                           np.concatenate([z, te.cumsum(1)], axis=1))
    years_cs, recs_cs = pc._extras[key]
    out = {}
    with np.errstate(invalid="ignore", divide="ignore"):
        for w in params["windows"]:
            yrs = pc.window(years_cs, i, w)
            out[f"taxrate__years_{w}y"] = np.where(yrs > 0, pc.window(pc.occ_cs[s], i, w) / yrs, np.nan).astype(np.float32)
            recs = pc.window(recs_cs, i, w)
            out[f"taxrate__records_{w}y"] = np.where(recs > 0, pc.window(pc.cnt_cs[s], i, w) / recs, np.nan).astype(np.float32)
    return out


@feature_group("climlag")
def climlag(pc, s, t, params):
    """Lagged and cumulative climate (ecological memory): the year before last, the mean of the last
    3 years, and the extremes of the last 3 years (most frost days, driest, hottest and coldest year).
    Uses env files up to t-1 only, like `climate`."""
    e = t - 1
    out = {}
    for c in CLIMATE:
        out[f"climlag__{c}_lag2"] = pc.env_mean(e - 1, e - 1, c)
        out[f"climlag__{c}_mean3"] = pc.env_mean(e - 2, e, c)
    yrs = [y for y in range(e - 2, e + 1) if y in pc.ds.env]
    for c, how in (("groundfrost", "max"), ("rainfall", "min"), ("tasmax", "max"), ("tasmin", "min")):
        a = np.stack([pc.ds.env[y][c].to_numpy() for y in yrs]) if yrs else np.full((1, len(pc.ds.cells)), np.nan)
        out[f"climlag__{c}_{how}3"] = getattr(np, how)(a, axis=0)
    return out


@feature_group("species")
def species(pc, s, t, params):
    n = len(pc.ds.cells)
    return {f"species__{sp}": np.full(n, sp_i == s, dtype=np.float32) for sp_i, sp in enumerate(pc.ds.species)}


def build_panel(pc: Precomputed, species: list[str], years: list[int], groups: list[str], params: dict):
    """Return X (features), y (1/0, -1 where the label year is not observed yet) and meta."""
    unknown = [g for g in groups if g not in FEATURE_GROUPS]
    if unknown:
        raise ValueError(f"Unknown feature groups {unknown}; available: {list(FEATURE_GROUPS)}")
    ds = pc.ds
    n = len(ds.cells)
    blocks, ys, metas = [], [], []
    for sp in species:
        s = ds.species.index(sp)
        for t in years:
            cols: dict[str, np.ndarray] = {}
            for g in groups:
                cols.update(FEATURE_GROUPS[g](pc, s, t, params))
            blocks.append(pd.DataFrame({k: np.asarray(v, dtype=np.float32) for k, v in cols.items()}))
            i = ds.year_index(t)
            ys.append(pc.occ[s, :, i].astype(np.int8) if i < ds.n_years else np.full(n, -1, np.int8))
            metas.append(pd.DataFrame({
                "species": sp,
                "resolution": ds.resolution,
                "cell_id": ds.cells["cell_id"].values,
                "region": ds.cells["region"].values,
                "lon": ds.cells["lon"].values,
                "lat": ds.cells["lat"].values,
                "year": t,
                "is_target": ds.target_mask[sp],
                "target_inside": ds.target_mask_inside[sp],
            }))
    X = pd.concat(blocks, ignore_index=True)
    meta = pd.concat(metas, ignore_index=True)
    meta["species"] = meta["species"].astype("category")
    return X, np.concatenate(ys), meta


def select_columns(columns, include: list[str], exclude: list[str]) -> list[str]:
    cols = list(columns)
    if include:
        cols = [c for c in cols if any(fnmatch.fnmatch(c, p) for p in include)]
    if exclude:
        cols = [c for c in cols if not any(fnmatch.fnmatch(c, p) for p in exclude)]
    if not cols:
        raise ValueError("Feature selection left no columns")
    return cols

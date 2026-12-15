"""Download and build the extra covariates in extra_data/ (standard library + numpy/pandas only).

    python code/get_extra_covariates.py effort   # NBN Atlas record counts per taxon group -> 5 km cells
    python code/get_extra_covariates.py rivers   # OS Open Rivers length -> 5 km cells
    python code/get_extra_covariates.py recorders  # distinct recorders / datasets from the contest's raw records
    python code/get_extra_covariates.py landcover  # OS Open Zoomstack woodland, water, urban, roads ... -> 5 km cells
    python code/get_extra_covariates.py population # UKCEH 1 km residential population 2021 -> 5 km cells
    python code/get_extra_covariates.py sssi       # SSSIs of England, Scotland and Wales -> share of each cell
    python code/get_extra_covariates.py gcn        # Natural England great crested newt eDNA pond surveys 2017-19
    python code/get_extra_covariates.py all

Outputs (5 km contest grid; 10 km values are sums over a 10 km cell's children):
    extra_data/taxon_effort_5km.csv.gz   grid_id, year, group, records   (non-zero rows only)
    extra_data/river_km_5km.csv          grid_id, river_km               (Great Britain cells)
    extra_data/recorders_5km.csv.gz      grid_id, year, n_recorders, n_datasets (cells with records)
    extra_data/landcover_5km.csv         grid_id, <layer>_frac ..., n_ponds, road_km, major_road_km
    extra_data/population_5km.csv        grid_id, population
    extra_data/sssi_5km.csv              grid_id, sssi_frac
    extra_data/gcn_ponds_5km.csv         grid_id, year, n_surveyed, n_present, hsi_sum (England, 2017-2019)

Raw downloads are cached in extra_data/raw/ (git-ignored), so reruns only fetch what is missing.
The NBN Atlas keeps receiving records, so a later download gives slightly different counts;
the built files are committed so runs are reproducible. Sources: extra_data/SOURCES.md.

Grid: contest 5 km cells are aligned to the British National Grid (EPSG:27700), with
cell edges at x = X0 + 5000*col and y = Y0 + 5000*row (checked against uk_grid_5km.gpkg),
and grid_id = row*132 + col + 1 (forecast/data.py).
"""
from __future__ import annotations

import json
import os
import sqlite3
import struct
import sys
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "extra_data"
RAW = OUT / "raw"

X0, Y0, CELL, NCOL = -116.1928, 5352.6, 5000.0, 132
YEARS = range(1995, 2026)

# NBN Atlas filter queries per group (same groups as Somekh 2026, lucysom/NBN-species-forecasting).
GROUPS = {
    "all": None,
    "birds": 'class:"Aves"',
    "mammals": 'class:"Mammalia"',
    "bats": 'order:"Chiroptera"',
    "moths": 'order:"Lepidoptera"',     # moths and butterflies
    "amphibians": 'class:"Amphibia"',
    "reptiles": 'class:"Reptilia"',
}
NBN_FACETS = "https://records-ws.nbnatlas.org/occurrences/facets/download"
OS_RIVERS = "https://api.os.uk/downloads/v1/products/OpenRivers/downloads?area=GB&format=GeoPackage&redirect"
USER_AGENT = "nbn-species-forecasting-contest/1.0"


def grid_id(easting: np.ndarray, northing: np.ndarray) -> np.ndarray:
    col = np.floor((easting - X0) / CELL).astype(np.int64)
    row = np.floor((northing - Y0) / CELL).astype(np.int64)
    gid = row * NCOL + col + 1
    return np.where((col >= 0) & (col < NCOL) & (row >= 0), gid, -1)


# ---------------------------------------------------------------- NBN effort

_LETTERS = "ABCDEFGHJKLMNOPQRSTUVWXYZ"     # OS grid letters skip I


def gridref_1km_centre(refs: pd.Series) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Centre (easting, northing) of GB 1 km grid references like 'SU1234'; ok mask for valid ones."""
    ok = refs.str.fullmatch(r"[A-HJ-Z]{2}\d{4}").fillna(False).to_numpy()
    r = refs[ok]
    l1 = r.str[0].map(_LETTERS.index).to_numpy()
    l2 = r.str[1].map(_LETTERS.index).to_numpy()
    e100 = ((l1 - 2) % 5) * 5 + (l2 % 5)
    n100 = (19 - (l1 // 5) * 5) - (l2 // 5)
    e = np.full(len(refs), np.nan)
    n = np.full(len(refs), np.nan)
    e[ok] = e100 * 100_000 + r.str[2:4].astype(int).to_numpy() * 1000 + 500
    n[ok] = n100 * 100_000 + r.str[4:6].astype(int).to_numpy() * 1000 + 500
    return e, n, ok


def _fetch(url: str, tries: int = 4) -> bytes:
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=300) as r:
                return r.read()
        except Exception as e:                       # network hiccup: back off and retry
            if k == tries - 1:
                raise
            print(f"  retry after {e}", flush=True)
            time.sleep(5 * (k + 1))


def download_effort() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for group, fq_group in GROUPS.items():
        for year in YEARS:
            f = RAW / f"nbn_{group}_{year}.csv"
            if f.exists():
                continue
            fq = [f"year:{year}", '-occurrence_status:"absent"'] + ([fq_group] if fq_group else [])
            url = (NBN_FACETS + "?q=" + urllib.parse.quote("*:*")
                   + "".join("&fq=" + urllib.parse.quote(q) for q in fq)
                   + "&facets=grid_ref_1000&count=true&lookup=false")
            data = _fetch(url)
            f.write_bytes(data)
            print(f"{group} {year}: {data.count(b'\n') - 1} squares", flush=True)
            time.sleep(1)                            # be polite to the API


def build_effort() -> Path:
    pieces = []
    for group in GROUPS:
        for year in YEARS:
            d = pd.read_csv(RAW / f"nbn_{group}_{year}.csv", dtype={0: str})
            d.columns = ["gridref", "records"]
            e, n, ok = gridref_1km_centre(d["gridref"].astype(str))
            d = d[ok].assign(grid_id=grid_id(e[ok], n[ok]))
            d = d[d["grid_id"] > 0].groupby("grid_id", as_index=False)["records"].sum()
            pieces.append(d.assign(year=year, group=group))
    out = pd.concat(pieces)[["grid_id", "year", "group", "records"]]
    path = OUT / "taxon_effort_5km.csv.gz"
    out.to_csv(path, index=False, compression={"method": "gzip", "mtime": 0})
    print(f"Wrote {path} ({len(out):,} rows)")
    return path


# ---------------------------------------------------------------- OS Open Rivers

def _gpkg_wkb(blob: bytes) -> memoryview:
    """Strip the GeoPackage header from a geometry blob, leaving standard WKB."""
    flags = blob[3]
    env = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}[(flags >> 1) & 0b111]
    return memoryview(blob)[8 + env:]


def _linestrings(wkb: memoryview, off: int = 0):
    """Yield (n, dims, coords array) for each LineString in a (Multi)LineString WKB."""
    bo = "<" if wkb[off] == 1 else ">"
    (gtype,) = struct.unpack_from(bo + "I", wkb, off + 1)
    has_z = bool(gtype & 0x80000000) or (gtype % 10000) // 1000 in (1, 3)
    has_m = bool(gtype & 0x40000000) or (gtype % 10000) // 1000 in (2, 3)
    base = (gtype & 0x0FFFFFFF) % 1000
    dims = 2 + has_z + has_m
    off += 5
    if base == 2:
        (n,) = struct.unpack_from(bo + "I", wkb, off)
        xy = np.frombuffer(wkb, dtype=np.dtype(bo + "f8"), count=n * dims, offset=off + 4).reshape(n, dims)
        yield xy[:, :2], off + 4 + 8 * n * dims
    elif base == 5:
        (k,) = struct.unpack_from(bo + "I", wkb, off)
        off += 4
        for _ in range(k):
            for xy, off in _linestrings(wkb, off):
                yield xy, off
    else:
        raise ValueError(f"Unexpected WKB geometry type {gtype}")


def build_rivers() -> Path:
    RAW.mkdir(parents=True, exist_ok=True)
    zpath = RAW / "oprvrs_gpkg_gb.zip"
    if not zpath.exists():
        print("Downloading OS Open Rivers ...", flush=True)
        zpath.write_bytes(_fetch(OS_RIVERS))
    gpkg = RAW / "oprvrs_gb.gpkg"
    if not gpkg.exists():
        with zipfile.ZipFile(zpath) as z:
            name = next(n for n in z.namelist() if n.endswith(".gpkg"))
            gpkg.write_bytes(z.read(name))
    con = sqlite3.connect(gpkg)
    table = next(t for (t,) in con.execute("SELECT table_name FROM gpkg_contents") if "watercourse_link" in t)
    geom_col = con.execute("SELECT column_name FROM gpkg_geometry_columns WHERE table_name=?", (table,)).fetchone()[0]

    # Each segment's length is split into pieces of <= 50 m, and each piece is credited to
    # the cell holding its midpoint, so segments crossing a cell edge are shared correctly.
    starts, ends = [], []
    for (blob,) in con.execute(f'SELECT "{geom_col}" FROM "{table}"'):
        for xy, _ in _linestrings(_gpkg_wkb(blob)):
            starts.append(xy[:-1])
            ends.append(xy[1:])
    s = _pieces_by_cell(np.concatenate(starts), np.concatenate(ends))
    out = pd.DataFrame({"grid_id": s.index.astype(int), "river_km": s.to_numpy()})
    path = OUT / "river_km_5km.csv"
    out.to_csv(path, index=False, float_format="%.3f")
    print(f"Wrote {path} ({len(out):,} cells, {out['river_km'].sum():,.0f} km)")
    return path


# ---------------------------------------------------------------- OS Open Zoomstack

OS_ZOOMSTACK = "https://api.os.uk/downloads/v1/products/OpenZoomstack/downloads?area=GB&format=GeoPackage&redirect"
# Zoomstack polygon layers -> share of the 5 km cell they cover. Zoomstack stores some layers
# at several generalisation levels (column `type`: Local / Regional / National) that overlap,
# so only the most detailed level is used (the SQL filter after each layer).
ZOOMSTACK_AREAS = {
    "woodland": "type = 'Local'",
    "surfacewater": "type = 'Local'",
    "foreshore": None,
    "urban_areas": "type = 'Regional'",
    "greenspace": None,                 # parks, playing fields, allotments ... (no overlap)
    "national_parks": None,
}
# Roads: public roads only (no 'Restricted' private roads); motorways come from the national
# layer, whose 'Primary' rows repeat A roads already in the regional layer.
ZOOMSTACK_ROADS = {
    "road_km": [("roads_local", "type IN ('Local', 'Minor')"), ("roads_regional", "type IN ('A Road', 'B Road')"),
                ("roads_national", "type = 'Motorway'")],
    "major_road_km": [("roads_regional", "type IN ('A Road', 'B Road')"), ("roads_national", "type = 'Motorway'")],
}
POND_MAX_M2 = 10_000          # surface-water polygons under 1 ha count as ponds


def _cell_xy(gid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """South-west corner of contest 5 km cells."""
    return X0 + CELL * ((gid - 1) % NCOL), Y0 + CELL * ((gid - 1) // NCOL)


def _gpkg_geoms(con: sqlite3.Connection, table: str, where: str | None = None):
    """Geometries of a GeoPackage table. Curved types (CircularString, CurvePolygon,
    MultiSurface ..., WKB codes 8-12), which shapely cannot read, are skipped with a note."""
    import shapely
    geom_col = con.execute("SELECT column_name FROM gpkg_geometry_columns WHERE table_name=?", (table,)).fetchone()[0]
    sql = f'SELECT "{geom_col}" FROM "{table}"' + (f" WHERE {where}" if where else "")
    blobs, curved = [], 0
    for (b,) in con.execute(sql):
        if b is None:
            continue
        w = _gpkg_wkb(b)
        (gtype,) = struct.unpack_from("<I" if w[0] == 1 else ">I", w, 1)
        if (gtype & 0x0FFFFFFF) % 1000 in (8, 9, 10, 11, 12):
            curved += 1
            continue
        blobs.append(bytes(w))
    if curved:
        print(f"  {table}: skipped {curved} curved geometries", flush=True)
    return shapely.from_wkb(blobs)


def _area_by_cell(geoms) -> pd.Series:
    """Exact area (m2) of polygons inside each 5 km cell: every polygon is cut by the cells its
    bounding box overlaps."""
    import shapely
    b = shapely.bounds(geoms)
    c0 = np.floor((b[:, 0] - X0) / CELL).astype(int); c1 = np.floor((b[:, 2] - X0) / CELL).astype(int)
    r0 = np.floor((b[:, 1] - Y0) / CELL).astype(int); r1 = np.floor((b[:, 3] - Y0) / CELL).astype(int)
    n = (c1 - c0 + 1) * (r1 - r0 + 1)
    pi = np.repeat(np.arange(len(geoms)), n)
    k = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)          # position within each polygon's block
    w = np.repeat(c1 - c0 + 1, n)
    col, row = np.repeat(c0, n) + k % w, np.repeat(r0, n) + k // w
    gid = row * NCOL + col + 1
    ok = (col >= 0) & (col < NCOL) & (row >= 0)
    pi, gid = pi[ok], gid[ok]
    x, y = _cell_xy(gid)
    area = np.empty(len(pi))
    for s in range(0, len(pi), 200_000):                             # chunks keep memory bounded
        sl = slice(s, s + 200_000)
        boxes = shapely.box(x[sl], y[sl], x[sl] + CELL, y[sl] + CELL)
        area[sl] = shapely.area(shapely.intersection(geoms[pi[sl]], boxes))
    return pd.Series(area).groupby(gid).sum()


def _length_by_cell(geoms) -> pd.Series:
    """Line length (km) per 5 km cell, split into <= 50 m pieces credited to the cell of their midpoint."""
    import shapely
    xy, idx = shapely.get_coordinates(geoms, return_index=True)
    same = idx[1:] == idx[:-1]
    a, b = xy[:-1][same], xy[1:][same]
    return _pieces_by_cell(a, b)


def _pieces_by_cell(a: np.ndarray, b: np.ndarray) -> pd.Series:
    seg = np.hypot(*(b - a).T)
    k = np.maximum(np.ceil(seg / 50.0), 1).astype(np.int64)
    rep = np.repeat(np.arange(len(seg)), k)
    first = np.repeat(np.cumsum(k) - k, k)
    frac = (np.arange(len(rep)) - first + 0.5) / k[rep]
    mid = a[rep] + (b - a)[rep] * frac[:, None]
    gid = grid_id(mid[:, 0], mid[:, 1])
    km = (seg / k)[rep] / 1000
    keep = gid > 0
    return pd.Series(km[keep]).groupby(gid[keep]).sum()


def build_landcover() -> Path:
    """Habitat and access per contest 5 km cell from OS Open Zoomstack (a current snapshot)."""
    import shapely
    RAW.mkdir(parents=True, exist_ok=True)
    zpath = RAW / "OS_Open_Zoomstack.zip"
    if not zpath.exists():
        print("Downloading OS Open Zoomstack (4.3 GB) ...", flush=True)
        with urllib.request.urlopen(urllib.request.Request(OS_ZOOMSTACK, headers={"User-Agent": USER_AGENT})) as r, \
                open(zpath, "wb") as f:
            while chunk := r.read(1 << 24):
                f.write(chunk)
    gpkg = RAW / "OS_Open_Zoomstack.gpkg"
    if not gpkg.exists():
        with zipfile.ZipFile(zpath) as z:
            name = next(n for n in z.namelist() if n.endswith(".gpkg"))
            with z.open(name) as src, open(gpkg, "wb") as dst:
                while chunk := src.read(1 << 24):
                    dst.write(chunk)
    con = sqlite3.connect(gpkg)
    tables = {t for (t,) in con.execute("SELECT table_name FROM gpkg_contents")}
    cols = {}
    for layer, where in ZOOMSTACK_AREAS.items():
        g = _gpkg_geoms(con, layer, where)
        g = shapely.make_valid(g)
        cols[f"{layer}_frac"] = (_area_by_cell(g) / CELL ** 2).clip(upper=1)   # small overlaps within a level
        if layer == "surfacewater":
            ponds = g[shapely.area(g) < POND_MAX_M2]
            c = shapely.centroid(ponds)
            gid = grid_id(shapely.get_x(c), shapely.get_y(c))
            cols["n_ponds"] = pd.Series(1, index=gid[gid > 0]).groupby(level=0).sum()
        print(f"{layer}: {len(g):,} polygons", flush=True)
    for name, layers in ZOOMSTACK_ROADS.items():
        missing = [l for l, _ in layers if l not in tables]
        if missing:
            raise ValueError(f"Zoomstack has no layer {missing}; layers: {sorted(tables)}")
        cols[name] = pd.concat([_length_by_cell(_gpkg_geoms(con, l, w)) for l, w in layers]).groupby(level=0).sum()
        print(f"{name}: {cols[name].sum():,.0f} km", flush=True)
    out = pd.DataFrame(cols).fillna(0).rename_axis("grid_id").reset_index()
    out["grid_id"] = out["grid_id"].astype(int)
    path = OUT / "landcover_5km.csv"
    out.to_csv(path, index=False, float_format="%.5g")
    print(f"Wrote {path} ({len(out):,} cells)")
    return path


# ---------------------------------------------------------------- population, SSSIs, newt pond surveys

UKCEH_POPULATION = "https://data-package.ceh.ac.uk/data/7beefde9-c520-4ddf-897a-0167e8918595.zip"
SSSI_SOURCES = {
    "england": "https://environment.data.gov.uk/api/file/download?fileDataSetId=2e2d1185-1acb-469d-9f88-9f54e2506a5d"
               "&fileName=Sites_of_Special_Scientific_Interest_England.gpkg.zip",
    "scotland": "https://gis-downloads.nature.scot/SSSI_SCOTLAND_GPKG_27700.zip",
    "wales": "https://datamap.gov.wales/geoserver/ows?service=WFS&version=2.0.0&request=GetFeature"
             "&typeNames=inspire-nrw:NRW_SSSI&outputFormat=application/json&srsName=EPSG:27700",
}
GCN_PONDS = ("https://environment.data.gov.uk/api/file/download?fileDataSetId=39bfada8-9234-43d8-ac96-b6b3975c5f00"
             "&fileName=Great_Crested_Newt_eDNA_Habitat_Suitability_Index_Pond_Surveys_for_District_Level_Licensing"
             "_2017_2018_2019.gpkg.zip")


def _download(url: str, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        print(f"Downloading {path.name} ...", flush=True)
        path.write_bytes(_fetch(url))
    return path


def _unzip(zpath: Path, suffix: str) -> Path:
    """Extract the first member ending in `suffix` next to the zip (once) and return its path."""
    with zipfile.ZipFile(zpath) as z:
        name = next(n for n in z.namelist() if n.endswith(suffix))
        out = zpath.parent / Path(name).name
        if not out.exists():
            out.write_bytes(z.read(name))
    return out


def build_population() -> Path:
    """UKCEH 1 km residential population 2021 (Carnell et al. 2025), summed into 5 km cells by
    pixel centre. The GeoTIFF is on the British National Grid; its georeferencing is read from
    the GeoTIFF tags (pixel size, top-left corner)."""
    from PIL import Image
    tif = _unzip(_download(UKCEH_POPULATION, RAW / "population" / "pop.zip"), ".tif")
    im = Image.open(tif)
    sx, sy = im.tag_v2[33550][:2]                 # ModelPixelScaleTag
    x0, y0 = im.tag_v2[33922][3:5]                # ModelTiepointTag: raster (0, 0) -> (x0, y0)
    a = np.array(im, dtype=np.float64)
    r, c = np.nonzero(np.nan_to_num(a) > 0)
    e = x0 + (c + 0.5) * sx
    n = y0 - (r + 0.5) * sy
    gid = grid_id(e, n)
    keep = gid > 0
    s = pd.Series(a[r, c][keep]).groupby(gid[keep]).sum()
    out = pd.DataFrame({"grid_id": s.index.astype(int), "population": s.round(1).to_numpy()})
    path = OUT / "population_5km.csv"
    out.to_csv(path, index=False)
    print(f"Wrote {path} ({len(out):,} cells, {out['population'].sum():,.0f} people)")
    return path


def build_sssi() -> Path:
    """Share of each 5 km cell inside a Site of Special Scientific Interest (England, Scotland,
    Wales; British National Grid)."""
    import shapely
    geoms = []
    for country, url in SSSI_SOURCES.items():
        if country == "wales":
            path = _download(url, RAW / "sssi_wales" / "sssi.geojson")
            feats = json.loads(path.read_text())["features"]
            g = np.array([shapely.geometry.shape(f["geometry"]) for f in feats if f["geometry"]])
        else:
            gpkg = _unzip(_download(url, RAW / f"sssi_{country}" / "sssi.gpkg.zip"), ".gpkg")
            con = sqlite3.connect(gpkg)
            table = con.execute("SELECT table_name FROM gpkg_geometry_columns").fetchone()[0]
            g = _gpkg_geoms(con, table)
        print(f"SSSI {country}: {len(g):,} polygons", flush=True)
        geoms.append(g)
    g = shapely.make_valid(np.concatenate(geoms))
    frac = (_area_by_cell(g) / CELL ** 2).clip(upper=1)
    out = pd.DataFrame({"grid_id": frac.index.astype(int), "sssi_frac": frac.to_numpy()})
    path = OUT / "sssi_5km.csv"
    out.to_csv(path, index=False, float_format="%.5g")
    print(f"Wrote {path} ({len(out):,} cells, {(out['sssi_frac'].sum() * 25):,.0f} km2)")
    return path


def build_gcn() -> Path:
    """Natural England great crested newt eDNA pond surveys for District Level Licensing
    (England, 2017-2019): ponds surveyed, ponds with newt eDNA present, and summed Habitat
    Suitability Index per 5 km cell and survey year."""
    gpkg = _unzip(_download(GCN_PONDS, RAW / "gcn" / "gcn.gpkg.zip"), ".gpkg")
    con = sqlite3.connect(gpkg)
    table = con.execute("SELECT table_name FROM gpkg_contents").fetchone()[0]
    d = pd.read_sql(f'SELECT yearsurvey AS year, easting, northing, gcn_occ, hsi_score FROM "{table}"', con)
    d["grid_id"] = grid_id(d["easting"].to_numpy(float), d["northing"].to_numpy(float))
    d = d[d["grid_id"] > 0]
    d["present"] = d["gcn_occ"].eq("present")
    d["hsi"] = pd.to_numeric(d["hsi_score"], errors="coerce")
    out = (d.groupby(["grid_id", "year"])
            .agg(n_surveyed=("present", "size"), n_present=("present", "sum"), hsi_sum=("hsi", "sum"))
            .reset_index())
    path = OUT / "gcn_ponds_5km.csv"
    out.to_csv(path, index=False, float_format="%.4g")
    print(f"Wrote {path} ({len(out):,} cell-years, {out['n_surveyed'].sum():,} ponds, {out['n_present'].sum():,} present)")
    return path


# ---------------------------------------------------------------- recorders

def build_recorders() -> Path:
    """Distinct recorders and datasets per 5 km cell and year, pooled over the nine species.

    Reads the contest data: each species' raw NBN download (records-*.csv, which has Recorder
    and Dataset name) joined on Occurrence ID to its processed file (which has grid_id and
    Year). Recorder names that are blank or withheld are not counted.
    """
    data = Path(os.environ.get("NBN_DATA_DIR") or ROOT / "data") / "NBN-atlas" / "species"
    pieces = []
    for sp_dir in sorted(p for p in data.iterdir() if p.is_dir()):
        raw_path = max(sp_dir.glob("records-*.csv"))
        proc_path = sp_dir / f"{sp_dir.name.lower()}_processed.csv"
        raw = pd.read_csv(raw_path, usecols=["Occurrence ID", "Recorder", "Dataset name"], dtype=str)
        raw = raw.drop_duplicates("Occurrence ID")
        proc = pd.read_csv(proc_path, usecols=["Occurrence.ID", "grid_id", "Year"], dtype={"Occurrence.ID": str})
        d = proc.merge(raw, left_on="Occurrence.ID", right_on="Occurrence ID", how="left")
        print(f"{sp_dir.name}: {len(proc):,} records, {d['Dataset name'].notna().mean():.1%} joined", flush=True)
        pieces.append(d[["grid_id", "Year", "Recorder", "Dataset name"]])
    d = pd.concat(pieces)
    rec = d["Recorder"].str.strip()
    d["Recorder"] = rec.where(rec.notna() & (rec != "") & ~rec.str.contains("withheld", case=False, na=True))
    out = (d.groupby(["grid_id", "Year"])
            .agg(n_recorders=("Recorder", "nunique"), n_datasets=("Dataset name", "nunique"))
            .reset_index().rename(columns={"Year": "year"}))
    path = OUT / "recorders_5km.csv.gz"
    out.to_csv(path, index=False, compression={"method": "gzip", "mtime": 0})
    print(f"Wrote {path} ({len(out):,} rows)")
    return path


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("effort", "all"):
        download_effort()
        build_effort()
    if what in ("rivers", "all"):
        build_rivers()
    if what in ("landcover", "all"):
        build_landcover()
    if what in ("population", "all"):
        build_population()
    if what in ("sssi", "all"):
        build_sssi()
    if what in ("gcn", "all"):
        build_gcn()
    if what in ("recorders", "all"):
        build_recorders()

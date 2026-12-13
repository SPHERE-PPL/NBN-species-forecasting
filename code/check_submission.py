"""Check the forecast files in a submission folder before committing them.

    python code/check_submission.py [submission]

For each of the nine species: exactly one file, the expected columns and row count (every
target-region 5 km cell; at 10 km every cell touching the region, with in_region marking the
ones the organisers score, more than half the cell in the region), unique ids, and
probabilities that are finite and inside (0, 1). Exits non-zero on any failure.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from forecast.config import SPECIES_REGIONS, SPECIES_RESOLUTION_KM  # noqa: E402

YEAR = 2026
COLS_5 = ["grid_id", "Region", "Longitude..WGS84.", "Latitude..WGS84.", f"occurrence_probability_{YEAR}", "forecast_year"]
COLS_10 = ["cell_10km", "grid_ids_5km", "in_region", *COLS_5[1:]]
ROWS = {("South East", 5): 762, ("South East", 10): 227, ("Scotland", 10): 907}
IN_REGION = {("South East", 10): 177, ("Scotland", 10): 724}


def check(folder: Path) -> list[str]:
    errors = []
    for sp, region in SPECIES_REGIONS.items():
        res = SPECIES_RESOLUTION_KM[sp]
        files = sorted(folder.glob(f"forecast_{sp.lower()}_{YEAR}_*.csv"))
        if len(files) != 1:
            errors.append(f"{sp}: {len(files)} files")
            continue
        df = pd.read_csv(files[0])
        cols, idc = (COLS_10, "cell_10km") if res == 10 else (COLS_5, "grid_id")
        p = df.get(f"occurrence_probability_{YEAR}", pd.Series(dtype=float)).to_numpy(float)
        problems = [
            (list(df.columns) != cols, f"columns {list(df.columns)}"),
            (len(df) != ROWS[(region, res)], f"{len(df)} rows, expected {ROWS[(region, res)]}"),
            (idc in df and df[idc].duplicated().any(), "duplicate ids"),
            ((df.get("Region") != region).any(), "Region is not the target region"),
            ((df.get("forecast_year") != YEAR).any(), "forecast_year"),
            (not np.isfinite(p).all() or not ((p > 0) & (p < 1)).all(), "probabilities missing or outside (0, 1)"),
            (res == 10 and int(df.get("in_region", pd.Series(dtype=bool)).sum()) != IN_REGION.get((region, res)),
             "in_region count"),
        ]
        errors += [f"{files[0].name}: {msg}" for bad, msg in problems if bad]
        if not any(bad for bad, _ in problems):
            print(f"ok  {files[0].name}: {len(df)} rows, mean p {p.mean():.4f}")
    return errors


if __name__ == "__main__":
    errs = check(Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "submission")
    for e in errs:
        print("FAIL", e)
    sys.exit(1 if errs else 0)

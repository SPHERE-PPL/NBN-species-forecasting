# Processed occurrence files v2: Osprey and Adder at 5 km and 10 km

The organisers model and validate **Pandion haliaetus** (Osprey, target Scotland) and **Vipera berus** (Adder, target South East) at 10 km (issue #2 and the README on upstream main). Every other species stays at 5 km.

This branch rebuilds the processed files for those two species from the raw NBN downloads. Since December it rebuilds all nine (a 5 km file for the seven 5 km species, read with `configs/clean_records.yaml`; see `docs/model_improvements.md`). It produces a 5 km and a 10 km version of each, plus lookup tables for the contest's 10 km grid. The organisers' `*_processed.csv` files and the other seven species are unchanged.

```bash
python code/process_species_v2.py     # needs pandas, geopandas, pyproj; about 1 minute
```

Inputs: `data/NBN-atlas/species/<Species>/records-2026-08-04.csv` and `data/uk_grid_5km.gpkg`. The gpkg came from upstream main on 2026-11-27, so run `git lfs pull upstream` if it is still a pointer file.

## Why the old processed files can't be used for these two species

The organisers' files were made in September with the old `code/env-data-processing.R`, before upstream removed the ≤ 5 km uncertainty filter on 2026-11-27. They have not been regenerated since.

| Problem in the old files | Effect | v2 |
|---|---|---|
| Uncertainty ≤ 5000 m | Records blurred to a 10 km square (uncertainty 7071 m) are dropped: Osprey keeps 15 of 33,863 records, Adder 6,670 of 30,086 | **≤ 7072 m**, matching the truth filter (grid size ≤ 10 km) |
| No upper year bound | 2026 records only disappeared because their environment values were NA and `drop_na()` removed them | **1970–2025, stated explicitly** |
| Environment is read for `Year − 1`, then `drop_na()` | Every 1970 record is lost, because there is no 1969 climate layer | No per-record environment and no `drop_na()`. The pipeline reads environment from `data/env_predictors/gridded/` |
| `distinct(Occurrence.ID)` | Occurrence IDs are only unique within a dataset. Every shared ID here is a different record from another dataset (85 Osprey rows, 610 Adder rows) | Duplicates are dropped on **(Dataset ID, Occurrence ID)**. Nothing is removed in these downloads |
| Up to 100 records per cell, sampled across all years | A busy cell can lose every record in some year, which makes a false 0 | **No cap.** The target is "recorded in this cell and year", so a cap adds nothing. See [Sampling bias and the cap](#sampling-bias-and-the-cap) |

## The contest 10 km grid

This follows the organisers' method (b). The grid starts at the lower-left corner of the `uk_grid_5km.gpkg` bounding box (x = −116.193, y = 15352.6, EPSG:27700), with 10 km cells.

**It is not the OSGR 10 km grid.** Its y lines are 5 km + 353 m away from the British National Grid lines, so each contest cell covers half of each of two OSGR squares. Never use the `OSGR 10km` column to assign cells.

- `grid_id = 132 × (row + 2) + col + 1`, where row and col count 5 km steps from the gpkg corner. The script checks this.
- Each 10 km cell holds up to four 5 km cells: `ix_10km = col // 2`, `iy_10km = row // 2`.
- `cell_10km = iy_10km × 66 + ix_10km + 1`. This ID is ours; the organisers have not published 10 km cell IDs.
- The grid has 9,761 cells at 5 km and 2,695 cells at 10 km.

The border rule for target regions is still open with the organisers, so both versions are kept:

| Target region | 10 km cells touching it | 10 km cells fully inside |
|---|---|---|
| South East (Adder) | 227 | 189 |
| Scotland (Osprey) | 907 | 899 |

`touches_<region>` means at least one 5 km child cell is in the region. `inside_<region>` means every child cell that has a region is in it. Use `n_cells_5km_<region>` to apply another rule.

## Files

All files are under `data/`, so Git LFS tracks them.

**`NBN-atlas/species/<Species>/<species>_processed_5km_v2.csv`**: one row per record whose point lies inside a 5 km cell. Columns: `NBN.Atlas.record.ID` (unique key), `Occurrence.ID`, `Scientific.name`, `Event.Date`, `Day`, `Month`, `Year`, `Latitude..WGS84.`, `Longitude..WGS84.`, `Coordinate.Uncertainty..m.`, `Dataset.ID`, `Dataset.name`, `grid_id`, `Region`, `cell_10km`.
It works directly with the pipeline, which only reads `Year` and `grid_id`.

**`NBN-atlas/species/<Species>/<species>_processed_10km_v2.csv`**: one row per record whose point lies inside a 10 km cell. The columns are the same, plus `in_5km_grid`.
- When `in_5km_grid` is False, the point lies in a 10 km cell but in none of its 5 km cells. These are mostly coastal 5 km cells that the gpkg leaves out, such as Poole Harbour (OSGR SY98 and SY99).
- Those rows have no `grid_id` or `Region`. Use `cells_10km.csv` to decide whether the cell is in the target region.

**`grids/grid_5km_to_10km.csv`**: one row per 5 km cell. Columns: `grid_id`, `Region`, `col_5km`, `row_5km`, `cell_10km`, `ix_10km`, `iy_10km`.

**`grids/cells_10km.csv`**: one row per 10 km cell.
- Position: `cell_10km`, `ix_10km`, `iy_10km`, `x_min`, `y_min`, `x_centre`, `y_centre` (EPSG:27700), `longitude`, `latitude` (centre, WGS84).
- Children and regions: `n_cells_5km`, `n_cells_5km_with_region`, `regions`, `majority_region`.
- Target flags: `n_cells_5km_<region>`, `touches_<region>`, `inside_<region>` for south_east and scotland.

**`sampling_bias/*.csv`**: hotspot and cap analysis for all nine species. See [Sampling bias and the cap](#sampling-bias-and-the-cap).

**`processed_v2_funnel.csv`**: records left after each step.

| Step | Osprey | Adder |
|---|---:|---:|
| raw download | 33,974 | 31,374 |
| year 1970–2025 | 33,863 | 30,086 |
| verified identification | 33,863 | 30,086 |
| unique (dataset, occurrence ID) | 33,863 | 30,086 |
| has coordinates | 33,863 | 30,086 |
| coordinate uncertainty ≤ 7072 m | 33,863 | 30,086 |
| inside the 5 km grid → **5 km file** | **28,889** | **26,654** |
| inside the 10 km grid → **10 km file** | **31,772** | **28,413** |
| *old organiser file, for comparison* | *15* | *6,670* |

Every cell-year recorded in the old 5 km files is also recorded in v2: 0 are missing for either species. v2 records 8,716 Osprey and 7,641 Adder cell-years at 5 km, against 15 and 3,364 before.

## Caveats

- **Do not model these species at 5 km from v2.** A blurred record's point is the centre of its OSGR square, or another point inside it, so its 5 km cell is false precision. Blurred records are 99.9% of Osprey and 67.9% of Adder rows in the 5 km file. The 5 km file exists for comparison and for 5 km features such as effort. Filter `Coordinate.Uncertainty..m. <= 5000` if true 5 km precision is needed.
- **`in_5km_grid = False` rows** are a judgement call. If the organisers map records through a 5 km `grid_id` first, these records are not in the truth. Filter `in_5km_grid` to match that.
- **2025 is incomplete.** The download is dated 2026-08-04 and records arrive with a lag.

## Sampling bias and the cap

The 100-records-per-cell cap exists to stop heavily visited places from dominating the data. This section shows how strong that effect is, what the cap does and does not fix, and why v2 leaves it out.

The figures use the v2 filters (1970–2025, verified, uncertainty ≤ 7072 m) for all nine species, each at its contest resolution. For the seven 5 km species, records blurred to 10 km are counted in the 5 km cell their point falls in.

```bash
python code/sampling_bias_v2.py           # cap = 100; use --cap N for another value; about 2 minutes
```

It writes three files to `data/sampling_bias/`:

- `cell_year_counts.csv`: records per species, cell and year. Every figure below can be recomputed from it for any cap.
- `cap_comparison.csv`: one row per species and scenario (`no_cap`, `cap_pooled`, `cap_cell_year`).
- `cap_by_year.csv`: recorded cell-years and records per species, year and scenario.

### Popular sites are over-represented

Records pile up in a few cells: seabird colonies, nest sites with webcams, nature reserves and long-running survey sites. In every species, the busiest 1% of cells (7 to 63 cells) hold a fifth to almost half of all records, while the median cell has only 2 to 7.

| Species | Resolution | Records | Cells | Busiest 1% of cells | Busiest 10 cells | Median per cell | Max in one cell |
|---|---|---:|---:|---:|---:|---:|---:|
| Atlantic puffin (*Fratercula arctica*) | 5 km | 9,798 | 680 | 46.9% | 52.6% | 2 | 1,615 |
| Osprey (*Pandion haliaetus*) | 10 km | 31,772 | 1,467 | 36.6% | 31.8% | 4 | 2,452 |
| Jersey tiger (*Euplagia quadripunctaria*) | 5 km | 12,643 | 730 | 31.5% | 34.5% | 3 | 1,376 |
| Common pipistrelle (*Pipistrellus pipistrellus*) | 5 km | 187,744 | 4,748 | 29.6% | 11.3% | 7 | 3,729 |
| Adder (*Vipera berus*) | 10 km | 28,413 | 1,260 | 25.3% | 21.4% | 4 | 1,751 |
| White-tailed eagle (*Haliaeetus albicilla*) | 5 km | 11,885 | 745 | 24.8% | 28.2% | 2 | 1,042 |
| Great crested newt (*Triturus cristatus*) | 5 km | 66,533 | 3,369 | 24.6% | 16.4% | 7 | 3,807 |
| Red squirrel (*Sciurus vulgaris*) | 5 km | 180,686 | 3,137 | 23.5% | 11.4% | 6 | 3,493 |
| Otter (*Lutra lutra*) | 5 km | 53,251 | 6,289 | 18.9% | 6.5% | 3 | 593 |

Puffin, Osprey and Jersey tiger are the most concentrated. Otter is the most evenly spread.

### What the cap does to the target

The target is binary: was the species recorded in this cell in this year? A cell-year with 1 record and one with 500 are both 1, so the number of records in a busy cell does not over-weight it in the target.

How the cap is applied matters. The table compares a cap of 100 applied two ways against no cap (v2):

- **Pooled cap, as in the old R script:** at most 100 records per cell, drawn from all years together. A busy cell can lose every record in some years, and those cell-years become false 0s.
- **Cap per cell-year:** at most 100 records per cell in each year. Every recorded cell-year keeps at least one record, so no cell-year is lost.

| Species | Records kept: pooled cap | Records kept: cap per cell-year | Recorded cell-years lost: pooled cap | Busiest 1% share: no cap | Busiest 1% share: pooled cap | Busiest 1% share: cap per cell-year |
|---|---:|---:|---:|---:|---:|---:|
| Red squirrel | 44.2% | 92.3% | 1,841 (7.2%) | 23.5% | 4.0% | 18.6% |
| Atlantic puffin | 56.6% | 96.9% | 116 (3.9%) | 46.9% | 12.6% | 45.2% |
| White-tailed eagle | 75.6% | 98.7% | 132 (3.8%) | 24.8% | 8.9% | 24.0% |
| Adder | 67.6% | 94.9% | 220 (3.1%) | 25.3% | 6.8% | 22.0% |
| Common pipistrelle | 52.0% | 62.0% | 467 (2.3%) | 29.6% | 4.9% | 14.8% |
| Osprey | 63.5% | 93.4% | 170 (1.9%) | 36.6% | 7.4% | 32.1% |
| Great crested newt | 78.6% | 96.9% | 167 (1.2%) | 24.6% | 6.5% | 22.2% |
| Jersey tiger | 71.0% | 94.3% | 35 (1.2%) | 31.5% | 8.9% | 27.3% |
| Otter | 92.7% | 99.6% | 95 (0.4%) | 18.9% | 12.5% | 18.5% |

"Busiest 1% share" is the share of records in the busiest 1% of cells after the cap. The pooled cap is a random draw, so its figures are exact expectations. The R script's `slice_head()` keeps the first 100 rows in file order instead, which has the same kind of effect.

The trade-off:

- The pooled cap does flatten the hotspots: the busiest 1% of cells drop from 19–47% of records to 4–13%. But it turns up to 7% of recorded cell-years into 0s.
- The cap per cell-year loses no cell-years, but flattens the hotspots far less.
- Neither changes the presence/absence target for the better.

So in data processing a cap either changes nothing or adds errors. It matters only if a model uses record counts, for example as weights or in a presence-only method. In that case, thin or cap within each cell-year at the modelling step, where the choice is visible and can be tuned.

The 2026 truth does have a cap (open question 4):

- If it is applied within 2026 only, it does not change which cells count as recorded.
- If it is pooled with earlier years, some recorded 2026 cells can drop out of the truth. Capping the training data would not reproduce that. It would have to be handled as an adjustment to the forecast.

### The cap does not remove observation bias

A cap changes how many records a busy cell has. It does not change where and when people go looking. A cell-year with no record mixes two cases: the species was absent, or nobody looked. Remote cells and quiet years look like absences under any cap.

That bias has to be handled when modelling, not here. Options:

- **Effort covariates**, such as the number of records of all species in each cell-year. Within this repo, the records of the other eight species are a partial proxy.
- **Modelling detection together with occupancy.** The organisers confirmed this is allowed.
- **Spatially blocked cross-validation**, so busy regions do not inflate validation scores.

The 2026 truth comes from the same recording process, so it carries the same bias. The aim is to model it, not to remove it.

## What the pipeline needs

This branch does not change `forecast/`.

- **5 km:** add a config option that maps a species to a file name, and read it in `forecast/data.py`, where the path is currently fixed to `*_processed.csv`.
- **10 km:** the pipeline needs a resolution option:
  - cells and neighbours on the 10 km grid;
  - environment averaged over each cell's 5 km children (`grid_5km_to_10km.csv`);
  - target cells from `cells_10km.csv`;
  - scoring and submission at one row per 10 km cell.

  Whether 10 km species can share a pooled model with 5 km species is a modelling decision for the pipeline owner.

## Open questions for the organisers

1. Which border 10 km cells are in the target region: touching (227 / 907) or fully inside (189 / 899)?
2. Are records that fall outside every 5 km cell, but inside a 10 km cell, part of the 10 km truth?
3. The format and cell IDs for 10 km submissions.
4. The scope of the 100-record cap in the 2026 truth: 2026 alone, or pooled with earlier years.

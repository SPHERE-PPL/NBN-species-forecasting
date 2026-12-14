# Forecast pipeline

Records + env grids → features for every (species, cell, year) → model → rolling backtest → 2026 forecast → submission CSVs.

Each species is modelled on its contest grid: 5 km cells, or 10 km cells for Osprey and Adder (see [5 km and 10 km species](#5-km-and-10-km-species)).

## Setup

```bash
git lfs install && git lfs pull          # data/ holds LFS pointers until you do this
uv venv .venv && VIRTUAL_ENV=.venv uv pip install -r requirements.txt
```

You can also point at a copy of the data elsewhere with `--data-dir` or `NBN_DATA_DIR`.

## Run

```bash
.venv/bin/python -m forecast run -c configs/hgb_pooled.yaml           # backtest + forecast
.venv/bin/python -m forecast run -c configs/hgb_pooled.yaml --publish # also copy CSVs into submission/
.venv/bin/python -m forecast compare outputs/runs/*                   # compare runs side by side
.venv/bin/python -m forecast list-features -c configs/hgb_pooled.yaml # see selected features
.venv/bin/python -m forecast select -c configs/select_hgb.yaml        # per-species feature-group search
```

Each run writes to `outputs/runs/<run_name>/`:

- `config.yaml`: the resolved config
- `features.txt`: the features used
- `backtest_scores.csv`, `backtest_summary.csv`, `backtest_predictions.csv`
- `backtest_scores_inside.csv`: 10 km species scored under the `inside` border rule (written when the run uses `touching`)
- `forecast_2026.csv`
- `feature_importances.csv`: for tree models; pooled models are named `pooled_5km` and `pooled_10km`
- `submission/`: one CSV per species, in the contest template format (10 km species: one row per 10 km cell)

Predictions have the columns `species, resolution, cell_id, region, lon, lat, year, target_inside, y, p`:

- `cell_id` is the 5 km `grid_id`, or `cell_10km` when `resolution` is 10.
- `region` is the cell's region (for 10 km cells, the region of most of its 5 km cells).
- `target_inside` marks cells that are targets under the `inside` border rule too; it is always true at 5 km.

## 5 km and 10 km species

The organisers model and validate *Pandion haliaetus* (Osprey, Scotland) and *Vipera berus* (Adder, South East) at 10 km, because most of their records are only placed to a 10 km square (GitHub issue #2). The other seven species stay at 5 km. `SPECIES_RESOLUTION_KM` in `forecast/config.py` sets this.

**The 10 km grid.** The organisers asked for 10 km cells built from the contest grid, not the British National Grid: each is a 2 × 2 block of `uk_grid_5km.gpkg` cells, counted from the gpkg's south-west corner. `data/grids/` holds the lookup tables, and `docs/data_processing_v2.md` explains how they are built.

- `cell_10km` is the cell's number in `st_make_grid(uk_grid_5km, cellsize = 10000)` (row by row from the south-west corner, 66 columns), the id the organisers asked for in issue #2. The submission also lists each cell's 5 km children in `grid_ids_5km`.
- A 10 km cell is used when at least one of its 5 km children has environment data: 2,674 cells.
- Environment is the mean over those children; `elevation_range` takes the maximum, since a range cannot be averaged.
- `region` is the region of most children. Neighbours are the 8 surrounding 10 km cells.

**Records.** Osprey and Adder read the v2 files (`species_files` in the config), which keep records blurred to 10 km and have no 100-record cap. `configs/clean_records.yaml` reads the other seven from their v2 files too (no cap, no environment `drop_na`); `blend_all` uses one run with it. Effort features pool all nine species at both resolutions:

- at 10 km, the other species' 5 km records are summed into their 10 km cells;
- at 5 km, the v2 Osprey and Adder files are filtered to `max_uncertainty_5km` (5,000 m), so blurred records do not add false 5 km precision.

**Models.** Each resolution gets its own feature panel and models. With `model.pooled: true`, the seven 5 km species share one model and Osprey and Adder share another.

**Border cells.** The organisers score a 10 km cell for a region if more than 50% of its area is in it (issue #2, 9 December): South East 177 cells, Scotland 724. `cells_10km.csv` has this as `majority_<region>`, with the area in `area_km2_<region>`. Forecasts and backtests cover every cell touching the region, a superset, so no scored cell can be missing; the submission's `in_region` column marks the scored ones, and every score (`backtest_scores.csv`, the blend, the dashboard, `uncertainty`) uses only those (`evaluate.scored_rows`). `backtest_scores_touching.csv` scores every predicted cell. `python -m forecast rescore` rewrites the scores of finished runs from their saved predictions.

| Option | Default | Choices |
|---|---|---|
| `border_rule` | `touching` | Which 10 km cells are predicted and written to the submission. `touching`: any 5 km child in the target region (South East 227, Scotland 907). `majority`: the organisers' scored cells (177, 724). `inside`: every child that has a region is in it (189, 899) |
| `include_off_grid` | `false` | Whether records inside a 10 km cell but in no 5 km cell count. The organisers' R script joins records to 5 km cells first, which drops them. Including them raises recorded target cell-years for 2021–2025 from 308 to 324 (Adder) and from 864 to 929 (Osprey) |

**Maps.** `plot` and `dashboard` draw Osprey and Adder on the 10 km cells they are scored on.

## Figures and dashboard

```bash
.venv/bin/python -m forecast plot        # PNGs for every run in outputs/runs -> outputs/figures/
.venv/bin/python -m forecast dashboard   # one self-contained HTML file -> outputs/dashboard.html
```

Both commands also accept specific run folders, e.g. `plot outputs/runs/hgb_pooled outputs/runs/prevalence`. `plot --map-years 2023 2025` maps other backtest years.

The PNG figures:

| File | Shows |
|---|---|
| `skill_by_species.png` | Each run's deviance reduction against the prevalence baseline |
| `skill_by_year.png` | The same reduction per backtest year, one panel per species |
| `calibration_<run>.png` | Predicted against observed rate per species |
| `map_<run>_forecast.png`, `map_<run>_2025.png` | Probability maps on each species' own grid (5 or 10 km); the backtest maps also mark the recorded cells |
| `importance_<run>.png` | Feature importances, for tree models that save them |
| `data_target_cells_by_year.png` | Occupied target-region cells per year |

The dashboard's tabs follow the modelling steps, left to right:

- **Pipeline:** a flow diagram of the 5 km and 10 km paths. Click a step for details and the current run's settings.
- **Data › Species profile:** for one species:
  - three linked maps of the same size: records, an environment layer, and the two overlaid;
  - a year range on one slider with two handles, a single-year picker and a play button;
  - environment in recorded against other cells, with an AUC;
  - cells recorded per year, records by month, and UK records per year.

  Resolution:
  - For the seven 5 km species, 10 km merges each 2 × 2 block of 5 km cells for display.
  - Osprey and Adder open at 10 km: their 10 km records, and the target cells the run scores.
  - At 5 km, a Precision choice keeps only records placed within 5 km (the default), or shows all records with a warning that most are only placed to 10 km.
  - Both come from `data.load_dataset()`.
- **Data › Data & bias:** a table comparing all nine species, then for one species:
  - the filtering funnel from the raw NBN download to the processed files;
  - coordinate precision by year, with a choice of uncertainty limit;
  - hotspots, and what a records-per-cell cap would remove (from `data/sampling_bias/`);
  - occupied cells against an effort proxy (cells where the other species were recorded);
  - records by dataset and year.
- **Predictors:** the latest environment layers with UK and region trends.
  - The map can show 10 km cells, combined as `data.py` does (the mean, or the maximum for `elevation_range`), and overlay one year's records.
  - Candidate features from the literature list the closest existing layer; click it to show that layer.
- **Results:**
  - a table of deviance by species and run (click a cell to inspect it);
  - a skill dot plot and skill by year;
  - a forecast or backtest map that can switch to per-cell deviance (Osprey and Adder on 10 km cells);
  - a calibration chart and feature importances.
- **Experiments:** every evaluated feature set, from runs, the feature search and `forecast evaluate` (`forecast/experiments.py` collects them):
  - for one species and model, click feature groups on or off to see that exact set's deviance on the search years, the holdout years or all years, against the start set;
  - the effect of every one-group change, and the best sets so far;
  - a run registry: each run's model, whether species share a model, its feature groups and its contest score per set of years.

  Sets nobody has evaluated show the command that evaluates them:

  ```bash
  python -m forecast evaluate -c configs/select_hgb_mixed.yaml --species Lutra_lutra --groups hist+nbr+rivers --neighbours
  python -m forecast evaluate -c configs/select_hgb_mixed.yaml --from-selection outputs/selection/hgb_mixed --neighbours
  ```

  Scores are appended to `outputs/experiments/evaluate.csv`; rebuild the dashboard to see them.
- **Uncertainty** (`forecast/uncertainty.py`, Features tab): neighbouring cells are not independent, so score differences get 95 % intervals from a bootstrap of 50 km blocks of target cells (all backtest years of a block together; both models scored on the same resample). It also splits each model's deviance by cell history up to the year before: persistent (recorded in the last 5 years), nearby (a neighbour was) or new.

  ```bash
  python -m forecast uncertainty --baseline outputs/runs/persistence --runs outputs/runs/blend_all --name final   # runs: intervals + strata
  python -m forecast evaluate -c configs/select_hgb.yaml --save-preds --groups hist --groups hist+nbr+range       # keep per-cell predictions
  python -m forecast uncertainty -c configs/select_hgb.yaml --pair hist hist+nbr+range --name ladder              # group sets: intervals
  ```

  Results go to `outputs/experiments/uncertainty/<name>/` (intervals.csv, strata.csv); `code/run_ablation.sh` runs the ablation ones.
- **Literature:** an index of the papers in `forecast/literature.yaml`, with search, filters and sorting. Each paper opens to a summary. Each point links to the figures it relates to, and those figures link back.
- **Sources:** every dataset the forecasts use (from `data_sources.yaml`): its provider, the feature groups it feeds, its licence and citation. Below it, the 306 NBN Atlas data partners behind the contest downloads, with their records per species and their citations (searchable). The dashboard will not build if a feature group or an `extra_data/` file has no entry in `data_sources.yaml`, so new data must be cited before it can be used. Hovering a feature group on the Experiments tab also names its data.

Skill comparisons need a `prevalence` run. The dashboard needs no internet connection and has no dependencies; rebuild it after new runs.

## How it scores

For each backtest year T (default 2021–2025), the model trains on label years from `train_start` to T-1. It then predicts **every cell in the species' target region** for year T. A cell counts as 1 if the species was recorded there that year, and 0 otherwise. The score is binomial deviance summed over those cells. The headline number is the mean over years per species, then the equal-weight mean across the nine species, which is what the contest uses.

Osprey and Adder are scored on the 10 km cells with more than half their area in the region (the organisers' rule; see "Border cells" above). Their deviance is summed over far fewer cells than at 5 km, so it cannot be compared with older 5 km runs of those species. Scores before 12 December used every touching cell, so older numbers in the docs are higher for Osprey (907 cells against 724).

Before committing a submission, run `python code/check_submission.py`: one file per species, the template columns, every target cell once, probabilities in (0, 1), and `in_region` on the 10 km files.

Features for year t only use data up to t-1, and environment comes from `gridden_env_{t-1}.csv`.

## Swapping models

Set `model.name` to one of `prevalence`, `logistic`, `hgb`, `random_forest` or `lightgbm`. Use `model.pooled` to choose one model for all species or one per species, and `model.params` for the model's constructor arguments. To add a model, register a factory in `forecast/models.py`:

```python
@register("my_model")
def _my_model(params, seed):
    return SklearnModel(MyClassifier(**params))   # or any object with fit(X, y, meta, w) / predict(X, meta)
```

## Selecting and tweaking features

Feature groups live in `forecast/features.py`, and each column is named `<group>__<name>`:

| Group | What it holds |
|---|---|
| `climate`, `landuse`, `terrain`, `soil`, `loc` | Environment from the previous year's grid, plus the cell centroid |
| `hist` | The species' own record in the cell: lags, window fractions and counts, years since the last record |
| `nbr` | Share of the 8 neighbouring cells with records |
| `region` | Species prevalence in the cell's region and across the UK last year(s) |
| `effort` | Records of all nine species in and around the cell (a recording-effort proxy), at the panel's resolution |
| `taxeff` | NBN Atlas records of all species and of the species' own taxon group (moths, birds, mammals, bats, amphibians, reptiles): counts over the last 1, 3 and 5 years, the cell's share of its region's records, and the neighbours' counts. Needs `extra_data/` |
| `rivers` | Kilometres of river in the cell (OS Open Rivers). Needs `extra_data/` |
| `range` | Distance to the nearest cell recorded in the last 1, 3, 5 years; share of cells within 15 / 30 km recorded |
| `climchg` | Climate anomaly (last year against the 10 before) and 5-year trend, per climate layer |
| `climlag` | Lagged and cumulative climate: the year before last, the 3-year mean, and the 3-year extremes (most frost days, driest, hottest, coldest year) |
| `lucchg` | Change in anthropogenic land use over 5 and 10 years |
| `coast` | Sea neighbours and distance to the coast |
| `recorders` | Distinct recorders and datasets per cell (contest raw records). Needs `extra_data/` |
| `trend` | The label year |
| `rrate` | Reporting rate: years and records of the species as a share of years and records of all nine species in the cell, over 3, 5 and 10 years (NaN where nothing was recorded) |
| `taxrate` | Reporting rate against all NBN records of the species' taxon group (`extra_data/taxon_effort_5km.csv.gz`): share of years with a group record in which the species was recorded, and the species' share of the group's records, over 3, 5 and 10 years |
| `landcover` | Share of the cell that is woodland, surface water, foreshore, urban, greenspace or national park; number of ponds (OS Open Zoomstack). Needs `extra_data/` |
| `access` | Road length, all roads and major roads (OS Open Zoomstack); residents in 2021 (UKCEH). Needs `extra_data/` |
| `protected` | Share of the cell inside an SSSI (England, Scotland, Wales). Needs `extra_data/` |
| `gcnsurvey` | Natural England great crested newt eDNA pond surveys (2017–2019) before the year: ponds surveyed, positive, share positive, mean habitat suitability. Needs `extra_data/` |
| `species` | One-hot species id, for pooled models |

`taxeff`, `rivers`, `recorders`, `landcover`, `access`, `protected` and `gcnsurvey` read `extra_data/` (set by `extra_data_dir`), built with `python code/get_extra_covariates.py`. The built files are committed; sources are in `extra_data/SOURCES.md`.

Choose groups with `features.groups`, then filter columns with globs in `features.include` and `features.exclude`. Window lengths and lags are set in `features.params`. To add a feature, return another column from a group function, or register a new group with `@feature_group("name")`.

### Per-species feature sets and automatic selection

`features.per_species` gives a species its own list of groups and its own model. With `model.pooled: false`, the other species each get a model on `features.groups`. With `model.pooled: true`, they share one pooled model on `features.groups`, which trains on every species. Run outputs then include `features_by_species.yaml`.

`python -m forecast select -c configs/select_hgb.yaml` chooses those lists: a greedy add/drop search over feature groups per species, scored on backtest years 2021–2023, then checked on 2024–2025, which the search does not see. It writes `outputs/selection/<run_name>/` and a run config (`configs/hgb_selected.yaml`). `configs/select_hgb_mixed.yaml` also lets each species choose, on 2021–2023, between its own model and a pooled one. The method, its safeguards against fitting noise and the candidate groups are in [docs/feature_selection.md](docs/feature_selection.md).

## Tuning, averaging and calibration

- `python -m forecast tune -c configs/tune_hgb.yaml`: random search over model settings, chosen on 2021–2023, checked on 2024–2025 (`forecast/tune.py`).
- `python -m forecast blend -c configs/blend_all.yaml`: per-species weighted average of finished runs, optionally calibrated; each year's weights are fitted on the three years before it (`forecast/blend.py`). `blend.shrink` pulls the weights towards equal, `blend.min_records` falls back to equal weights for species with few records in the window, and `blend.species_runs` takes a species from one run instead (Puffin from `prevalence`). That species' probabilities are read from the run's saved predictions after the blend is clipped, so the blend's clip does not apply to them: Puffin is 0.001 in every cell, because no South East cell was recorded in the last three years and the `prevalence` run clips at 0.001 (`clip` in `configs/default.yaml`). The other eight species are clipped at 10⁻⁴, the floor the blend chose every year. Run `configs/prevalence.yaml` before the blend (`code/improve_models.sh` does). The output is an ordinary run folder with scores and submission files.
- **2024–2025 is no longer used to choose anything** (from 12 December): new choices are made on 2021–2023 and 2024–2025 is only reported.
- Model options: `model.recency_half_life` (weight recent training years more) and `model.detection: taxeff` (P(taxon group recorded) × P(species recorded | group recorded)).
- `code/improve_models.sh` runs everything; results and what did not help are in `docs/model_improvements.md`.

## Overriding config values

Any value can be overridden from the command line:

```bash
python -m forecast run -c configs/hgb_pooled.yaml -s run_name=hgb_lr01 -s model.params.learning_rate=0.1 \
    -s 'features.exclude=["soil__*"]' --species Lutra_lutra Vipera_berus
python -m forecast run -c configs/hgb_pooled.yaml -s run_name=hgb_inside -s grid_10km.border_rule=inside
```

All options and their defaults are in `configs/default.yaml`.

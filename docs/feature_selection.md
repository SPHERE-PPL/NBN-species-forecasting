# Feature selection

How we choose which feature groups each species' model uses, and why the method is built
the way it is. The code is `forecast/select.py`; the settings are `selection:` in
`configs/default.yaml`.

```bash
python -m forecast select -c configs/select_hgb.yaml   # search -> outputs/selection/hgb_selected/
                                                       #        + configs/hgb_selected.yaml
python -m forecast run -c configs/hgb_selected.yaml    # full backtest + 2026 forecast with the chosen sets
python -m forecast run -c configs/hgb_per_species.yaml # the same model on the start set, for comparison
```

## The problem

The backtest is small: five years (2021–2025), one target region per species. The gains we
expect from a new feature group are 1–5 deviance points per species, about the size of the
differences between years. Any search that tries many feature sets and keeps the best one
will partly pick sets that fit those five years by chance. The more sets it tries, the more
its winning score overstates how well the set will do in 2026.

So the method aims to (1) try few sets, (2) demand gains that hold across years, not only on
average, and (3) check the result on years the search did not use.

## Unit of selection: feature groups, per species

- **Groups, not columns.** A group is a family of related columns (`climate`, `range`, …, see
  [Candidate groups](#candidate-groups)). There are 17 groups against about 100 columns, so
  there are far fewer sets to try and each one is easier to interpret.
- **Per species.** The previous runs showed that gains are species-specific (rivers help Otter;
  taxon-group effort helps Jersey tiger and Pipistrelle) and that adding a group for every
  species adds noise elsewhere. Each species gets its own gradient-boosting model
  (`hgb`, `model.pooled: false`) and its own set, given in the run config as
  `features.per_species`.

## Search: greedy stepwise

For each species:

1. Start from `start_groups`, the groups the current models use
   (`climate, landuse, terrain, soil, loc, hist, nbr, region, effort`).
2. Each round, try every single move: add one candidate group that is out, or drop one group
   that is in (about 17 tries per round).
3. Score each try with a rolling backtest on the **search years** (2021, 2022, 2023): for each
   year T, train on label years 2000…T−1 and score binomial deviance summed over the target
   region's cells in year T, as the contest does.
4. Keep the best try only if, against the current set, it
   - lowers the mean search deviance by at least `min_gain_pct` (0.2%), **and**
   - is lower in at least `min_years_better` (2) of the 3 search years.

   Otherwise stop. At most `max_rounds` (10) rounds.

Every try and its per-year scores go to `search_log.csv`, so each decision can be checked.

**Why not MCTS or a genetic search?** They explore far more sets (hundreds to thousands per
species). With five scoring years, that much searching mostly finds sets that fit noise. A
greedy search tries about 50–150 sets per species, and the two acceptance rules make each step
show a consistent gain. With more backtest years a wider search could pay off; the code would
only need a different `search_species`.

## Pooled or own model

One pooled model (all species, with a species one-hot) borrows strength across species, which
matters for rare ones. With `selection.pooled_groups` set (`configs/select_hgb_mixed.yaml`), the
search also backtests that pooled model on the same years. Each species then keeps its own
model (with its adopted groups) only if that beat the pooled model on the **search years**;
the rest use the pooled model. The holdout years play no part in this choice, so they still
give an honest score for the combination. In the run config this is `model.pooled: true` plus
`features.per_species` for the species with their own model; the pooled model still trains
on every species.

## Holdout check

The search never sees 2024 and 2025. After it finishes, the chosen set and the start set are
both scored on these **holdout years**. The chosen set is **adopted only if its mean holdout
deviance is lower**; otherwise the species keeps the start set. `selection.yaml` records both
sets, both scores and the decision for every species.

How to read the numbers afterwards:

- The 2021–2023 scores of the chosen sets are optimistic, because those years chose them.
- The 2024–2025 scores are the honest comparison with other runs.
- The full five-year backtest of `hgb_selected` mixes both, so compare it with other runs
  with that in mind.

Using the holdout to adopt or reject a set is itself one more choice, made per species once,
so 2024–2025 is not perfectly clean either, but it is two candidates against each other, not
a hundred.

## Speed

`prepare()` builds the feature panel once with every candidate group. A try then only refits
the model on a subset of columns (looked up by the `<group>__` prefix), so it costs three
model fits and nothing else. Tries in a round run in parallel (`n_jobs` processes ×
`threads_per_job` threads); identical sets are cached. On a 20-core machine one try takes
roughly 5–20 seconds, and the whole search about an hour.

## Candidate groups

The nine start groups are described in `PIPELINE.md`. The new candidates:

| Group | Columns | Built from | Why it might help |
|---|---|---|---|
| `taxeff` | NBN records of all species and of the species' taxon group: last 1, 3, 5 years; the cell's share of its region's records; neighbours | `extra_data/taxon_effort_5km.csv.gz` (NBN Atlas facets API) | Recording effort for the right kind of recorder (bats for Pipistrelle, moths for Jersey tiger) |
| `rivers` | km of river in the cell | `extra_data/river_km_5km.csv` (OS Open Rivers) | Otter habitat; also Newt |
| `range` | Distance (km) to the nearest cell recorded in the last 1, 3, 5 years (300 km if none); share of cells within 15 and 30 km recorded in the last 3 years | Species records | `nbr` only sees the 8 touching cells, so it is blind just beyond a spreading range edge (Jersey tiger, White-tailed eagle, Red squirrel) |
| `climchg` | For each climate layer: last year minus the mean of the 10 years before (anomaly), and the last 5 years' mean minus the 5 before (trend) | `gridden_env_*` (every year from 1970) | Range shifts follow warming; the base model sees only last year's climate |
| `lucchg` | Anthropogenic land use last year minus 5 and 10 years earlier | `gridden_env_*` | Habitat loss or gain. (`nature_lu` changes are the exact negatives, so left out) |
| `coast` | Number of the 8 neighbours that are sea (not in the grid); distance to the nearest such coastal cell | Grid | Puffin, White-tailed eagle and Otter use the coast |
| `recorders` | Distinct recorders and datasets in the cell last year, and summed over 5 years (log) | `extra_data/recorders_5km.csv.gz` (the contest's raw records) | Effort as people and schemes, not record counts: one survey can file hundreds of records |
| `trend` | The label year | — | Lets trees separate eras of recording |
| `landcover` | Share of the cell that is woodland, surface water, foreshore, urban, greenspace, national park; log number of ponds (water bodies under 1 ha) | `extra_data/landcover_5km.csv` (OS Open Zoomstack) | Habitat: woodland for Red squirrel and bats, ponds for Newt, water for Osprey and Otter, foreshore for Puffin and eagle. A current snapshot, the same every year |
| `access` | log km of road, and of A / B roads and motorways; log residents (2021) | Same; UKCEH 1 km population | Records follow people: access drives effort, mainly for Pipistrelle |
| `protected` | Share of the cell inside an SSSI | Natural England, NatureScot, Natural Resources Wales | Habitat quality, and where recorders go |
| `gcnsurvey` | Newt eDNA pond surveys (2017–2019) before the year: log ponds surveyed and positive, share positive, mean Habitat Suitability Index, neighbours' positives | Natural England District Level Licensing surveys | Newt, directly: a systematic survey, not opportunistic records |

All features for label year t use data up to t−1 only. At 10 km, values built on 5 km cells
are summed over the 10 km cell's children (for `recorders`, distinct counts are summed, which
counts a recorder active in two children twice). Distances are between cell centres.

## Outputs

`outputs/selection/<run_name>/`:

- `search_log.csv`: one row per try: species, round, move, the full group set, deviance per
  search year, mean, gain (%), years better, accepted.
- `selection.yaml`: the settings, and per species the start and chosen sets, search and
  holdout scores, and whether the chosen set was adopted.
- The run config (`selection.write_config`, here `configs/hgb_selected.yaml`), with
  `features.per_species` set to the adopted sets.

Not supported: `negative_sample_rate < 1` and pooled models.

## Results (first run, 8 December 2026)

`outputs/selection/hgb_selected/`: 604 backtests, about 55 minutes on 20 cores. Settings as in
`configs/default.yaml` (`min_gain_pct` 0.2, `min_years_better` 2).

### What the search chose

| Species | Accepted moves (in order) | Search 2021–23 | Holdout 2024–25 | Adopted |
|---|---|---|---|---|
| Jersey tiger | + range, − soil, − climate, − region, + trend, − nbr | 144.0 → 88.6 | 160.5 → **148.7** | yes |
| Puffin | − hist | 6.6 → 6.2 | 1.9 → 1.9 | no |
| White-tailed eagle | − climate, − effort, − soil, − landuse | 159.8 → 132.8 | 149.3 → **130.8** | yes |
| Otter | + rivers, + taxeff, + range | 363.1 → 346.8 | 279.1 → **273.1** | yes |
| Pipistrelle | − climate, + taxeff, + range, − landuse | 780.4 → 761.8 | 709.9 → 710.3 | no |
| Red squirrel | − landuse, − soil, + rivers | 60.1 → 58.0 | 27.8 → 27.9 | no |
| Great crested newt | + recorders | 511.7 → 510.3 | 440.6 → 441.2 | no |
| Osprey (10 km) | + range | 472.2 → 468.4 | 680.9 → 689.7 | no |
| Adder (10 km) | − effort, − soil, + recorders | 120.5 → 115.3 | 135.3 → **134.2** | yes |

- **The holdout check matters.** Every species improved on the search years, by up to 38%
  (Jersey tiger), but only four improved on 2024–2025, and by much less (Jersey tiger 7%).
  This is the optimism the method is designed to expose.
- **Consistent signals:** `range` is the most useful new group (Jersey tiger, Otter, also
  chosen for Pipistrelle and Osprey); `rivers` for Otter, as in the earlier ablation; `taxeff`
  for Otter and Pipistrelle. For the rare, spreading White-tailed eagle, fewer groups is better:
  its history and neighbourhood carry the signal and environment adds noise.
- `climchg`, `lucchg` and `coast` were never chosen.

### Against the other runs (mean deviance, lower is better)

| Run | Search 2021–23 | Holdout 2024–25 | All 2021–25 |
|---|---|---|---|
| prevalence | 405.1 | 396.6 | 401.7 |
| hgb_pooled | 286.2 | 278.6 | 283.2 |
| hgb_taxeff (pooled) | 284.9 | **276.6** | 281.6 |
| hgb_per_species (start sets) | 290.9 | 287.2 | 289.5 |
| hgb_selected | 279.4 *(optimistic)* | 283.1 | 280.9 *(optimistic)* |

The selection improves the per-species model on the holdout (287.2 → 283.1), but **one model
per species is itself worse than one pooled model** (287.2 against 278.6), mostly for the rare
species: White-tailed eagle (149.3 against 108.5) and Osprey (680.9 against 644.6). Pooling
lets them borrow strength from the other species. So `hgb_selected` does not beat the pooled
runs on the honest years, although its five-year mean (280.9) looks best.

**A combination chosen on the search years only.** For each species, take the per-species
selected model if it beat the pooled model on 2021–2023, else the pooled model. With
`hgb_taxeff` as the pooled model, this takes the selected model for Jersey tiger, Puffin,
Otter, Red squirrel, Newt and Adder, and scores **275.8** on 2024–2025 (against 276.6 for
`hgb_taxeff` alone). The gain is small and within the noise; it is not yet a run.

### Next steps

- Make "pooled or per-species model" part of the search (decided on the search years), and
  build the combination above as a proper run.
- Let the pooled model take per-species groups by zeroing a species' unused columns, so rare
  species keep pooling while the others drop noisy groups.
- More search years (e.g. 2016–2023) would make each decision less noisy.

## Results: all 21 groups and the pooled-or-own choice (8 December 2026)

`configs/select_hgb_mixed.yaml` → `outputs/selection/hgb_mixed/`: 21 candidate groups, including
the outside data added the same day (`landcover`, `access`, `protected`, `gcnsurvey`), 757
backtests in about 65 minutes. Run: `outputs/runs/hgb_mixed`.

- **Own model or pooled** (2021–23 only): pooled for White-tailed eagle and Pipistrelle; own for
  the others.
- **Adopted own sets:** Jersey tiger (+ range, + landcover), Otter (+ landcover, + taxeff,
  + range, + recorders), Osprey (+ landcover, + range, + recorders, − loc), Adder (− soil,
  − effort, + recorders). `protected`, `gcnsurvey`, `access`, `climchg`, `lucchg` and `coast`
  were never adopted.

| Run | 2021–23 | 2024–25 (honest) | 2021–25 |
|---|---|---|---|
| hgb_pooled | 286.2 | 278.6 | 283.2 |
| hgb_taxeff | 284.9 | **276.6** | 281.6 |
| hgb_selected | 279.4 | 283.1 | 280.9 |
| hgb_mixed | 276.7 | 279.7 | 277.9 |
| hgb_taxeff and hgb_mixed, probabilities averaged 50/50 | 278.4 | 276.1 | 277.5 |

`hgb_mixed` is best on the years that chose it and worse on the holdout. The own-or-pooled rule
picks the own model on small margins: Osprey's own model won 2021–23 by 0.6% (463.0 against
465.6) and lost 2024–25 by 5% (678.7 against 645.5). Newt and Adder show the same pattern on a
smaller scale. Changing the rule now (say, a minimum margin) would be fitted to the holdout,
so it is left as it is. The 50/50 average was checked once, as a choice-free option; its gain
(276.1 against 276.6) is within noise.

**Conclusion:** with five backtest years, per-species choices do not beat one pooled model
with `taxeff` and `rivers` by more than the noise. The clear, repeated gains are species-level:
Jersey tiger (`range`), Otter (`range`, `taxeff`, `rivers` or `landcover`), and Red squirrel.

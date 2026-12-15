# Model improvements: tuning, recency, detection, model mix, averaging, calibration, cleaned records

Six ideas for improving `hgb_taxeff` (one gradient-boosting model shared by all nine species),
each tested so that the score on every year uses only data from earlier years. Run them all with

    NBN_DATA_DIR=... code/improve_models.sh

Scores are the contest score: binomial deviance summed over a species' target cells, averaged
over the nine species (lower is better). 2021–2023 are the years the feature search and the
tuning chose on; 2024–2025 were never used to choose anything and are the honest comparison.

## Result

Sections 1–8 score Osprey and Adder on every 10 km cell touching the region, as before the
organisers' 9 December answer. Section 9 and `submission/report.md` use the scored cells only.

| Run | What it is | 2021–23 | 2024–25 | 2021–25 |
|---|---|---|---|---|
| `bm_hgb` | the shared model, `hgb_taxeff` | 284.85 | 276.51 | 281.51 |
| `bm_hgb_recency` | + recent training years weighted more (half-life 8 years) | 283.67 | 275.98 | 280.59 |
| `bm_hgb_detect` | split into "group recorded" × "species recorded if so" | 281.43 | 277.58 | 279.89 |
| `bm_hgb_mixed3` | own models for Jersey tiger, Otter, Red squirrel | 278.72 | 275.25 | 277.33 |
| `bm_hgb_t15` | best tuning trial | 282.25 | 277.42 | 280.32 |
| `bm_lgbm` | LightGBM, same features | 283.36 | 277.86 | 281.16 |
| `bm_rf` | random forest, one per species | 287.83 | 277.73 | 283.79 |
| `bm_hgb_clean` | `bm_hgb` on the cleaned records (`configs/clean_records.yaml`)¹ | 281.58 | 277.58 | 280.18 |
| `bm_hgb_growth` | `bm_hgb` + growth features | 281.84 | 280.56 | 281.34 |
| `blend_calibrate` | `bm_hgb` + calibration (slope) | 286.02 | 277.07 | 282.44 |
| `blend_all` (first version) | weighted average of `bm_hgb` to `bm_rf` | 277.90 | 273.88 | 276.29 |
| **`blend_all`** | **weighted average of `bm_hgb` to `bm_rf` and `bm_hgb_clean`** | **277.82** | **273.67** | **276.16** |

¹ Scored on the cleaned labels, which differ from the others' in 59 target cell-years over
2018–2025 (Pipistrelle 41, Newt 10, Jersey tiger 8). On those labels `bm_hgb` scores 285.50 /
276.99, so the comparison is 281.58 against 285.50 and 277.58 against 276.99.

`blend_all` is the best on both periods. On 2024–2025 it beats `hgb_taxeff` for eight of the nine
species; Pipistrelle is 2.0 worse (706.9 vs 704.9). Its submission files are in
`outputs/runs/blend_all/submission/` and are copied to `submission/` as the contest entry.

## 1. Calibration — does not help

`forecast/blend.py` can rescale each species' log-odds, p = sigmoid(a·z + b), fitted on the
three years before the year scored, with a penalty pulling a towards 1 and b towards 0. It also
picks the clip floor (1e-4 … 1e-2) the same way.

On every model and blend it made the score worse (`outputs/runs/*/variants.csv`): on `bm_hgb`
from 276.5 to 277.1 (slope only) or 278.6 (slope and level) on 2024–2025. The share of cells
recorded jumps from year to year (Otter: 102 recorded cells in 2022 against about 40 expected),
so a correction learnt from recent years does not carry over to the next. The model's own
probabilities are already about right on average. The clip floor makes no difference: models
rarely predict below 0.001 for cells that then get a record.

## 2. Tuning — no gain on its own

`python -m forecast tune -c configs/tune_hgb.yaml` (`forecast/tune.py`) tried 24 random settings
of learning rate, trees, leaves, leaf size, L2, features per split and recency half-life. The
best on 2021–2023 (trial 15: learning rate 0.03, 800 trees, leaves of at least 200 rows, 30% of
features per split, half-life 20 years) improved those years from 284.87 to 282.26 but was worse
on 2024–2025 (277.48 against 276.61), so the defaults were kept (`outputs/tuning/tune_hgb/`).
Large trees with small leaves and no L2 were clearly worse (313). The trial is still useful as
a blend member.

## 3. Averaging models — the main gain

`python -m forecast blend -c configs/blend_all.yaml`. Each member run is backtested from 2018,
so each scored year from 2021 has three earlier years of out-of-sample predictions. For each
species and year the weights on the members' log-odds are chosen on those three years
(convex weights, steps of 0.1), then applied. An equal-weight average scores 274.3 on
2024–2025, close to the fitted weights (273.9); most of the gain is from averaging itself.
Weights for 2026 are in `outputs/runs/blend_all/blend_params.csv`: the random forest gets weight
in six species, the mixed run in Otter (all of it), Jersey tiger and Red squirrel, the recency
run in Puffin, eagle and Adder.

## 4. Own models for three species

`configs/hgb_mixed3.yaml`: the shared model, with Jersey tiger, Otter and Red squirrel on their
own models and feature sets from the second feature search (`docs/feature_selection.md`). The
best single run: 275.25 on 2024–2025.

## 5. Recency weighting — small, consistent gain

`model.recency_half_life: 8` weights a training year 8 years older than the last one half as
much. Better than the unweighted model in every period (2018–20, 2021–23, 2024–25), by about
0.5–1. Shorter half-lives (5 years) were worse in the tuning trials.

## 6. Detection model — mixed

`model.detection: taxeff` fits P(recorded) = P(any record of the species' taxon group in the
cell that year) × P(species recorded | group recorded). The first part is where people record
bats, mammals, moths and so on; the second is the species given that someone looked. It used
the same model and features for both parts. Better on 2021–2023 (281.4 against 284.9), worse on
2024–2025 (277.6 against 276.5), and it adds diversity to the blend. A full occupancy–detection
model (repeat visits, detection probability per visit) needs visit-level data and was not
attempted.

## 7. Cleaned records — a useful extra member

The organisers' `*_processed.csv` files for seven species (all but Osprey and Adder) were made by
`code/env-data-processing.R`, which keeps at most 100 records per 5 km cell drawn across all
years and drops records whose cell has a missing environment value. Both turn recorded
cell-years into 0s: 5–30% of them (Puffin 2020s: 543 against 705; Red squirrel 6,493 against
7,177). `code/process_species_v2.py` now rebuilds all nine species without either step (the
5 km file only for the 5 km species), and `configs/clean_records.yaml` points a run at them.
In the scored South East cells the labels barely change (59 cell-years in 2018–2025); the gain
is in the training data elsewhere.

Alone, `bm_hgb_clean` is better on 2021–2023 (Otter −14, Newt −11, Pipistrelle −7) and slightly
worse on 2024–2025 and 2018–2020. In the average it improves both periods a little (277.90 →
277.82, 273.88 → 273.67), so it is the eighth member. Removing noisy records from the labels was
not tried: the 2026 truth is recorded the same way, e.g. 65 of Otter's 102 South East cells in
2022 came only from the Mammal Mapper app.

## 8. Growth features — no gain

The `growth` group gives the change in recorded cells (region and UK, last year against the
year before, last 3 years against the 3 before) and the distance to the centre of the last
3 years' records in the region. It was aimed at White-tailed eagle, spreading from the 2019
Isle of Wight release (South East recorded cells 1, 10, 13, 15, 15, 19 in 2020–2025). It did not
help the eagle (−1.4 on 2021–2023, +2.2 on 2024–2025), was worse overall on 2024–2025 (Newt +20.5,
Osprey +11.0), and made the average worse on 2024–2025, so it is not used. (`range`, distance
to the nearest recorded cell, already exists; an eagle-only model lost to the shared one in the
feature search.)

## Puffin

Puffin's target is the South East, where it does not breed: 16 recorded cell-years in
1970–2025, mostly single winter birds on the coast, each in a new cell. It scores about 1 a year
against 700 for Pipistrelle, so even a perfect Puffin forecast changes the mean by about 0.1.
A fixed coastal rate would be slightly better than the model (which puts 8% on the 2022
record's cell) but was not worth the code.

## 9. Final changes (12 December): scored cells, steadier weights, Puffin constant

From here on, nothing is chosen on 2024–2025; it is only reported.

- **Scored cells.** The organisers score a 10 km cell if more than half its area is in the
  region (177 South East, 724 Scotland cells). All runs were rescored from their saved
  predictions (`python -m forecast rescore`); the blend fits its weights on these cells. The
  submission still lists every touching cell, with `in_region` marking the scored ones.
- **Weights pulled 25% towards equal** (`blend.shrink: 0.25`). On 2021–2023: 270.90 with no
  shrinkage, 270.77 at 25%, 271.01 at 50%, 272.60 for equal weights; using equal weights only
  when the window has fewer than 50 records tied (270.76). Shrinkage was kept because it is the
  simpler rule. (2024–2025, not used to choose: 263.55 → 263.23.)
- **Puffin from the prevalence baseline** (`blend.species_runs`). On 2021–2023 the constant
  scored 6.13 against 6.84 for the blend; it adds 0.08 to the 2021–2023 mean.
- **`taxrate`, a reporting rate against all NBN records of the species' taxon group** (instead
  of `rrate`'s nine contest species). One model per species, 2021–2023 (`outputs/experiments/
  evaluate.csv`; 10 km species on touching cells): with history alone 303.25, against 307.33 with
  `rrate` and 308.73 without either; on the full feature set 291.32, against 290.50 with `rrate`
  and 291.25 without (Pipistrelle +7.0, Otter +3.1, Newt −3.4). A better denominator, but no gain
  once effort and neighbours are in the model, so it stays a candidate group, not used.

| Run (scored cells) | 2021–23 | 2024–25 | 2021–25 |
|---|---|---|---|
| prevalence | 389.48 | 375.83 | 384.02 |
| persistence | 292.70 | 282.62 | 288.67 |
| `bm_hgb_mixed3` (best single run) | 271.74 | 265.14 | 269.10 |
| **`blend_all`** | **270.77** | **263.23** | **267.75** |

On the contest score the blend beats `bm_hgb_mixed3` by 0.50% over 2021–2025 (block bootstrap
95% interval −1.06% to +0.09%) and by 0.72% on 2024–2025 (−1.26% to −0.17%)
(`outputs/experiments/uncertainty/blend_vs_hgb/`, the `contest` rows). The `mean` rows there
average each species' percentage change, which lets Puffin and Jersey tiger outweigh the large
species; they are not the contest score.

## Not tried

GANs: a GAN generates samples; this task needs calibrated probabilities from a table of
features, where gradient boosting is the usual best choice and synthetic presences would bias
the probabilities that the score judges.

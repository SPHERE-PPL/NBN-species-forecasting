#!/usr/bin/env bash
# Model improvements (docs/model_improvements.md): tuning, recency weighting, a detection
# model, more model types, then averaging and calibration fitted on earlier years only.
# Needs NBN_DATA_DIR (or data/ pulled with git lfs) and extra_data/.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
M=configs/blend_members.yaml

# 1. Tune HGB on 2021-2023, check on 2024-2025; writes configs/hgb_tuned.yaml.
$PY -m forecast tune -c configs/tune_hgb.yaml

# 2. Member runs, backtest 2018-2025.
$PY -m forecast run -c configs/hgb_taxeff.yaml -c $M -s run_name=bm_hgb
$PY -m forecast run -c configs/hgb_tuned.yaml -c $M -s run_name=bm_hgb_tuned
# The best tuning trial, kept as a blend member although it did not win the holdout alone.
$PY -m forecast run -c configs/hgb_taxeff.yaml -c $M -s run_name=bm_hgb_t15 -s model.params.learning_rate=0.03 -s model.params.max_iter=800 -s model.params.min_samples_leaf=200 -s model.params.max_features=0.3 -s model.recency_half_life=20
$PY -m forecast run -c configs/hgb_taxeff.yaml -c $M -s run_name=bm_hgb_recency -s model.recency_half_life=8
$PY -m forecast run -c configs/hgb_taxeff.yaml -c $M -s run_name=bm_hgb_detect -s model.detection=taxeff
$PY -m forecast run -c configs/hgb_mixed3.yaml -c $M -s run_name=bm_hgb_mixed3
OMP_NUM_THREADS=8 $PY -m forecast run -c configs/hgb_taxeff.yaml -c $M -s run_name=bm_lgbm -s model.name=lightgbm -s model.params.n_jobs=8   # all threads segfaulted
$PY -m forecast run -c configs/random_forest_per_species_taxeff.yaml -c $M -s run_name=bm_rf
# Cleaned records (no 100-record cap, no environment drop_na): needs code/process_species_v2.py output.
$PY -m forecast run -c configs/hgb_taxeff.yaml -c $M -c configs/clean_records.yaml -s run_name=bm_hgb_clean
# Growth features: change in recorded cells and distance to the recent core (White-tailed eagle).
$PY -m forecast run -c configs/hgb_taxeff.yaml -c $M -s run_name=bm_hgb_growth \
    -s 'features.groups=[climate, landuse, terrain, soil, loc, hist, nbr, region, effort, taxeff, rivers, growth, species]'

# 2b. Baselines. The blend takes Puffin from `prevalence` (blend.species_runs in configs/blend_all.yaml),
# and the report's Table 1 compares against `prevalence` and `persistence`.
$PY -m forecast run -c configs/prevalence.yaml
$PY -m forecast run -c configs/persistence.yaml

# 3. Blends (scored 2021-2025, each year fitted on the three years before it).
$PY -m forecast blend -c configs/blend_calibrate.yaml
$PY -m forecast blend -c configs/blend_all.yaml

# 4. Rescore every run on the cells the contest scores, check the blend's submission files.
$PY -m forecast rescore
$PY code/check_submission.py outputs/runs/blend_all/submission

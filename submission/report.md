# SPHERE-PPL Forecasting Contest – NBN Atlas Species Occurrence Forecasting

**Authors:** Emma Hsueh, Yu-Ting Lin  
**Date:** December 2026

## Introduction

We forecast the probability that each of the nine species is recorded in each cell of its target region in 2026. Gradient-boosted trees learn from past records, recording effort, neighbouring records and environment; eight model variants are averaged per species. In backtests on 2021–2025 our mean binomial deviance is 267.8, against 384.0 for a prevalence baseline (30% lower).

## 1. Load Data

We rebuilt every species from the raw NBN downloads (1970–2025, verified), keeping records placed to 10 km and dropping the 100-record cap. The core models use the organisers' processed files for the 5 km species and the rebuilt files for Osprey and Adder; one variant uses rebuilt files for all nine. Predictors: the organisers' gridded climate, land use, terrain and soil, plus NBN records per taxon group, rivers, land cover and recorders per cell (`extra_data/SOURCES.md`).

## 2. Prepare Occurrence Data

Records are assigned to the contest grid (762 South East cells). Per issue #2, Osprey and Adder use 10 km cells numbered as in `st_make_grid(uk_grid_5km, cellsize = 10000)`. Their files list every 10 km cell touching the region; `in_region` marks those more than half inside it (Scotland 724, South East 177), the organisers' rule, and only these are scored.

## 3. Construction of Presence and Absence Data

No pseudo-absences: the contest scores every cell. A cell-year is 1 if the species was recorded there that year, else 0 ("not recorded", not "absent"). Features for year *t* use data up to *t*−1 only (checked by scrambling year-*t* data), with the environment of year *t*−1:

- **History:** the species' past records in the cell.
- **Spatial:** recorded neighbours; distance to the nearest recent record.
- **Effort:** records of all species and of the species' taxon group; recorders.
- **Environment:** climate, land use, terrain, soil, rivers, land cover.
- **Region and species:** regional prevalence last year; a species indicator.

In an ablation study (means of each species' percentage change, 95% intervals from a bootstrap over 50 km blocks), spatial features gave the largest gain (−10% deviance) and environment a smaller one (−3%). The temporal block made forecasts worse (+5%) except regional prevalence (removing it: +2.1%), so year-trend and climate-change groups were left out.

## 4. Model Training

Models train on all UK cells, label years 2000 to *T*−1. The core model is one `HistGradientBoostingClassifier` (300 trees, learning rate 0.05) for the 5 km species and one for the 10 km species. Seven variants: (1) recent years weighted more; (2) P(taxon group recorded) × P(species recorded | group recorded); (3) own models with selected feature groups for Jersey tiger, Otter and Red squirrel; (4) the best of 24 tuning settings (not better than the defaults alone); (5) LightGBM; (6) a random forest per species; (7) trained on the rebuilt records. The submission is a per-species weighted average of the eight models' log-odds. Weights are fitted on the three previous years' out-of-sample predictions and pulled 25% towards equal, which steadies rare species. Puffin, with almost no South East records, gets the prevalence constant (0.001) instead, which beat the models on 2021–2023. Probabilities are clipped at 10⁻⁴.

## 5. Model Validation

For each year *T* from 2021 to 2025, models train up to *T*−1 and predict every target cell in *T*. Deviance is summed over scored cells, averaged over years, then over species. Some choices also looked at 2024–2025, so it is a validation set, not a test: a nested walk-forward check shows this overstates skill by about 3%. The final choices used 2021–2023 only.

**Table 1.** Mean binomial deviance per year, 2021–2025 (lower is better). *Persistence* uses only past records.

| Species (region, grid) | Prevalence | Persistence | Core HGB | **Submitted blend** | Reduction vs prevalence |
|---|---|---|---|---|---|
| Jersey tiger (South East, 5 km) | 261.3 | 155.6 | 140.2 | **131.0** | 50% |
| Puffin (South East, 5 km) | 4.3 | 5.8 | 4.4 | **4.3** | 0% |
| White-tailed eagle (South East, 5 km) | 151.7 | 147.2 | 105.8 | **105.6** | 30% |
| Otter (South East, 5 km) | 414.3 | 342.1 | 335.2 | **318.4** | 23% |
| Osprey (Scotland, 10 km) | 787.7 | 487.7 | 488.4 | **484.6** | 38% |
| Common pipistrelle (South East, 5 km) | 872.9 | 802.9 | 748.4 | **740.4** | 15% |
| Red squirrel (South East, 5 km) | 157.5 | 50.1 | 49.4 | **47.1** | 70% |
| Great crested newt (South East, 5 km) | 596.4 | 505.9 | 488.7 | **480.3** | 19% |
| Adder (South East, 10 km) | 210.2 | 100.8 | 99.1 | **98.1** | 53% |
| **Mean (9 species)** | 384.0 | 288.7 | 273.3 | **267.8** | 30% |

On 2024–2025 alone: blend 263.2, core HGB 266.4, prevalence 375.8. On the contest score the blend beats our best single model, variant 3 (269.1), by 0.5% (block-bootstrap 95% interval −1.1% to +0.1%), and on 2024–2025 by 0.7% (−1.3% to −0.2%).

![Figure 1](figures/skill_by_species.png)

**Figure 1.** Deviance reduction against prevalence per species, 2021–2025; the title averages species.

## 6. 2026 Forecast and Limitations

Forecasts follow recent records (e.g. Red squirrel on the Isle of Wight).

![Figure 2](figures/map_blend_all_forecast.png)

**Figure 2.** Submitted 2026 forecast: probability of at least one record per cell; each panel has its own colour scale.

- **Records, not occupancy:** a change in 2026 survey effort moves the truth without any change in the species.
- **2025 is incomplete:** downloaded in August 2026, it still lacks late records, yet trains the models and sets the 2026 weights, so forecasts may be low where records arrive slowly.
- **Puffin:** too few South East records for any model to beat a constant.

## 7. Reproducibility

`git lfs pull`, then `python code/process_species_v2.py` (rebuilt records), `bash code/improve_models.sh` (eight models and the blend; several hours), `python code/check_submission.py` and `python code/make_report_assets.py` (Table 1, figures). Details: `PIPELINE.md`.

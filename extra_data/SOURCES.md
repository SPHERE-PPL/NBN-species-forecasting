# Extra covariates

Built by `code/get_extra_covariates.py`. Raw downloads go to `extra_data/raw/` (not committed).

This page has the build details. The citation, licence and feature groups of every dataset the
forecasts use, including the contest's own data, are in `data_sources.yaml` at the repo root and
on the dashboard's Sources tab.

| File | Contents | Source |
|---|---|---|
| `taxon_effort_5km.csv.gz` | NBN Atlas records per contest 5 km cell, year (1995–2025) and group: `all`, `birds`, `mammals`, `bats`, `moths` (Lepidoptera), `amphibians`, `reptiles`. Absence records excluded. Only records with a 1 km grid reference count; each 1 km square goes to the 5 km cell holding its centre. Great Britain only (OS grid). | NBN Atlas occurrence facets API (`records-ws.nbnatlas.org/occurrences/facets/download`, `facets=grid_ref_1000`), downloaded 8 December 2026. NBN Atlas (2026), https://nbnatlas.org. |
| `river_km_5km.csv` | Kilometres of watercourse per contest 5 km cell (Great Britain). Lines are split into pieces of at most 50 m, each credited to the cell holding its midpoint. | OS Open Rivers (GeoPackage, `watercourse_link`), downloaded 8 December 2026. Contains OS data © Crown copyright and database right 2026, Open Government Licence v3.0. |
| `recorders_5km.csv.gz` | Distinct recorders (`n_recorders`) and datasets (`n_datasets`) per contest 5 km cell and year, pooled over the nine contest species. Recorder names that are blank or contain "withheld" are not counted. | The contest's own data: each species' raw NBN Atlas download (`data/NBN-atlas/species/<Species>/records-*.csv`: `Recorder`, `Dataset name`) joined on Occurrence ID to its processed file (`grid_id`, `Year`). All processed records join. |
| `landcover_5km.csv` | Per contest 5 km cell (Great Britain): share of the cell covered by Zoomstack `woodland`, `surfacewater`, `foreshore`, `urban_areas`, `greenspace` and `national_parks` polygons (exact polygon–cell intersection, shapely; capped at 1). Zoomstack stores woodland, surface water and urban areas at several overlapping generalisation levels, so only the most detailed is used (`type` Local, Local, Regional). Checks: woodland covers 13.4% of Great Britain, national parks 10%; `n_ponds`, surface-water polygons under 1 ha by centroid; `road_km` (public roads: local and minor roads, A and B roads, motorways; 386,000 km in total) and `major_road_km` (A and B roads, motorways), lines split into ≤ 50 m pieces credited to the cell of their midpoint. A current snapshot, so the same in every year. | OS Open Zoomstack (GeoPackage), downloaded 8 December 2026. Contains OS data © Crown copyright and database right 2026, Open Government Licence v3.0. Chosen over the UKCEH Land Cover Map, whose 1 km products need registration and a UKCEH licence, so the panel could not rebuild them from a public repo. |
| `population_5km.csv` | Residents per contest 5 km cell in 2021: 1 km pixels summed by pixel centre (66.9 million in total). | Carnell, E., Tomlinson, S.J. & Reis, S. (2025). UK gridded population at 1 km resolution for 2021 based on Census 2021/2022 and Land Cover Map 2021. NERC EDS Environmental Information Data Centre. https://doi.org/10.5285/7beefde9-c520-4ddf-897a-0167e8918595. Open Government Licence. |
| `sssi_5km.csv` | Share of each contest 5 km cell inside a Site of Special Scientific Interest (exact intersection; capped at 1); 23,861 km² in total. Three English sites stored as curved geometries (Dinton Quarry, Edgehills Quarry, Bushy Park and Home Park; 541 ha, 0.05% of England's SSSI area) are left out, because shapely cannot read curves. | England: Natural England, Sites of Special Scientific Interest (England), environment.data.gov.uk (© Natural England, OGL v3). Scotland: NatureScot, Site of Special Scientific Interest (Scotland), gis-downloads.nature.scot (OGL v3; contains OS data © Crown copyright). Wales: Natural Resources Wales, SSSI, DataMapWales WFS (OGL v3; contains OS data © Crown copyright). Downloaded 8 December 2026. |
| `gcn_ponds_5km.csv` | Per contest 5 km cell and survey year (2017–2019, England): ponds surveyed, ponds where great crested newt eDNA was `present`, and summed Habitat Suitability Index. 5,864 ponds, 1,662 positive. | Natural England, Great Crested Newt eDNA Habitat Suitability Index Pond Surveys for District Level Licensing 2017, 2018, 2019, environment.data.gov.uk. © Natural England, reproduced with the permission of Natural England; OGL v3. |

Not used: HadUK-Grid monthly climate (Met Office, OGL) needs a CEDA login to download, so it
could not be fetched by a script anyone can run. The White-tailed eagle release site on the
Isle of Wight is confidential (Roy Dennis Wildlife Foundation), and `loc` and `range` already
place cells relative to the birds.

The taxon groups, and river length for otter, follow Somekh (2026), NBN Species Forecasting
Contest entry, https://github.com/lucysom/NBN-species-forecasting (commit ca3f9b5). The data
here were downloaded and built independently.

The NBN Atlas keeps receiving records, so downloading again later gives slightly different counts.

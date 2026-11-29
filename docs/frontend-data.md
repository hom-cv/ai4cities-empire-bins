# Frontend model data

The map displays the complaint and rat model outputs separately for each of the
three future calendar months. It does not blend them into a bin placement score.
The former synthetic score sliders are no longer used.

## Files

- `frontend/public/data/areas.geojson`: 2,325 official NYC 2020 census tract
  geometries, with Census GEOIDs, tract names, boroughs, and neighborhood labels.
  Source: [NYC Open Data](https://data.cityofnewyork.us/City-Government/2020-Census-Tracts/63ge-mke6),
  retrieved November 8, 2026. All geometries were identical to those previously
  used by the mock map; synthetic properties have been removed.
- `frontend/public/data/forecast.json.gz`: generated locally and committed to Git so Vercel builds include the forecast snapshot.
  A compact table with one row per mapped BBL and the model's six original prediction fields,
  PLUTO location/address/residential units, and observed twelve-month context.
  A BBL identifies a tax lot and may include multiple buildings.

## Export a model run

From the repository root, using Python with pandas and PyArrow installed:

```bash
python frontend/scripts/export_forecasts.py \
  --predictions models/output/classification-20261113/citywide-2026-09/predictions.parquet \
  --run models/output/classification-20261113/citywide-2026-09/run.json \
  --final-dir data-pipeline/data/build
```

The local classification run is under `models/output/classification-20261113/`.
It uses model branch commit `b100bb3`, archived under that directory's `source/`,
without merging the model branch into the frontend branch. The run directory
also retains `model_commit.txt`, training/inference logs, and the previous map export.

Both models were retrained on a fixed sample of 5,000 BBLs (seed 42), using
December 2022–December 2025 training origins and labels through March 2026.
March 2026 is the validation origin (April–June outcomes); June is the held-out
evaluation origin (July–September outcomes). Complaint labels are binary:
at least one core complaint in the target month. Rat labels retain the
inspection-conditioned definition. Neither model was trained on the full city.

`backtest/` contains the fitted models, evaluation, metrics, and plots.
`infer_citywide.py` reuses those fitted models for the September 2026 origin,
producing October, November, and December probabilities in `citywide-2026-09/`.
It uses the saved feature order and predicts in batches of 10,000 lots.
Both tasks use `predict_proba`; no complaint counts are inferred from probabilities.
The run predicts 858,284 lots, maps 857,347, and excludes 937 without usable
coordinates. Another 76 mapped lots have no matching tract and are excluded
from tract aggregates and drill-down.
The citywide run links to `backtest/` for historical evaluation. Outcomes for
October–December are unavailable in this snapshot.

The export is a single gzip-compressed JSON file (about 32 MB), with `schema: 1`,
`meta`, `columns`, and `rows`. Column names occur once to avoid duplicating them
for hundreds of thousands of lots. The browser decompresses the file with
`DecompressionStream`, validates its rows, and draws only visible markers within the selected tract. No API server or partitioned-file hierarchy is needed.

Production builds run `scripts/validate-forecast.mjs` before Vite. Missing or invalid
forecasts fail the build. Vite copies the committed snapshot into
`dist/data/forecast.json.gz`. Use `npm run build` as the Vercel build command when
the project root is `frontend`. Updating the data requires exporting, validating,
and committing a new snapshot; deployment does not retrain models or refresh data.

The exporter requires one unique BBL per row, a single origin matching
`run.json`, probabilities in [0, 1] for both tasks. Complaint columns are
`pred_sr_core_probability_next_{1,2,3}m`; rat columns remain
`pred_rat_active_probability_next_{1,2,3}m`. Count-model exports are rejected.
It joins PLUTO and the monthly panel at that origin without changing source data.
PLUTO `pluto_bct2020` is converted from borough digit plus six-digit tract to
Census GEOID using NYC county codes, then checked against the boundary IDs.
Missing coordinates are counted and excluded; an unmatched tract remains null.
Missing historical inspection rates remain null, never zero.

Run metadata includes sampling, training dates, model classes, source hashes,
and counts of mapped/unmapped rows. If the run directory (or its explicit `evaluation_source_run`) contains `metrics.csv`,
its per-horizon evaluation is displayed with its own outcome month alongside the predictions. Model outputs
and history are never presented as causal evidence of bin effectiveness or as
curb-space eligibility. Rat evaluation covers only observed initial inspections.

## Tract aggregates

The map always displays official tract polygons, colored by the selected
lot-average probability for the selected month. Details also show the sum of
complaint probabilities as the expected number of complaint-positive lots. This
is not the expected complaint volume. Both map averages give equal weight to
each contributing lot, and neither is the probability of any event in a tract.
Missing values are excluded independently for each output; no contributors
means unavailable (gray), while true zero remains zero. Details show both
aggregates and contributing counts out of mapped lots in the loaded cohort.
These counts do not establish coverage of all buildings. Months are separate,
not cumulative, and original lot predictions remain unchanged.

Clicking a tract zooms to it and overlays only its PLUTO-assigned tax-lot dots.
Tract polygons stay visible. The filter persists across metric and horizon
changes; Back returns from a lot to its tract, then from the tract to the overview and hides dots. Tracts and lot dots share one palette and fixed numeric ranges across all
months. Complaint breaks are 0.01, 0.02, 0.05, and 0.1 complaint probability per
lot (1%, 2%, 5%, and 10%); rat probability breaks are 10%, 20%, 30%, and 50%. A value equal
to a break stays in the lower band. Both probability scales extend to 100%. Missing values remain gray, distinct from zero.

These fixed ranges are display choices, not validated risk thresholds. They do
not automatically change with month, selection, or a new export.

Tract shading uses mean lot probability for both tasks. Complaint sums in the
sidebar estimate complaint-positive lots. This is per tax lot, not per resident.
Selected tracts fade to keep their lot dots visible. Unmapped and unmatched lots
do not contribute to tract values.

If the forecast export is absent or invalid, the map reports it and does not
fall back to synthetic scores. The exported data is loaded at page refresh.

## Checks

```bash
node --test frontend/tests/*.test.js
python -m unittest discover -s frontend/tests -p 'test_*.py' -v
npm --prefix frontend run build
```

## State and component ownership

`src/state.js` owns navigation (`overview → tract → lot`), metric/horizon,
basemap, and each asset's `idle → loading → ready/error` lifecycle. All map and
sidebar actions use the reducer; Back moves exactly one level and lot selection
must belong to the focused tract. Requests carry monotonically increasing IDs,
so late responses cannot overwrite a newer request. Retry reloads failed assets
and returns to the overview. A selector derives sidebar/map props and caches
aggregates by forecast identity and horizon; these props are not mutable state.

`src/data.js` handles transport and validation. `src/map/navigation.js` owns
camera effects and derives padding from the actual sidebar bounds.
`src/map/hover.js` owns idle/hovered/moving interaction, restores styles, and
suppresses hovers according to navigation. The app disposes requests, React
roots, and map listeners during hot reload. Basemap selection drives both CSS
and the Material UI theme without a second observer-owned state.

`src/forecast.js` is the source for metric definitions, columns, horizons,
aggregation, ranking, numeric ranges, and legend bands. Sidebar composition lives
in `components/Sidebar.jsx`; selection details, model information, and shared components
live alongside it as PascalCase React components. `renderUI.jsx` mounts the sidebar
and legend in one React tree; `theme.js` owns the Material UI themes. Component
styles use MUI `styled()` in adjacent `Component.styles.js` files; global layout and Leaflet styles
remain in CSS. Accordion expansion stays local to Material UI; selection
changes reset selection-specific disclosures while metric/horizon changes retain
them.

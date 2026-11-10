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
- `frontend/public/data/forecast.json.gz`: generated locally and ignored by Git.
  A compact table with one row per mapped BBL and the model's six original prediction fields,
  PLUTO location/address/residential units, and observed twelve-month context.
  A BBL identifies a tax lot and may include multiple buildings.

## Export a model run

From the repository root, using Python with pandas and PyArrow installed:

```bash
python frontend/scripts/export_forecasts.py \
  --predictions models/output/citywide-2026-09/predictions.parquet \
  --run models/output/citywide-2026-09/run.json \
  --final-dir data-pipeline/data/build
```

The local `models/.venv/bin/python` environment has these dependencies. Model
implementations are on the `model` branch (`6e75b48`). The fitted models and
historical evaluation were recovered from the existing `initial-5000` output
stash without applying or deleting that stash. Those models were trained on a
fixed sample of 5,000 BBLs; they have not been retrained on the full city.

The active export uses those fitted models to predict all 858,284 PLUTO lots at
the September 2026 origin (October, November, and December forecasts). It maps
857,347 lots; 937 lack usable coordinates. Of mapped lots, 76 lack a matching
tract identifier and are excluded from tract aggregates and drill-down. Model evaluation
is the original July–September 2026 held-out run and is labeled historical;
there are no observed outcomes for the new forecast months in this snapshot.

The inference used `models.main.prepare_data` for each task at
`window=(2026-09-01, 2026-09-01, 2026-09-01)` with `max_lots=None` and the saved
run's static feature order. Complaint `predict` and rat `predict_proba` were
called on those inputs; the three positive-class probability columns were
retained. Inference reused the fitted objects and did not train new estimators.

The export is a single gzip-compressed JSON file (about 24 MB), with `schema: 1`,
`meta`, `columns`, and `rows`. Column names occur once to avoid duplicating them
for hundreds of thousands of lots. The browser decompresses the file with
`DecompressionStream`, validates its rows, and draws only visible markers within the selected tract. No API server or partitioned-file hierarchy is needed.

The exporter requires one unique BBL per row, a single origin matching
`run.json`, finite nonnegative complaint counts, and probabilities in [0, 1].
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
lot-average forecast for the selected month. Complaint totals in details are the sum of available
lot forecasts; rat probabilities are the equal-weight mean of available lot
probabilities. The latter is not the probability of any rat activity in a tract.
Missing values are excluded independently for each output; no contributors
means unavailable (gray), while true zero remains zero. Details show both
aggregates and contributing counts out of mapped lots in the loaded cohort.
These counts do not establish coverage of all buildings. Months are separate,
not cumulative, and original lot predictions remain unchanged.

Clicking a tract zooms to it and overlays only its PLUTO-assigned tax-lot dots.
Tract polygons stay visible. The filter persists across metric and horizon
changes; Back returns from a lot to its tract, then from the tract to the overview and hides dots. Tracts and lot dots share one palette and fixed numeric ranges across all
months. Complaint breaks are 0.01, 0.02, 0.05, and 0.1 predicted complaints per
lot per month; rat probability breaks are 10%, 20%, 30%, and 50%. A value equal
to a break stays in the lower band. The highest complaint band is open-ended;
probabilities extend to 100%. Missing values remain gray, distinct from zero.

These rounded display ranges were chosen after inspecting all three horizons
of the September 2026 run: lot complaint medians were about 0.0053, tract
medians 0.014–0.015, and lot 99th percentiles 0.132–0.142. Rat probability lot
medians were 9.3–10.1%, tract medians 14.2–15.4%, and lot 99th percentiles
53.6–55.8%. They are descriptive ranges, not validated risk thresholds, and do
not automatically change with month, selection, or a new export.

Tract complaint shading uses the sum divided by contributing lots, matching
individual forecast units; the sidebar retains totals. This is per tax lot,
not per resident. Rat shading uses mean lot probability. Selected tracts fade
to keep their lot dots visible. Unmapped and unmatched lots do not contribute to tract values.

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

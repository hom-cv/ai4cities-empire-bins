# Map data format (`frontend/public/data/areas.geojson`)

The map reads one GeoJSON file. Whatever produces it (the mock script now, the real tract summary later) must follow this format, so the frontend and the pipeline can change independently.

## File

A GeoJSON `FeatureCollection` with one feature per area (census tract for now), plus a `meta` object:

| `meta` field | Type | Meaning |
|---|---|---|
| `mock` | bool | `true` for fake data; the legend says so |
| `unit` | string | `tract`, `block` or `grid` |
| `as_of_month` | string `YYYY-MM` | Last complete month of data used |
| `generated` | string `YYYY-MM-DD` | When the file was made |
| `note` | string | Optional free text |

## Feature properties

| Property | Type | Range | Meaning |
|---|---|---|---|
| `area_id` | string | | Unique id (2020 tract GEOID for real data) |
| `name` | string | | Label shown on hover, e.g. "Tract 312, Brooklyn" |
| `borough` | string | | Borough name |
| `need` | number | 0–1 | Sanitation need score, scaled citywide |
| `pressure` | number | 0–1 | Waste pressure score, scaled citywide |
| `feasibility` | number | 0–1 | Deployment feasibility score, scaled citywide |
| `complaints_12m` | integer | ≥ 0 | Core 311 sanitation complaints, last 12 months |
| `rat_inspections_12m` | integer | ≥ 0 | DOHMH initial inspections, last 12 months |
| `rat_active_rate_12m` | number or null | 0–1 | Share of those inspections finding rats; null if none |
| `res_units` | integer | ≥ 0 | Residential units (PLUTO) |

Rules:
- The three scores are already scaled 0–1 (for example as citywide percentiles); higher always means "more reason to place a bin here".
- The map computes the final score in the browser from the slider weights: `(w_need·need + w_pressure·pressure + w_feasibility·feasibility) / (sum of weights)`, then colors areas by rank.
- Missing values are `null`, never `0`.
- Geometry in WGS84 (longitude, latitude), simplified so the file stays under about 5 MB.

## Making a test file

```bash
python data-pipeline/make_mock_areas.py                               # fake grid over NYC
python data-pipeline/make_mock_areas.py --boundaries tracts.geojson   # real tract shapes, fake numbers
```
# Model interfaces

Both model classes remain abstract. Each task uses one model to predict three future months jointly; no default algorithm or per-month submodels are prescribed.

## Data

- Complaint monthly features: `month_of_year`, `sr_count`, `sr_core_count`, `sr_noncore_count`.
- Rat monthly features: `rod_initial_count`, `rod_initial_active_count`, `rod_compliance_count`, `rod_compliance_active_count`, `rod_treatment_count`, `rod_other_count`, `rod_nearest_lot_count`, `month_of_year`, `sr_core_count`, `sr_rodent_count`.
- Both append eight PLUTO columns once: `pluto_unitsres`, `pluto_unitstotal`, `pluto_bldgarea`, `pluto_builtfar`, `pluto_numfloors`, `pluto_yearbuilt`, `pluto_latitude`, `pluto_longitude`.
- Each input row contains 12 consecutive months, oldest to newest, followed by PLUTO. With `s` static features, complaint width is `48+s` and rat width is `120+s`; defaults are 56 and 128.
- `X` is a float32 DataFrame indexed by `(bbl, month)`. Monthly columns end in `_lag_11m` through `_lag_0m`. Keys and future labels are not features.
- Labels follow their input's row order. Columns 0, 1, 2 mean months `t+1`, `t+2`, `t+3` separately, not cumulative totals.
- Complaint labels: `y_sr_core_count_next_{1,2,3}m`. Rat labels: `y_rat_active_next_{1,2,3}m`.
- Rat labels: 1 = an initial inspection detected activity; 0 = initial inspections occurred and none detected activity; `NaN` = no usable initial inspection result.
- Without the corresponding initial/compliance inspection, its historical `active_count` becomes `NaN`. Keep inspection counts at zero and retain the month. Zero active counts remain valid when inspections occurred.
- Models must handle missing features and ignore missing target entries. Do not replace unavailable labels with zero or discard other observed targets in the same row.

## Model methods

Both constructors accept an optional `estimator`; algorithm selection belongs to the model implementation. Here `n` means training rows and `m` means prediction rows. Shapes below use eight static features.

| Class / method | Input | Return |
|---|---|---|
| `ComplaintForecaster.fit(X, y)` | `X (n,56)`, `y (n,3)`: non-negative counts or `NaN` | Fitted `self` |
| `ComplaintForecaster.predict(X)` | `X (m,56)`, same feature order as training | Numeric array `(m,3)`, finite non-negative counts |
| `RatActivityForecaster.fit(X, y)` | `X (n,128)`, `y (n,3)`: 0, 1 or `NaN` | Fitted `self` |
| `RatActivityForecaster.predict(X)` | `X (m,128)`, same feature order as training | Binary array `(m,3)` |
| `RatActivityForecaster.predict_proba(X)` | `X (m,128)`, same feature order as training | List of three arrays, each `(m,2)` |

`predict_proba` list order is `t+1`, `t+2`, `t+3`; each array's columns are always `[P(0), P(1)]`, even if training observes only one class. Values must be finite, within [0,1], and sum to one per row. The entry point uses column 1 and does not require `classes_`.

## Entry functions

- `prepare_data(final_dir, static_features, window, task, *, training=False, max_lots=None)` returns `(X,y)` for `task="complaint"` or `"rodent"`.
- `window=(start,end,label_cutoff)`. `start` is the first candidate prediction month, not the first historical month. Sample months are `start`, `start+3 months`, etc., through `end`.
- Each sample needs its own preceding 11 months and current month. Missing calendar rows exclude the window; missing feature values do not. Unobserved or post-cutoff labels become `NaN` independently.
- Training drops only rows whose three labels are all missing; prediction retains them. The two training tasks can therefore have different row counts.
- `max_lots=None` uses all PLUTO BBLs; a positive value selects a fixed random cohort with seed 42. Each task's retained matrix must still fit in memory; oversized inputs raise a memory error.
- `train_models(final_dir, static_features, window, complaint_estimator=None, rodent_estimator=None, *, max_lots=None)` returns `((complaint_model,rat_model),training_info)`.
- It prepares complaint data, calls `fit(X,y)` once, releases inputs, then repeats for rats. `training_info` records row counts, observed labels per future month, and feature columns for each task.
- `predict_models(models, final_dir, static_features, predict_month, *, max_lots=None)` prepares each task separately, calls complaint `predict` and rat `predict_proba`, and returns `(predictions,evaluation)`.
- `predictions (m,8)`: `bbl`, `month`, three `pred_sr_core_count_next_{1,2,3}m` columns, then three `pred_rat_active_probability_next_{1,2,3}m` columns. `evaluation (m,14)` adds six true-label columns.
- `main(...)` trains, predicts, evaluates observed labels, saves results and calls `visualize.plot_evaluation()`. Require `train_start <= train_end <= predict_month` and `label_cutoff <= predict_month`.
- Metrics: complaint MAE/RMSE; rat Brier/log loss/ROC AUC/average precision. Report sample counts and coverage; ROC AUC/AP are empty when only one class is observed.
- Save `predictions.parquet`, `evaluation.parquet`, `metrics.csv`, `run.json` and three PNGs outside the input directory. Source data is not rewritten. PLUTO is a supplied snapshot, not historical monthly attributes.

After implementing the model methods, run from the repository root:

```powershell
python -m models.main --train-start 2020-12-01 --train-end 2025-09-01 --label-cutoff 2025-12-01 --predict-month 2026-06-01
```

Tests: `python -m unittest discover -s models/tests -v`. `python -m models.tests.run_interface_check` verifies the full flow on 5,000 BBLs using labeled dummy models; those scores are not project-model performance.

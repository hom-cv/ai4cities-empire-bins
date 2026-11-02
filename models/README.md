# Models

Train complaint-count and rat-activity models from BBL-month data, forecast each of the next three months, and save models, predictions, metrics, and plots.

## Run

Run from the repository root (`C:\Users\Evang\Desktop\Work\AI4C\ai4cities-empire-bins`) in PowerShell:

```powershell
python -m models.main `
  --final-dir "../data/data/final" `
  --train-start 2023-12-01 `
  --train-end 2025-12-01 `
  --label-cutoff 2026-03-01 `
  --validation-month 2026-03-01 `
  --predict-month 2026-06-01 `
  --output-dir "../data/data/model-results/backtest_2026-06"
```

This example trains with labels through March 2026, validates on April-June, and evaluates on July-September. It uses all BBLs; add `--max-lots 5000` for a fixed smaller cohort. Existing output files with the same names are overwritten.

| Argument | Meaning and default |
|---|---|
| `--final-dir` | Input root containing `monthly_panel/` and `pluto.parquet`; defaults to `AI4C/data/data/final`. |
| `--output-dir` | Output root; defaults to the `model-results/` sibling of `final-dir`. Must be outside the input root. |
| `--train-start` | Required. Earliest training sample origin, not the first historical month; December 2023 uses January-December 2023 features. |
| `--train-end` | Required. Latest allowed training origin; candidates occur every three months from `train-start`, through this bound. |
| `--label-cutoff` | Required. Latest month whose true labels may enter training, inclusive. Later labels are masked independently as `NaN`. |
| `--validation-month` | Origin for post-fit validation loss curves; does not control fitting or early stopping. Defaults to `predict-month - 3 months` if on or after `label-cutoff`; otherwise validation is omitted. |
| `--predict-month` | Required. Final forecast origin `t`, using the complete month `t` and its preceding 11 months to predict `t+1`, `t+2`, `t+3`. |
| `--max-lots` | Optional positive BBL limit, sampled from PLUTO with seed 42. Omit to use all BBLs. |
| `--static-features` | Space-separated PLUTO columns replacing the eight defaults below. Pass without values to omit static features. |

Dates must be first-of-month `YYYY-MM-01` values. Require `train-start <= train-end <= predict-month` and `label-cutoff <= predict-month`. An explicit validation origin must satisfy `label-cutoff <= validation-month <= predict-month - 3 months`.
A June origin means forecasting after June has finished, not on June 1. For example, --predict-month 2026-06-01 means using data from July 2025 to June 2026 to predict July, August, and Sep 2026. Historical feature months may overlap; held-out future labels must remain outside training.

## Input directory

```text
<final-dir>/
  monthly_panel/
    2020.parquet
    ...                 # Additional yearly Parquet files as available
    2026.parquet
  pluto.parquet
```

- Panel rows are unique by `(bbl, month)`; `month` identifies the first day of its calendar month. Required columns are these keys, the dynamic features and labels below, and `sr_label_observed_{1,2,3}m` / `rat_label_observed_{1,2,3}m`.
- PLUTO has one unique non-null `bbl` per lot plus the selected numeric static columns. It is a supplied snapshot reused across months. Raw data and event tables are not read.
- Each sample requires twelve consecutive calendar rows for the same BBL. Missing calendar rows exclude the sample; missing feature values are retained. Training drops only samples with all three labels unavailable; prediction retains them. The two tasks can have different training row counts.
- All retained features for one task must fit in memory. Data is read in BBL batches, but concatenated before fitting; memory checks may raise `MemoryError`. Each model also expands inputs across three horizons.

## Features and shapes

- Complaint monthly features: `month_of_year`, `sr_count`, `sr_core_count`, `sr_noncore_count`.
- Rat monthly features: `rod_initial_count`, `rod_initial_active_count`, `rod_compliance_count`, `rod_compliance_active_count`, `rod_treatment_count`, `rod_other_count`, `rod_nearest_lot_count`, `month_of_year`, `sr_core_count`, `sr_rodent_count`.
- Default PLUTO features for both: `pluto_unitsres`, `pluto_unitstotal`, `pluto_bldgarea`, `pluto_builtfar`, `pluto_numfloors`, `pluto_yearbuilt`, `pluto_latitude`, `pluto_longitude`.
- `prepare_data(...)` returns `(X, y)`. `X` is a float32 DataFrame indexed by `(bbl, month)`, ordered from lag 11 through lag 0, with each month's dynamic features in the order above, then static features once. Column names end in `_lag_11m` through `_lag_0m`; keys and future labels are excluded.
- With `s` static features, complaint `X` has shape `(n,48+s)` and rat `X` has shape `(n,120+s)`. Defaults are `(n,56)` and `(n,128)`. Each task's NumPy `y` has shape `(n,3)` in exactly the same row order as its `X`.
- Target columns 0, 1, 2 correspond to `t+1`, `t+2`, `t+3` separately, not cumulative totals: complaint sources are `y_sr_core_count_next_{1,2,3}m`; rat sources are `y_rat_active_next_{1,2,3}m`.
- Rat labels: 1 = initial inspection detected activity; 0 = initial inspections occurred without detected activity; `NaN` = no usable initial inspection result. Unavailable labels are never replaced with zero.
- A historical initial/compliance `active_count` becomes `NaN` when its corresponding inspection count is zero or missing. Keep the month and inspection count; zero active counts remain valid when inspections occurred.

Both constructors accept an optional single-output `estimator`. Defaults are Poisson `HistGradientBoostingRegressor` and `HistGradientBoostingClassifier`; each wrapper pools observed `(sample,horizon)` pairs into one model. Below, `n` is training rows and `m` is prediction rows, with eight static features.

| Method | Input | Output |
|---|---|---|
| `ComplaintForecaster.fit(X, y)` | `X (n,56)`, non-negative counts / `NaN` in `y (n,3)` | Fitted `self` |
| `ComplaintForecaster.predict(X)` | `X (m,56)` | Finite non-negative array `(m,3)` |
| `RatActivityForecaster.fit(X, y)` | `X (n,128)`, 0 / 1 / `NaN` in `y (n,3)` | Fitted `self` |
| `RatActivityForecaster.predict(X)` | `X (m,128)` | Binary array `(m,3)`, using probability threshold 0.5 |
| `RatActivityForecaster.predict_proba(X)` | `X (m,128)` | List of three arrays, each `(m,2)`, ordered by horizon |

## Output directory

| File under `output-dir/` | Contents |
|---|---|
| `complaint_model.joblib`, `rodent_model.joblib` | Complete fitted objects saved before final prediction/evaluation, with `feature_names_in_`, `n_features_in_`, `training_window_`, and `library_versions_`. |
| `predictions.parquet` | `(m,8)`: `bbl`, `month`, `pred_sr_core_count_next_{1,2,3}m`, `pred_rat_active_probability_next_{1,2,3}m`. One row per BBL at `predict-month`. |
| `evaluation.parquet` | `(m,14)`: predictions plus six true-label columns named above. Unavailable true labels remain `NaN`. |
| `metrics.csv` | Six rows: two tasks, three horizons each. Complaint MAE/RMSE; rat Brier/log loss/ROC AUC/AP; observed counts, label coverage, and reasons for unavailable metrics. |
| `loss_history.csv` | Columns: `task`, `split`, `iteration`, `loss`, `n_labels`, `reason`. Complaint half Poisson deviance / rat log loss, averaged over observed targets; iteration starts at 1. |
| `run.json` | Input path, sampling, date ranges, feature order, training/label counts, boosting iterations, validation details, model filenames, and library versions. |
| `errors.png`, `complaint_totals.png` | Per-horizon errors and predicted versus observed complaint totals. |
| `rodent_probability.png`, `loss_curves.png` | Rat calibration/ROC/precision-recall plots and per-iteration training/validation losses. |
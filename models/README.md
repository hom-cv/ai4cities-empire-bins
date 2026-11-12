# Models

Train binary core-complaint and rat-activity models from BBL-month data. Predict each of the next three months separately and save models, probabilities, metrics, and plots.

## Run

Run from the repository root (`C:\Users\Evang\Desktop\Work\AI4C\ai4cities-empire-bins`) in PowerShell:

```powershell
$env:PIPENV_PIPFILE = (Resolve-Path ".\data-pipeline\Pipfile").Path
$env:PIPENV_VENV_IN_PROJECT = "1"
$env:PIPENV_IGNORE_VIRTUALENVS = "1"
pipenv sync
$run = Get-Content "../data/data/model-results/20261102/run.json" -Raw | ConvertFrom-Json
$staticFeatures = @($run.static_features)
pipenv run python -m models.main `
  --final-dir $run.final_dir `
  --train-start $run.train_window[0] `
  --train-end $run.train_window[1] `
  --label-cutoff $run.train_window[2] `
  --validation-month $run.loss_validation_month `
  --predict-month $run.predict_month `
  --static-features @staticFeatures `
  --output-dir "../data/data/model-results/20261109_architecture"
```

Models share the Python 3.14 Pipenv environment defined by `data-pipeline/Pipfile` and its lock file. Install Python 3.14 and Pipenv first; see [Python setup](../docs/python-setup.md). The example reuses the December 2023-December 2025 training origins and features recorded in `20261102/run.json`, trains with labels through March 2026, validates on April-June, and evaluates on July-September. It uses all BBLs; add `--max-lots 5000` for a smaller fixed cohort. Existing files in the selected output directory are overwritten.

| Argument | Meaning and default |
|---|---|
| `--final-dir` | Input root containing `monthly_panel/` and `pluto.parquet`; defaults to `AI4C/data/data/final`. |
| `--output-dir` | Output root; defaults to the `model-results/` sibling of `final-dir`. Must be outside the input root. |
| `--train-start` | Required. Earliest training sample origin, not the first historical month; December 2022 uses January-December 2022 features. |
| `--train-end` | Required. Latest allowed training origin; candidates occur every three months from `train-start`, through this bound. |
| `--label-cutoff` | Required. Latest month whose true labels may enter training, inclusive. Later labels are masked independently as `NaN`. |
| `--validation-month` | Origin for time-validation early stopping, both classification thresholds, and loss curves. Defaults to `predict-month - 3 months` if on or after `label-cutoff`; otherwise validation is omitted. |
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
- All retained features for one task must fit in memory. Data is read in BBL batches, but concatenated before fitting; memory checks may raise `MemoryError`. Training expands only observed target pairs. Complaint prediction reuses one `(m,P+1)` feature buffer; rat prediction retains its original `(3*m,P+1)` horizon expansion.

## Features and shapes

- Complaint monthly features: `month_of_year`, `sr_count`, `sr_core_count`, `sr_noncore_count`.
- Rat monthly features: `rod_initial_count`, `rod_initial_active_count`, `rod_compliance_count`, `rod_compliance_active_count`, `rod_treatment_count`, `rod_other_count`, `rod_nearest_lot_count`, `month_of_year`, `sr_core_count`, `sr_rodent_count`.
- Default PLUTO features for both: `pluto_unitsres`, `pluto_unitstotal`, `pluto_bldgarea`, `pluto_builtfar`, `pluto_numfloors`, `pluto_yearbuilt`, `pluto_latitude`, `pluto_longitude`.
- `prepare_data(...)` returns `(X, y)`. `X` is a float32 DataFrame indexed by `(bbl, month)`, ordered from lag 11 through lag 0, with each month's dynamic features in the order above, then static features once. Column names end in `_lag_11m` through `_lag_0m`; keys and future labels are excluded.
- With `s` static features, complaint `X` has shape `(n,48+s)` and rat `X` has shape `(n,120+s)`. Defaults are `(n,56)` and `(n,128)`. Each task's NumPy `y` has shape `(n,3)` in exactly the same row order as its `X`.
- Target columns 0, 1, 2 correspond to `t+1`, `t+2`, `t+3` separately, not cumulative totals: complaint sources are `y_sr_core_count_next_{1,2,3}m`; rat sources are `y_rat_active_next_{1,2,3}m`.
- Complaint labels: source count 0 becomes 0; any positive count becomes 1; unavailable labels remain `NaN`. Counts in the source panel and historical features are preserved. Exported binary truth columns are `y_sr_core_any_next_{1,2,3}m`.
- Rat labels: 1 = initial inspection detected activity; 0 = initial inspections occurred without detected activity; `NaN` = no usable initial inspection result. Unavailable labels are never replaced with zero.
- A historical initial/compliance `active_count` becomes `NaN` when its corresponding inspection count is zero or missing. Keep the month and inspection count; zero active counts remain valid when inspections occurred.

Both constructors accept an optional single-output classifier `estimator` and pool observed `(sample,horizon)` pairs into one model. Complaint defaults to `lightgbm.LGBMClassifier`; rat retains `HistGradientBoostingClassifier`. Existing count-trained complaint models must be retrained. Below, `n` is training rows and `m` is prediction rows, with eight static features.

Both `fit` methods accept optional keyword arguments `X_val (v,P)` and `y_val (v,3)`, with the same feature order as training. These later labels select stopping iterations and thresholds; they are never appended to training targets. LightGBM uses its best validation iteration for prediction and treats calendar-month columns and the appended horizon as categorical features. Custom classifiers with `X_val` support receive the later validation data too.
Defaults: complaint learning rate 0.03, at most 1000 trees, 15 leaves, minimum 75 samples per leaf, L2 10, row/column sampling 0.9, two CPU threads, stopping patience 50; rat learning rate 0.03, at most 1000 trees, 15 leaves, minimum 50 samples per leaf, L2 5, patience 20. Without usable explicit validation, complaint uses its tree limit and rat uses native internal validation.

| Method | Input | Output |
|---|---|---|
| `ComplaintForecaster.fit(X, y)` | `X (n,56)`, 0 / 1 / `NaN` in `y (n,3)` | Fitted `self` |
| `ComplaintForecaster.predict(X)` | `X (m,56)` | Binary array `(m,3)`, using saved `threshold_` |
| `ComplaintForecaster.predict_proba(X)` | `X (m,56)` | List of three arrays, each `(m,2)`, ordered by horizon |
| `RatActivityForecaster.fit(X, y)` | `X (n,128)`, 0 / 1 / `NaN` in `y (n,3)` | Fitted `self` |
| `RatActivityForecaster.predict(X)` | `X (m,128)` | Binary array `(m,3)`, using saved `threshold_` |
| `RatActivityForecaster.predict_proba(X)` | `X (m,128)` | List of three arrays, each `(m,2)`, ordered by horizon |

Each model's scalar `threshold_` maximizes pooled F1 on its observed validation labels; it stays 0.5 without both classes. Probabilities retain columns `[P(0), P(1)]`; a probability at or above the threshold gives label 1. Never tune thresholds on final evaluation labels. A single training class produces constant predictions. Pooling reduces threshold instability when individual horizons have few positive validation labels.

## Output directory

| File under `output-dir/` | Contents |
|---|---|
| `complaint_model.joblib`, `rodent_model.joblib` | Complete fitted objects saved before final prediction/evaluation, with `feature_names_in_`, `n_features_in_`, `training_window_`, and `library_versions_`. |
| `predictions.parquet` | `(m,8)`: `bbl`, `month`, `pred_sr_core_probability_next_{1,2,3}m`, `pred_rat_active_probability_next_{1,2,3}m`. Values are probabilities of label 1. One row per BBL at `predict-month`. |
| `evaluation.parquet` | `(m,14)`: predictions plus six true-label columns named above. Unavailable true labels remain `NaN`. |
| `metrics.csv` | Six rows: two tasks, three horizons each. Both report Brier, log loss, ROC AUC, AP, threshold, accuracy, precision, recall, F1, observed counts, and coverage. Undefined precision is recorded as 0. ROC AUC/AP are unavailable with one observed class. |
| `loss_history.csv` | Columns: `task`, `split`, `iteration`, `loss`, `n_labels`, `reason`, `loss_name`, and `selected_iteration` for complaint native histories. Both tasks use log loss. Complaint reuses fitting-time histories when available; rat retains staged prediction evaluation. LightGBM curves include patience rounds; the dotted line marks its selected prediction iteration. Constant/unsupported estimators have no curve. |
| `run.json` | Input path, sampling, date ranges, feature order, training/label counts, selected boosting iterations, estimator settings, `validation_used_for_fit`, scalar `complaint_threshold` / `rodent_threshold`, model filenames, and library versions including LightGBM. |
| `errors.png`, `complaint_positive_totals.png`, `complaint_probability.png`, `rodent_probability.png`, `loss_curves.png` | Brier/log-loss scores; actual versus expected complaint-positive lot counts; calibration/ROC/precision-recall plots; per-iteration training/validation log loss. Rat evaluation uses only lots with usable initial inspection labels. |
| `nearby_group_errors.png`, `nearby_group_totals.csv`, `nearby_group_metrics.csv` | Nearest-unassigned groups of 100/200/500/1000/2000/5000 BBLs, seeded in BBL order using spherical distance; keep the smaller last group and exclude missing locations. The single-row plot shows percentage error `100 * sum(group absolute errors) / sum(actual positives)`, where each group's error is `abs(sum(probabilities) - sum(labels))`. Zero-positive groups contribute to the numerator; a zero denominator is undefined. CSVs also retain mean absolute errors, counts, coverage, and coordinate exclusions. Regenerate without training: `pipenv run python -m models.visualize --results-dir "../data/data/model-results/20261109_2"`; reads `evaluation.parquet`, `run.json`, and the recorded final directory's `pluto.parquet`. |
| `units_positive_rates.png`, `units_group_totals.csv` | Mean predicted probability versus observed positive-label rate by `pluto_unitsres`: 0, 1, 2-4, 5-9, 10-19, 20-49, 50-99, 100+, Unknown. CSV columns `actual_rate` and `expected_rate` divide each group's label/probability sum by its `n_observed`; counts are also retained. Both averages use the same observed BBLs; no observed labels means undefined rates. Missing locations are retained. |

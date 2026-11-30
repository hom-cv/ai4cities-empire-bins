# Models

Predict core complaints and initial-inspection rat activity for each of the next three months. Training runs five borough folds for each task, then fits and saves one citywide model per task.

## Run

Run from the repository root (`C:\Users\Evang\Desktop\Work\AI4C\ai4cities-empire-bins`) in PowerShell:

```powershell
$env:PIPENV_PIPFILE = (Resolve-Path ".\data-pipeline\Pipfile").Path
$env:PIPENV_VENV_IN_PROJECT = "1"
$env:PIPENV_IGNORE_VIRTUALENVS = "1"
pipenv sync
$run = Get-Content "../data/data/model-results/20261109_2/run.json" -Raw | ConvertFrom-Json
$staticFeatures = @($run.static_features)
pipenv run python -m models.main `
  --final-dir $run.final_dir `
  --train-start $run.train_window[0] `
  --train-end $run.train_window[1] `
  --label-cutoff $run.train_window[2] `
  --validation-month $run.loss_validation_month `
  --predict-month $run.predict_month `
  --static-features @staticFeatures `
  --output-dir "../data/data/model-results/20261122_borough_cv"
```

Models share the Python 3.14 Pipenv environment defined by `data-pipeline/Pipfile` and its lock file. The example uses all BBLs and the features and dates from `20261109_2/run.json`. Training origins run quarterly from December 2022 through December 2025, with labels through March 2026. The citywide models use April–June 2026 for time validation and July–September for the final backtest. Add `--max-lots 5000` for a smaller fixed cohort. Existing files in the selected output directory are overwritten. [Python setup](../docs/python-setup.md)

| Argument | Meaning and default |
|---|---|
| `--final-dir` | Input root containing `monthly_panel/` and `pluto.parquet`; defaults to `AI4C/data/data/final`. |
| `--output-dir` | Output root; defaults to the `model-results/` sibling of `final-dir`. Must be outside the input root. |
| `--train-start` | Required. Earliest training sample origin, not the first historical month; December 2022 uses January-December 2022 features. |
| `--train-end` | Required. Latest allowed training origin; candidates occur every three months from `train-start`, through this bound. |
| `--label-cutoff` | Required. Latest month whose true labels may enter training, inclusive. Later labels are masked independently as `NaN`. |
| `--validation-month` | Origin for early stopping and threshold selection in each borough fold and citywide fit, and for the citywide loss curves. Defaults to `predict-month - 3 months` if on or after `label-cutoff`. Without this window both use the default threshold of 0.5. |
| `--predict-month` | Required. Final forecast origin `t`, using the complete month `t` and its preceding 11 months to predict `t+1`, `t+2`, `t+3`. |
| `--max-lots` | Optional positive BBL limit, sampled from PLUTO with seed 42. Omit to use all BBLs. |
| `--num-splits` | Number of disjoint BBL cohorts. Defaults to `1` for the original full-data fit. For example, add `--num-splits 4` to fit and evaluate one shard at a time. |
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
- The wide feature matrix for one shard must fit in memory. Training expands only observed target pairs. The process also holds Parquet buffers, models and the narrower arrays used to score probabilities.

## Split training

`main()`, `train_models()` and `predict_models()` accept the keyword `num_splits`. After applying `max_lots`, the pipeline shuffles BBLs within each borough with seed 42 and distributes them evenly across shards. A BBL's complete history stays together. The split count must be a positive integer at most equal to the number of selected lots.

With two or more shards, the first shard with both observed classes establishes the histogram bins and tree structure. Each remaining nonempty shard updates the existing leaf values once using a binary log-loss Newton step with the model's learning rate and L2 regularization. Only the initializing shard can introduce splits, so changing the shard count can change forecast quality. If no shard contains both classes, the model uses the positive rate across all observed training labels. Split training supports the default classifiers and custom `HistGradientBoostingClassifier` instances with unweighted log loss and no monotonic constraints. Leaf routing uses the scikit-learn version pinned in the project lock file.

Each task runs one five-fold borough CV. Each split-trained model uses its initializing shard's time-validation data for early stopping when available. After all leaf updates, it selects its threshold across the validation shards. The held-out borough is excluded from all three steps in each fold. Training, validation and backtest shards for one task are cached in the system temporary directory. Citywide staged losses are recomputed across all shards.

`run.json` records `num_splits`, each shard's eligible row and per-horizon label counts in `training_splits`, and the one-based initializing shard or constant-forecast reason in `split_initialization` for split runs.

## Features and shapes

- Complaint monthly features: `month_of_year`, `sr_count`, `sr_core_count`, `sr_noncore_count`.
- Rat monthly features: `rod_initial_count`, `rod_initial_active_count`, `rod_compliance_count`, `rod_compliance_active_count`, `rod_treatment_count`, `rod_other_count`, `rod_nearest_lot_count`, `month_of_year`, `sr_core_count`, `sr_rodent_count`.
- Default PLUTO features for both: `pluto_unitsres`, `pluto_unitstotal`, `pluto_bldgarea`, `pluto_builtfar`, `pluto_numfloors`, `pluto_yearbuilt`, `pluto_latitude`, `pluto_longitude`.
- `prepare_data(...)` returns `(X, y)`. `X` is a float32 DataFrame indexed by `(bbl, month)`, ordered from lag 11 through lag 0, with each month's dynamic features in the order above, then static features once. Column names end in `_lag_11m` through `_lag_0m`; keys and future labels are excluded.
- With `s` static features, complaint `X` has shape `(n,48+s)` and rat `X` has shape `(n,120+s)`. Defaults are `(n,56)` and `(n,128)`. Each task's NumPy `y` has shape `(n,3)` in exactly the same row order as its `X`.
- Target columns 0, 1, 2 correspond to `t+1`, `t+2`, `t+3` separately, not cumulative totals: complaint sources are `y_sr_core_count_next_{1,2,3}m`; rat sources are `y_rat_active_next_{1,2,3}m`.
- Complaint labels: source count 0 becomes 0; any positive count becomes 1; unavailable labels remain `NaN`. Counts in the source panel and historical features are preserved. Exported binary truth columns are `y_sr_core_any_next_{1,2,3}m`.
- Rat labels: 1 = initial inspection detected activity; 0 = initial inspections occurred without detected activity; `NaN` = no usable initial inspection result. Unavailable labels are never replaced with zero.
- A historical initial/compliance `active_count` stays `NaN` without a corresponding inspection. An observed zero is a valid inspection result. In sparse folds, a feature with fewer than 50 observed training values cannot form a leaf. The default models use categorical binning for such columns to preserve missing values even when a whole column is empty.

Both models default to scikit-learn's `HistGradientBoostingClassifier` and accept an optional classifier `estimator`. They pool observed (sample, horizon) pairs. Below, `n` counts training rows and `m` counts prediction rows, with eight static features.

The first BBL digit identifies Manhattan (1), Bronx (2), Brooklyn (3), Queens (4) or Staten Island (5). Each fold fits on historical rows from four boroughs. It selects a single threshold per task by maximizing F1 across the three horizons with observed labels in those boroughs at the validation origin. With missing or single-class validation labels, the threshold defaults to 0.5. Each fold scores its held-out borough at the citywide forecast origin. Pooling these held-out predictions measures transfer to unseen boroughs on the same lots, target months and observed labels used in the citywide backtest.
The final citywide `fit` accepts optional `X_val (v,P)` and `y_val (v,3)` for time validation. Both defaults use 15 leaves, at least 50 samples per leaf, early stopping with patience 20, and seed 42. Complaint uses learning rate 0.05, up to 300 rounds and L2 10. Rat uses 0.03, up to 1000 rounds and L2 5.

| Method | Input | Output |
|---|---|---|
| `ComplaintForecaster.fit(X, y)` | `X (n,56)`, 0 / 1 / `NaN` in `y (n,3)` | Fitted `self` |
| `ComplaintForecaster.predict(X)` | `X (m,56)` | Binary array `(m,3)`, using saved `threshold_` |
| `ComplaintForecaster.predict_proba(X)` | `X (m,56)` | List of three arrays, each `(m,2)`, ordered by horizon |
| `RatActivityForecaster.fit(X, y)` | `X (n,128)`, 0 / 1 / `NaN` in `y (n,3)` | Fitted `self` |
| `RatActivityForecaster.predict(X)` | `X (m,128)` | Binary array `(m,3)`, using saved `threshold_` |
| `RatActivityForecaster.predict_proba(X)` | `X (m,128)` | List of three arrays, each `(m,2)`, ordered by horizon |

Each citywide model selects its `threshold_` by maximizing pooled F1 on observed time-validation labels. It defaults to 0.5 when validation labels are missing or contain a single class. Probabilities have columns `[P(0), P(1)]`, and a probability at or above the threshold gives label 1. A single training class produces constant predictions.

## Output directory

| File under `output-dir/` | Contents |
|---|---|
| `complaint_model.joblib`, `rodent_model.joblib` | Complete fitted objects saved before final prediction/evaluation, with `feature_names_in_`, `n_features_in_`, `training_window_`, and `library_versions_`. |
| `predictions.parquet` | `(m,8)`: `bbl`, `month`, `pred_sr_core_probability_next_{1,2,3}m`, `pred_rat_active_probability_next_{1,2,3}m`. Values are probabilities of label 1. One row per BBL at `predict-month`. |
| `evaluation.parquet` | `(m,14)`: predictions plus six true-label columns named above. Unavailable true labels remain `NaN`. |
| `metrics.csv` | Six rows: two tasks, three horizons each. Both report Brier, log loss, ROC AUC, AP, threshold, accuracy, precision, recall, F1, observed counts, and coverage. Undefined precision is recorded as 0. ROC AUC/AP are unavailable with one observed class. |
| `borough_cv_metrics.csv` | 30 rows, one per task, held-out borough and horizon. Includes the fold threshold. `n_validation_rows` counts all eligible backtest lots in that borough. `n_rows` counts observed labels for the horizon. |
| `borough_cv_pooled_metrics.csv` | Six rows keyed by task and horizon for comparison with `metrics.csv`. Probability metrics use pooled out-of-fold probabilities. Binary metrics use each lot's fold threshold, so the pooled threshold field is blank. If any observed label lacks a fitted fold, that horizon's pooled scores are blank with a reason. |
| `loss_history.csv`, `run.json` | Citywide training/validation log loss by iteration, and run metadata including dates, features, fitted settings, thresholds, model files, versions, and the borough CV method and metrics filename. |
| `errors.png`, `complaint_positive_totals.png`, `complaint_probability.png`, `rodent_probability.png`, `loss_curves.png` | Brier/log-loss scores; actual versus expected complaint-positive lot counts; calibration/ROC/precision-recall plots; per-iteration training/validation log loss. Rat evaluation uses only lots with usable initial inspection labels. |
| `nearby_group_errors.png`, `nearby_group_totals.csv`, `nearby_group_metrics.csv` | Nearest-unassigned groups of 100/200/500/1000/2000/5000 BBLs, seeded in BBL order using spherical distance; keep the smaller last group and exclude missing locations. The single-row plot shows percentage error `100 * sum(group absolute errors) / sum(actual positives)`, where each group's error is `abs(sum(probabilities) - sum(labels))`. Zero-positive groups contribute to the numerator; a zero denominator is undefined. CSVs also retain mean absolute errors, counts, coverage, and coordinate exclusions. Regenerate without training: `pipenv run python -m models.visualize --results-dir "../data/data/model-results/20261109_2"`; reads `evaluation.parquet`, `run.json`, and the recorded final directory's `pluto.parquet`. |
| `units_positive_rates.png`, `units_group_totals.csv` | Mean predicted probability versus observed positive-label rate by `pluto_unitsres`: 0, 1, 2-4, 5-9, 10-19, 20-49, 50-99, 100+, Unknown. CSV columns `actual_rate` and `expected_rate` divide each group's label/probability sum by its `n_observed`; counts are also retained. Both averages use the same observed BBLs; no observed labels means undefined rates. Missing locations are retained. |

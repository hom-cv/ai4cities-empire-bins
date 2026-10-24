# Model Implementation Guide

## Shared data

- `dynamic_features` selects monthly columns; `static_features` selects PLUTO columns.
- `X` has shape `(n, 12*q+s)`: `n` samples, `q` monthly features, `s` static features.
- `y_core` uses `y_sr_core_count_next_1m/2m/3m`; `y_rat` uses `y_rat_active_next_1m/2m/3m`.
- Each label array has shape `(n, 3)`, in the same row order as `X`. Columns 0, 1, 2 correspond to 1, 2, 3 months after the sample month.
- Rat labels mean: 1 = an initial inspection detected activity; 0 = initial inspections occurred and none detected activity; `NaN` = no usable result.
- `label_cutoff` is the last complete month whose labels may be used for training. Ignore later labels even if they exist in the files.
- `sr_label_observed_1m/2m/3m` and `rat_label_observed_1m/2m/3m` are label flags: `True` means the corresponding label is available in the dataset.

## main.py

### `prepare_data(final_dir, dynamic_features, static_features, window)`

Return `(X, y_core, y_rat)`:

- `X`: DataFrame `(n, 12*q+s)` with `(bbl, month)` as its index and the feature columns described above.
- `y_core`: floating-point array `(n, 3)` of core complaint counts, with `NaN` for unavailable labels.
- `y_rat`: floating-point array `(n, 3)` containing 0, 1 or `NaN`.


### `train_models(X, y_core, y_rat, complaint_estimator, rodent_estimator)`

Create `ComplaintForecaster(complaint_estimator)` and `RatActivityForecaster(rodent_estimator)`, then call their `fit` methods with the matching labels.
Return the fitted models in complaint/rodent order.

### `predict_models(models, X)`

Return a DataFrame in `X` row order with these eight columns:

```text
bbl
month
pred_sr_core_count_next_1m
pred_sr_core_count_next_2m
pred_sr_core_count_next_3m
pred_rat_active_probability_next_1m
pred_rat_active_probability_next_2m
pred_rat_active_probability_next_3m
```

### `main(final_dir, dynamic_features, static_features, train_window, predict_month, complaint_estimator, rodent_estimator)`

Run the model initialization, training, make prediction, and do evaluation.


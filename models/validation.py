"""Score binary forecasts and validate transfer between New York City's five boroughs."""
import logging

import numpy as np
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss, f1_score,
                             log_loss, precision_recall_curve, precision_score, recall_score, roc_auc_score)

BOROUGHS = {1: "Manhattan", 2: "Bronx", 3: "Brooklyn", 4: "Queens", 5: "Staten Island"}
BINARY_METRICS = ["n_rows", "coverage", "n_positive", "brier", "log_loss", "roc_auc",
                  "average_precision", "threshold", "precision", "recall", "f1", "accuracy", "reason"]
LOGGER = logging.getLogger(__name__)


def f1_threshold(targets, probabilities):
    """Choose one decision threshold from pooled, observed validation pairs."""
    if len(np.unique(targets)) != 2:
        return .5
    precision, recall, thresholds = precision_recall_curve(targets, probabilities)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-15)
    return float(thresholds[np.argmax(f1)])


def configure_histogram_fit(estimator, features, class_counts, has_validation):
    """Handle training folds too sparse for a stratified split or numerical binning."""
    if not has_validation and (len(features) <= 10 or class_counts.min() < 2):
        estimator.set_params(validation_fraction=None)
    # A feature with fewer observed values than one leaf cannot split a tree.
    # Categorical binning also accepts an entirely missing training column in sklearn 1.9.
    minimum = estimator.min_samples_leaf
    preview_counts = np.count_nonzero(~np.isnan(features[:1024]), axis=0)
    sparse = []
    for column in np.flatnonzero(preview_counts < minimum):
        observed = ~np.isnan(features[:, column])
        if not observed.all() and observed.sum() < minimum:
            sparse.append(int(column))
    if sparse:
        estimator.set_params(categorical_features=sparse)


def positive_probabilities(model, X, task):
    """Return the three positive-class probabilities in horizon order."""
    probabilities = model.predict_proba(X)
    if len(probabilities) != 3:
        raise ValueError(f"{task} predict_proba must return three (n,2) arrays, ordered [0,1].")
    columns = []
    for pair in probabilities:
        pair = np.asarray(pair, dtype=float)
        if (pair.shape != (len(X), 2) or not np.isfinite(pair).all()
                or (pair < 0).any() or (pair > 1).any() or not np.allclose(pair.sum(axis=1), 1)):
            raise ValueError(f"{task} probabilities must be finite (n,2) arrays summing to one per row.")
        columns.append(pair[:, 1])
    return np.column_stack(columns)


def binary_metrics(truth, probability, threshold):
    """Score a single horizon on observed labels, using the supplied decision threshold."""
    valid = np.isfinite(truth)
    observed = truth[valid]
    row = dict(n_rows=len(observed), coverage=valid.mean() if len(valid) else np.nan,
               threshold=threshold if np.isscalar(threshold) else np.nan, reason="")
    if not len(observed):
        row["reason"] = "No observed labels" if len(truth) else "No eligible rows in held-out borough"
        return row
    row["n_positive"] = int(observed.sum())
    if probability is None:
        row["reason"] = "No eligible training rows outside held-out borough"
        return row
    forecast = probability[valid]
    if not np.isfinite(forecast).all():
        row["reason"] = "A held-out borough has observed labels but no fitted fold"
        return row
    decisions = forecast >= (threshold if np.isscalar(threshold) else threshold[valid])
    row.update(brier=brier_score_loss(observed, forecast),
               log_loss=log_loss(observed, np.column_stack([1 - forecast, forecast]), labels=[0, 1]),
               accuracy=accuracy_score(observed, decisions),
               precision=precision_score(observed, decisions, zero_division=0),
               recall=recall_score(observed, decisions, zero_division=0),
               f1=f1_score(observed, decisions, zero_division=0))
    if len(np.unique(observed)) == 2:
        row.update(roc_auc=roc_auc_score(observed, forecast),
                   average_precision=average_precision_score(observed, forecast))
    else:
        row.update(roc_auc=np.nan, average_precision=np.nan, reason="Only one observed class")
    return row


def borough_codes(X):
    # Decode each BBL once, then align codes to every (BBL, month) row.
    level = X.index.names.index("bbl")
    digits = X.index.levels[level].str[0]
    if not digits.isin(list("12345")).all():
        raise ValueError("Borough validation requires BBLs starting with a borough digit from 1 to 5.")
    return digits.to_numpy(dtype=np.uint8)[X.index.codes[level]]


def borough_scores(task, code, n_train, truth, forecasts, threshold):
    results = []
    for j in range(3):
        scores = binary_metrics(truth[:, j], None if forecasts is None else forecasts[:, j], threshold)
        results.append(dict(task=task, borough_code=code, borough=BOROUGHS[code], horizon=j + 1,
                            n_train_rows=n_train, n_validation_rows=len(truth), **scores))
    return results


def score_borough_folds(task, train_counts, test_counts, fit_fold, held_batches):
    """Score held-out lots, then pool their probabilities and fold-specific decisions."""
    results, truths, predictions, thresholds = [], [], [], []
    for code, name in BOROUGHS.items():
        n_train, n_test = int(train_counts.sum() - train_counts[code]), int(test_counts[code])
        LOGGER.info("%s CV: holding out %s (%d training rows, %d backtest rows)", task, name, n_train, n_test)
        fold = fit_fold(code) if n_train and n_test else None
        threshold = float(fold.threshold_) if fold is not None else np.nan
        truth = np.empty((n_test, 3))
        forecast = np.full_like(truth, np.nan)
        offset = 0
        for X, y in held_batches(code):
            batch = slice(offset, offset + len(y))
            truth[batch] = y
            if fold is not None:
                forecast[batch] = positive_probabilities(fold, X, task)
            offset += len(y)
            del X, y
        results.extend(borough_scores(task, code, n_train, truth, forecast if fold is not None else None, threshold))
        truths.append(truth)
        predictions.append(forecast)
        thresholds.append(np.full(n_test, threshold))
        del fold
    truth, forecast, threshold = map(np.concatenate, (truths, predictions, thresholds))
    pooled = [dict(task=task, horizon=j + 1, **binary_metrics(truth[:, j], forecast[:, j], threshold))
              for j in range(3)]
    return results, pooled


def validate_boroughs(model, X, y, task, validation, test):
    train_codes = borough_codes(X)
    X_test, y_test = test
    test_codes = borough_codes(X_test)
    if validation:
        val_codes = borough_codes(validation["X_val"])

    def fit_fold(code):
        train = train_codes != code
        calibration = {}
        if validation:
            keep = val_codes != code
            calibration = dict(X_val=validation["X_val"].iloc[keep], y_val=validation["y_val"][keep])
        fold = clone(model, safe=False)
        fold.fit(X.iloc[train], y[train], **calibration)
        return fold

    def held_batches(code):
        held = np.flatnonzero(test_codes == code)
        for start in range(0, len(held), 50_000):
            batch = held[start:start + 50_000]
            yield X_test.iloc[batch], y_test[batch]

    return score_borough_folds(task, np.bincount(train_codes, minlength=6),
                               np.bincount(test_codes, minlength=6), fit_fold, held_batches)

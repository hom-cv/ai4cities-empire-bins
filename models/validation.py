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
               threshold=threshold, reason="")
    if not len(observed):
        row["reason"] = "No observed labels" if len(truth) else "No eligible rows in held-out borough"
        return row
    row["n_positive"] = int(observed.sum())
    if probability is None:
        row["reason"] = "No eligible training rows outside held-out borough"
        return row
    forecast = probability[valid]
    decisions = forecast >= threshold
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


def validate_boroughs(model, X, y, task):
    """Perform five spatial folds on training-window rows before fitting the citywide model."""
    boroughs = borough_codes(X)
    results = []
    for code, name in BOROUGHS.items():
        held = np.flatnonzero(boroughs == code)
        n_train = len(y) - len(held)
        LOGGER.info("%s CV: holding out %s (%d training rows, %d held-out rows)", task, name, n_train, len(held))
        forecasts, threshold = None, np.nan
        if n_train and len(held):
            train = np.flatnonzero(boroughs != code)
            fold = clone(model, safe=False)
            fold.fit(X.iloc[train], y[train])
            threshold = float(fold.threshold_)
            # Bound the temporary horizon matrices when a whole borough has millions of rows.
            forecasts = np.empty((len(held), 3))
            for start in range(0, len(held), 50_000):
                batch = slice(start, start + 50_000)
                forecasts[batch] = positive_probabilities(fold, X.iloc[held[batch]], task)
            del fold, train
        results.extend(borough_scores(task, code, n_train, y[held], forecasts, threshold))
    return results

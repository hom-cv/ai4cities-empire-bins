"""Fit one binary histogram booster across disjoint BBL cohorts."""
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
from scipy.special import expit
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.ensemble._hist_gradient_boosting.predictor import TreePredictor
from sklearn.utils._openmp_helpers import _openmp_effective_n_threads

from models.complaint_model import to_long_format
from models.validation import borough_codes, f1_threshold, positive_probabilities, score_borough_folds
from models.visualize import collect_loss_history

def update_leaves(estimator, features, targets):
    """Take one regularized Newton step per visited leaf, one tree at a time."""
    # sklearn 1.9 exposes neither partial_fit nor leaf IDs. Reuse its fitted
    # bin mapper and native router, including its missing/unknown-category rules.
    mapper = estimator._bin_mapper
    binned = mapper.transform(estimator._preprocess_X(features, reset=False))
    threads = _openmp_effective_n_threads()
    raw = np.full(len(targets), estimator._baseline_prediction.item())
    for (tree,) in estimator._predictors:
        raw += tree.predict_binned(binned, mapper.missing_values_bin_idx_, threads)

    for (tree,) in estimator._predictors:
        nodes = tree.nodes.copy()
        nodes["value"] = np.arange(len(nodes))
        router = TreePredictor(nodes, tree.binned_left_cat_bitsets, tree.raw_left_cat_bitsets)
        leaves = router.predict_binned(binned, mapper.missing_values_bin_idx_, threads).astype(np.intp)
        p = expit(raw)
        residual = np.bincount(leaves, weights=targets - p, minlength=len(nodes))
        curvature = np.bincount(leaves, weights=p * (1 - p), minlength=len(nodes))
        denominator = curvature + estimator.l2_regularization
        delta = estimator.learning_rate * np.divide(residual, denominator,
            out=np.zeros_like(residual), where=denominator > 0)
        tree.nodes["value"] += delta
        raw += delta[leaves]


@dataclass
class TrainingShard:
    path: Path
    rows: np.ndarray         # Indexed by borough code
    classes: np.ndarray      # Observed zero/one counts per borough

    @classmethod
    def save(cls, path, X, y):
        codes = borough_codes(X) if len(X) else np.empty(0, dtype=np.uint8)
        joblib.dump((X, y, codes), path, compress=1)
        classes = np.column_stack([np.bincount(codes, weights=(y == label).sum(axis=1), minlength=6)
                                   for label in (0, 1)]).astype(np.int64)
        return cls(path, np.bincount(codes, minlength=6), classes)

    def read(self, borough=None, *, held_out=False):
        X, y, codes = joblib.load(self.path)
        if borough is None:
            return X, y
        mask = codes == borough if held_out else codes != borough
        return X.iloc[mask], y[mask]


def fit_shards(model, shards, *, exclude=None, initial_validation=None):
    """Initialize on the first mixed shard, then visit every other training shard."""
    selected = np.arange(6) != exclude if exclude is not None else slice(None)
    counts = np.array([s.classes[selected].sum(axis=0) for s in shards])
    mixed = np.flatnonzero((counts > 0).all(axis=1))
    if not len(mixed):
        negatives, positives = counts.sum(axis=0)
        if not (negatives + positives):
            raise ValueError("At least one observed target is required.")
        model.classes_, model.threshold_, model.validation_used_ = np.array([0, 1]), .5, False
        model.model_, model.only_answer_ = None, float(positives / (negatives + positives))
        return None

    seed = int(mixed[0])
    X, y = shards[seed].read(exclude)
    validation = {}
    if initial_validation is not None:
        X_val, y_val = initial_validation(seed)
        if np.isfinite(y_val).any():
            validation = dict(X_val=X_val, y_val=y_val)
        del X_val, y_val
    model.fit(X, y, calibrate_threshold=False, **validation)
    model.model_.num_splits_ = len(shards)
    del X, y, validation
    for i, shard in enumerate(shards):
        if i != seed and counts[i].any():
            X, y = shard.read(exclude)
            features, targets = to_long_format(X, y)
            del X, y
            update_leaves(model.model_, features, targets)
            del features, targets
    return seed


def validate_split_boroughs(model, shards, task, validation_shards, test_shards):
    def fit_fold(code):
        fold = clone(model)
        fit_shards(fold, shards, exclude=code,
                   initial_validation=(lambda i: validation_shards[i].read(code)) if validation_shards else None)
        labels, probabilities = [], []
        for shard in validation_shards:
            X, y = shard.read(code)
            observed = np.isfinite(y)
            if observed.any():
                labels.append(y[observed])
                probabilities.append(positive_probabilities(fold, X, task)[observed])
            del X, y
        if labels:
            fold.threshold_ = f1_threshold(np.concatenate(labels), np.concatenate(probabilities))
        return fold

    def held_batches(code):
        return (s.read(code, held_out=True) for s in test_shards if s.rows[code])

    return score_borough_folds(task, sum(s.rows for s in shards), sum(s.rows for s in test_shards),
                               fit_fold, held_batches)


def evaluate_shards(model, batches, task, split):
    """Pool losses by observed label count and calibrate once on all time-validation labels."""
    counts = np.zeros(3, dtype=int)
    loss_sums = None
    labels, forecasts = [], []
    for X, y in batches:
        observed = np.isfinite(y)
        counts += observed.sum(axis=0)
        if observed.any():
            if model.model_ is not None:
                history = collect_loss_history(model, X, y, task, split)
                weighted = history.loss.to_numpy() * observed.sum()
                loss_sums = weighted if loss_sums is None else loss_sums + weighted
            if split == "validation":
                labels.append(y[observed])
                forecasts.append(positive_probabilities(model, X, task)[observed])
        del X, y
    if split == "validation" and labels:
        model.threshold_ = f1_threshold(np.concatenate(labels), np.concatenate(forecasts))
    total = int(counts.sum())
    base = dict(task=task, split=split, loss_name="log_loss", n_labels=total)
    if loss_sums is None:
        reason = "Constant forecast" if total else "No observed labels"
        return [dict(base, iteration=np.nan, loss=np.nan, reason=reason)], counts.tolist()
    return [dict(base, iteration=i, loss=loss / total, reason="", selected_iteration=model.model_.n_iter_)
            for i, loss in enumerate(loss_sums, 1)], counts.tolist()


def train_split_task(model, task, splits, load_train, load_validation, load_test, info):
    estimator = model.estimator
    if estimator is not None and not isinstance(estimator, HistGradientBoostingClassifier):
        raise ValueError("num_splits > 1 requires HistGradientBoostingClassifier.")
    if estimator is not None and (estimator.class_weight is not None or estimator.monotonic_cst is not None):
        raise ValueError("Split leaf updates require unweighted, unconstrained binary log loss.")
    # Cache one task at a time so the five folds can reread the same features
    # without expanding twelve months of panel history for every fold.
    with TemporaryDirectory(prefix="ai4c-training-") as directory:
        shards, validation_shards, test_shards, stats = [], [], [], []
        for i, lots in enumerate(splits):
            X, y = load_train(lot_ids=lots)
            info["feature_columns"][task] = X.columns.tolist()
            stats.append(dict(rows=len(X), labels=np.isfinite(y).sum(axis=0).tolist()))
            shards.append(TrainingShard.save(Path(directory) / f"{i}.joblib", X, y))
            del X, y
            for prefix, loader, cache in (("test", load_test, test_shards),
                                          ("validation", load_validation, validation_shards)):
                if loader is not None:
                    X, y = loader(lot_ids=lots)
                    cache.append(TrainingShard.save(Path(directory) / f"{prefix}-{i}.joblib", X, y))
                    del X, y
        info["training_rows"][task] = sum(s["rows"] for s in stats)
        if not info["training_rows"][task]:
            raise ValueError(f"No eligible {task} samples with twelve consecutive monthly rows.")
        info["training_labels"][task] = np.sum([s["labels"] for s in stats], axis=0).tolist()
        info["training_splits"][task] = stats
        folds, pooled = validate_split_boroughs(model, shards, task, validation_shards, test_shards)
        info["borough_cv_metrics"].extend(folds)
        info["borough_cv_pooled_metrics"].extend(pooled)

        def validation(i):
            return validation_shards[i].read()

        seed = fit_shards(model, shards, initial_validation=validation if load_validation else None)
        info["split_initialization"][task] = (
            {"split": seed + 1} if seed is not None else {"split": None, "reason": "No shard contains both classes"})
        history, _ = evaluate_shards(model, (s.read() for s in shards), task, "train")
        info["loss_history"].extend(history)
        if load_validation:
            history, counts = evaluate_shards(model, (validation(i) for i in range(len(splits))), task, "validation")
            info["loss_history"].extend(history)
            info["loss_validation_labels"][task] = counts

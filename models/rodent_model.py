from __future__ import annotations

import numpy as np
from typing import Self
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.utils.validation import has_fit_parameter

from models.validation import configure_histogram_fit, f1_threshold


def to_long_format(X, y=None):
    """Append horizon; retain only observed target pairs when y is supplied."""
    X = np.asarray(X, dtype=np.float32)
    if y is None: 
        horizons, rows = np.repeat(np.arange(3), len(X)), np.tile(np.arange(len(X)), 3)
    else: 
        y = np.asarray(y, dtype=float) 
        if y.shape != (len(X), 3): 
            raise ValueError("Targets must have shape (n,3).")

        horizons, rows = np.nonzero(np.isfinite(y.T))
    features = np.empty((len(rows), X.shape[1] + 1), dtype=np.float32)
    features[:, :-1], features[:, -1] = X[rows], horizons + 1
    return features, None if y is None else y[rows, horizons]


class RatActivityForecaster(ClassifierMixin, BaseEstimator):
    """One shared classifier; X (n,120+s), y/predictions (n,3)."""

    def __init__(self, estimator: BaseEstimator | None = None):
        self.estimator = estimator

    def fit(self, X: ArrayLike, y: ArrayLike, *, X_val=None, y_val=None, calibrate_threshold=True) -> Self:
        """Fit observed targets; choose a pooled F1 threshold on validation only."""
        if (X_val is None) != (y_val is None):
            raise ValueError("Provide both X_val and y_val.")
        features, targets = to_long_format(X, y)
        if not len(targets):
            raise ValueError("At least one observed target is required.")
        self.classes_, self.threshold_, self.validation_used_ = np.array([0, 1]), .5, False
        class_counts = np.unique(targets, return_counts=True)[1]
        if len(class_counts) == 1:
            self.model_, self.only_answer_ = None, int(targets[0])
            if calibrate_threshold and y_val is not None:
                observed = np.asarray(y_val)[np.isfinite(y_val)]
                if len(np.unique(observed)) == 2:
                    self.threshold_ = float(self.only_answer_)
            return self
        self.model_ = clone(self.estimator) if self.estimator is not None else HistGradientBoostingClassifier(
            learning_rate=.03, max_iter=1000, max_leaf_nodes=15, min_samples_leaf=50,
            l2_regularization=5, early_stopping=True, n_iter_no_change=20, random_state=42)
        fit_params = {}
        if X_val is not None:
            validation_features, validation_targets = to_long_format(X_val, y_val)
            if (len(validation_targets) and has_fit_parameter(self.model_, "X_val")
                    and getattr(self.model_, "early_stopping", None) is not False):
                fit_params = dict(X_val=validation_features, y_val=validation_targets)
        self.validation_used_ = bool(fit_params)
        if self.estimator is None:
            configure_histogram_fit(self.model_, features, class_counts, bool(fit_params))
        self.model_.fit(features, targets.astype(int), **fit_params)
        if calibrate_threshold and X_val is not None and len(np.unique(validation_targets)) == 2:
            positive = int(np.flatnonzero(np.asarray(self.model_.classes_) == 1)[0])
            probabilities = self.model_.predict_proba(validation_features)[:, positive]
            self.threshold_ = f1_threshold(validation_targets, probabilities)
        return self

    def predict(self, X: ArrayLike) -> NDArray:
        """Return binary labels (m,3), using the saved validation threshold."""
        return np.column_stack([p[:, 1] >= getattr(self, "threshold_", .5)
                                for p in self.predict_proba(X)]).astype(int)

    def predict_proba(self, X: ArrayLike) -> list[NDArray]:
        """Return three (m,2) arrays, ordered t+1..t+3 with columns P(0), P(1)."""
        if self.model_ is None:
            active = np.full(3 * len(X), float(self.only_answer_))
        else:
            features, _ = to_long_format(X)
            positive = int(np.flatnonzero(np.asarray(self.model_.classes_) == 1)[0])
            active = self.model_.predict_proba(features)[:, positive]
        return [np.column_stack([1 - p, p]) for p in active.reshape(3, len(X))]

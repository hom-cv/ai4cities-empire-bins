from __future__ import annotations

import numpy as np
from typing import Self
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.utils.validation import has_fit_parameter


def to_long_format(X, y=None):
    """Append horizon; retain only observed target pairs when y is supplied."""
    X = np.asarray(X, dtype=np.float32)  # X: (n, P)
    if y is None:
        #(3*n,) horizons and (3*n,) rows for prediction.
        horizons, rows = np.repeat(np.arange(3), len(X)), np.tile(np.arange(len(X)), 3)
    else: 
        y = np.asarray(y, dtype=float)  # (n, 3)
        if y.shape != (len(X), 3): 
            raise ValueError("Targets must have shape (n,3).")
        
        horizons, rows = np.nonzero(np.isfinite(y.T))
    features = np.empty((len(rows), X.shape[1] + 1), dtype=np.float32)  # (k, P+1)
    # X[rows] and features[:, :-1]: (k, P); horizons+1 and features[:, -1]: (k,).
    features[:, :-1], features[:, -1] = X[rows], horizons + 1
    # Return features: (k, P+1); targets: None for prediction, otherwise (k,).
    return features, None if y is None else y[rows, horizons]


class ComplaintForecaster(RegressorMixin, BaseEstimator):
    """One shared regressor; public X (n,48+s), y/predictions (n,3)."""

    def __init__(self, estimator: BaseEstimator | None = None):
        self.estimator = estimator

    def fit(self, X: ArrayLike, y: ArrayLike, *, X_val=None, y_val=None) -> Self:
        """Fit observed targets; optional validation uses the same feature order."""
        if (X_val is None) != (y_val is None):
            raise ValueError("Provide both X_val and y_val.")
        features, targets = to_long_format(X, y)
        if not len(targets):
            raise ValueError("At least one observed target is required.")
        self.model_ = clone(self.estimator) if self.estimator is not None else HistGradientBoostingRegressor(
            loss="squared_error", learning_rate=.05, max_iter=300, max_leaf_nodes=15,
            min_samples_leaf=50, l2_regularization=10, early_stopping=True,
            n_iter_no_change=20, random_state=42)
        fit_params = {}
        if X_val is not None and has_fit_parameter(self.model_, "X_val"):
            validation_features, validation_targets = to_long_format(X_val, y_val)
            if len(validation_targets):
                fit_params = dict(X_val=validation_features, y_val=validation_targets)
        self.validation_used_ = bool(fit_params)
        self.model_.fit(features, targets, **fit_params)
        return self

    def predict(self, X: ArrayLike) -> NDArray:
        """Return finite non-negative monthly counts (m,3)."""
        features, _ = to_long_format(X)
        return np.maximum(self.model_.predict(features).reshape(3, -1).T, 0)

from __future__ import annotations
import numpy as np
from typing import Self

from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import HistGradientBoostingRegressor

def to_long_format(X):
    """Copy every row 3 times (one per month ahead) and add a 'horizon' column of 1, 2 or 3."""
    X = np.asarray(X, dtype=np.float32)
    horizon = np.repeat([1, 2, 3], len(X)).astype(np.float32)
    return np.column_stack([np.tile(X, (3, 1)), horizon])


class ComplaintForecaster(RegressorMixin, BaseEstimator):
    """Three outputs: y_sr_core_count_next_{1,2,3}m; four monthly features and s static features.
    """

    def __init__(self, estimator: BaseEstimator | None = None) -> None:
        """Optional multi-output estimator or Pipeline; no algorithm is selected here."""
        self.estimator = estimator

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        """Input: X (n,48+s), normally (n,56); y (n,3), with NaN for unavailable labels.
        Train all three future months jointly, ignoring NaN labels; return self.
        """
        X_long = to_long_format(X)
        y_long = np.asarray(y, dtype=float).T.ravel()  
        keep = ~np.isnan(y_long) # skip only the missing answers
        if self.estimator is not None:
            self.model_ = clone(self.estimator)
        else:
            self.model_ = HistGradientBoostingRegressor(loss="poisson", random_state=42)
        self.model_.fit(X_long[keep], y_long[keep])
        return self


    def predict(self, X: ArrayLike) -> NDArray:
        """Input: X (n,48+s), same feature order; output: non-negative counts (n,3)."""
        predictions = self.model_.predict(to_long_format(X))
        return np.clip(predictions.reshape(3, -1).T, 0, None)

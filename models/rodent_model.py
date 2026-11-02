from __future__ import annotations
import numpy as np
from typing import Self

from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import HistGradientBoostingClassifier

def to_long_format(X):
    """Copy every row 3 times (one per month ahead) and add a 'horizon' column of 1, 2 or 3."""
    X = np.asarray(X, dtype=np.float32)
    horizon = np.repeat([1, 2, 3], len(X)).astype(np.float32)

    return np.column_stack([np.tile(X, (3, 1)), horizon])



class RatActivityForecaster(ClassifierMixin, BaseEstimator):
    """Three outputs: y_rat_active_next_{1,2,3}m, conditional on initial inspection.
    """

    def __init__(self, estimator: BaseEstimator | None = None) -> None:
        """Optional multi-output estimator or Pipeline; no algorithm is selected here."""
        self.estimator = estimator

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        """Input: X (n,120+s), normally (n,128); y (n,3) with 0/1 or NaN labels.
        Active-count features are NaN without the corresponding inspection type.
        Train all three future months jointly, ignoring NaN labels; return self.
        """
        X_long = to_long_format(X)
        y_long = np.asarray(y, dtype=float).T.ravel()  
        keep = ~np.isnan(y_long)  # skip only the missing answers
        X_long, y_long = X_long[keep], y_long[keep].astype(int)
        self.classes_ = np.array([0, 1])
        if len(np.unique(y_long)) == 1:
            self.model_, self.only_answer_ = None, y_long[0]
            return self
        if self.estimator is not None:
            self.model_ = clone(self.estimator)
        else:
            self.model_ = HistGradientBoostingClassifier(random_state=42)
        self.model_.fit(X_long, y_long)
        return self


    def predict(self, X: ArrayLike) -> NDArray:
        """Input: X (n,120+s), same feature order; output: binary class labels (n,3)."""

        return np.column_stack([proba[:, 1] >= 0.5 for proba in self.predict_proba(X)]).astype(int)
        

    def predict_proba(self, X: ArrayLike) -> list[NDArray]:
        """Input: X (n,120+s), same feature order.
        Output: list of 3 arrays (n,2), ordered by future month; columns are P(0), P(1).
        """
        n = len(X)
        if self.model_ is None:
            p_active = np.full(3 * n, float(self.only_answer_))
        else:
            p_active = self.model_.predict_proba(to_long_format(X))[:, 1]
        p_active = p_active.reshape(3, n)

        # one (n, 2) array per month ahead, columns [P(no activity), P(activity)]
        return [np.column_stack([1 - p_active[h], p_active[h]]) for h in range(3)]
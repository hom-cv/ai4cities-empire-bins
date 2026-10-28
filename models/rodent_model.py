from __future__ import annotations
from typing import Self

from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin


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
        raise NotImplementedError

    def predict(self, X: ArrayLike) -> NDArray:
        """Input: X (n,120+s), same feature order; output: binary class labels (n,3)."""
        raise NotImplementedError

    def predict_proba(self, X: ArrayLike) -> list[NDArray]:
        """Input: X (n,120+s), same feature order.
        Output: list of 3 arrays (n,2), ordered by future month; columns are P(0), P(1).
        """
        raise NotImplementedError

from __future__ import annotations
from typing import Self

from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, RegressorMixin


class ComplaintForecaster(RegressorMixin, BaseEstimator):
    """Three outputs: y_sr_core_count_next_{1,2,3}m.
    """

    def __init__(self, estimator: BaseEstimator) -> None:
        """Input: a single-output sklearn regressor or Pipeline to clone per output."""
        self.estimator = estimator

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        """Input: X (n,12*q+s), y (n, 3); unavailable labels are NaN, never zero.
        Fit each output on its observed rows; store estimators_; return self.
        """
        raise NotImplementedError

    def predict(self, X: ArrayLike) -> NDArray:
        """Input: X (n,12*q+s), same feature order; output: non-negative counts (n, 3)."""
        raise NotImplementedError

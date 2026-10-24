from __future__ import annotations
from typing import Self

from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin


class RatActivityForecaster(ClassifierMixin, BaseEstimator):
    """Three outputs: y_rat_active_next_{1,2,3}m, conditional on inspection.
    """

    def __init__(self, estimator: BaseEstimator) -> None:
        """Input: a single-output sklearn classifier or Pipeline with predict_proba."""
        self.estimator = estimator

    def fit(self, X: ArrayLike, y: ArrayLike) -> Self:
        """Input: X (n,12*q+s), y (n, 3) with 0/1 labels and NaN for unavailable labels.
        """
        raise NotImplementedError

    def predict(self, X: ArrayLike) -> NDArray:
        """Input: X (n,12*q+s), same feature order; output: binary class labels (n, 3)."""
        raise NotImplementedError

    def predict_proba(self, X: ArrayLike) -> list[NDArray]:
        """Input: X (n,12*q+s)
        Output: list of 3 arrays (n, 2) with class probabilities for each output.
        """
        raise NotImplementedError

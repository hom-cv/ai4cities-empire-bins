from __future__ import annotations
from typing import Self

from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, RegressorMixin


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
        raise NotImplementedError

    def predict(self, X: ArrayLike) -> NDArray:
        """Input: X (n,48+s), same feature order; output: non-negative counts (n,3)."""
        raise NotImplementedError

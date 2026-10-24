from datetime import date
from pathlib import Path

import pandas as pd
from numpy.typing import NDArray
from sklearn.base import BaseEstimator

from .complaint_model import ComplaintForecaster
from .rodent_model import RatActivityForecaster


def prepare_data(
    final_dir: Path, dynamic_features: tuple[str, ...], static_features: tuple[str, ...],
    window: tuple[date, date, date],
) -> tuple[pd.DataFrame, NDArray, NDArray]:
    """Return (X, y_core, y_rat); X is a DataFrame (n,12*q+s), indexed by (bbl,month).
    q/s count dynamic/static features; columns are lag11..0 dynamic features, then static.
    Both label arrays are floating-point (n,3), aligned with X, ordered next 1/2/3 months.
    y_core contains core complaint counts; y_rat contains 0/1; unavailable labels are NaN.
    """
    raise NotImplementedError


def train_models(
    X: pd.DataFrame, y_core: NDArray, y_rat: NDArray,
    complaint_estimator: BaseEstimator, rodent_estimator: BaseEstimator,
) -> tuple[ComplaintForecaster, RatActivityForecaster]:
    """Return both fitted models; fit preprocessing on training data only."""
    raise NotImplementedError


def predict_models(models: tuple[ComplaintForecaster, RatActivityForecaster], X: pd.DataFrame) -> pd.DataFrame:
    """Return index keys and pred_{sr_core_count,rat_active_probability}_next_{1,2,3}m; use class 1."""
    raise NotImplementedError


def main(
    final_dir: Path, dynamic_features: tuple[str, ...], static_features: tuple[str, ...],
    train_window: tuple[date, date, date], predict_month: date,
    complaint_estimator: BaseEstimator, rodent_estimator: BaseEstimator,
) -> pd.DataFrame:
    """Train=(start,end,label_cutoff); prepare_data -> train_models -> predict_models; return forecasts."""
    raise NotImplementedError

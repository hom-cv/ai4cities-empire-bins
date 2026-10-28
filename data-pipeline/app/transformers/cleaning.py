"""Shared loading, logging, and numeric cleaning helpers."""

import numpy as np
import pandas as pd

from app.core.settings import settings

CLEANING_LOG = []


def log_cleaning_step(dataset, step, row_count, note=""):
    CLEANING_LOG.append(
        {
            "dataset": dataset,
            "step": step,
            "rows": int(row_count),
            "note": note,
        }
    )

    print(f"[{dataset}] {step}: {int(row_count):,}" + (f"  ({note})" if note else ""))


def load_raw_dataset(name):
    data = pd.read_parquet(settings.extract_data_dir / name).astype(
        "string[pyarrow]"
    )
    log_cleaning_step(name, "loaded", len(data))

    return data


def to_numeric(values):

    return pd.to_numeric(values, errors="coerce")


def clean_nyc_coordinates(
    data,
    dataset,
    latitude="latitude",
    longitude="longitude",
):
    data[latitude] = to_numeric(data[latitude])
    data[longitude] = to_numeric(data[longitude])
    outside_nyc = data[latitude].notna() & ~(
        data[latitude].between(*settings.nyc_latitude_bounds)
        & data[longitude].between(*settings.nyc_longitude_bounds)
    )
    data.loc[outside_nyc, [latitude, longitude]] = np.nan
    log_cleaning_step(
        dataset,
        "coordinates outside NYC set to blank",
        outside_nyc.sum(),
    )
    log_cleaning_step(
        dataset,
        "rows with no coordinates",
        data[latitude].isna().sum(),
    )

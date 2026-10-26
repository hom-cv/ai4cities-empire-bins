"""311 service request transformation."""

import pandas as pd

from app.constants.datasets import CORE_311_TYPES
from app.transformers.bbl import resolve_bbl
from app.transformers.cleaning import (
    clean_nyc_coordinates,
    load_raw_dataset,
    log_cleaning_step,
)


def clean_311(pluto_index):
    requests_311 = load_raw_dataset("311")
    original_rows = len(requests_311)
    requests_311 = requests_311.drop_duplicates("unique_key")
    log_cleaning_step(
        "311",
        "dropped duplicate unique_key",
        original_rows - len(requests_311),
    )

    requests_311["created_date"] = pd.to_datetime(
        requests_311["created_date"],
        errors="coerce",
    )
    requests_311["closed_date"] = pd.to_datetime(
        requests_311["closed_date"],
        errors="coerce",
    )
    clean_nyc_coordinates(requests_311, "311")
    requests_311 = resolve_bbl(requests_311, "311", pluto_index)

    requests_311["core_type"] = requests_311["complaint_type"].isin(
        list(CORE_311_TYPES)
    ).fillna(False)
    resolution = requests_311["resolution_description"].fillna("").str.lower()
    requests_311["referred_duplicate"] = resolution.str.contains(
        "earlier complaint|duplicate"
    )
    repeat_key = requests_311[["bbl", "complaint_type", "descriptor"]].assign(
        day=requests_311["created_date"].dt.floor("D")
    )
    requests_311["same_day_repeat"] = repeat_key.duplicated(
        keep="first"
    ) & requests_311["bbl"].notna()
    log_cleaning_step("311", "flag core_type", requests_311["core_type"].sum())
    log_cleaning_step(
        "311",
        "flag referred_duplicate",
        requests_311["referred_duplicate"].sum(),
        "closed as repeat of an earlier complaint",
    )
    log_cleaning_step(
        "311",
        "flag same_day_repeat",
        requests_311["same_day_repeat"].sum(),
        "same lot + type + descriptor + day",
    )

    requests_311 = requests_311.rename(
        columns={
            column: f"sr_{column}"
            for column in requests_311.columns
            if column != "bbl"
        }
    )
    requests_311.insert(0, "source", "311")
    requests_311.insert(1, "event_id", "311-" + requests_311["sr_unique_key"])
    requests_311.insert(2, "event_date", requests_311["sr_created_date"])
    log_cleaning_step("311", "final rows", len(requests_311))

    return requests_311

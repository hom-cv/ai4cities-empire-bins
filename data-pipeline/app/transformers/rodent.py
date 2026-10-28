"""Rodent inspection transformation."""

import numpy as np
import pandas as pd

from app.transformers.bbl import build_bbl, resolve_bbl
from app.transformers.cleaning import (
    clean_nyc_coordinates,
    load_raw_dataset,
    log_cleaning_step,
)


def clean_rodent(pluto_index):
    rodent = load_raw_dataset("rodent")
    original_rows = len(rodent)
    rodent = rodent.drop_duplicates()
    log_cleaning_step(
        "rodent",
        "dropped exact duplicate rows",
        original_rows - len(rodent),
    )

    rodent["inspection_date"] = pd.to_datetime(
        rodent["inspection_date"],
        errors="coerce",
    )
    clean_nyc_coordinates(rodent, "rodent")
    constructed_bbl = build_bbl(
        rodent["boro_code"],
        rodent["block"],
        rodent["lot"],
    )
    rodent = resolve_bbl(
        rodent,
        "rodent",
        pluto_index,
        constructed_bbl=constructed_bbl,
    )

    result = rodent["result"].fillna("")
    rodent["is_observation"] = rodent["inspection_type"].isin(
        ["Initial", "Compliance"]
    ).fillna(False)
    rodent["rat_active"] = result.str.contains("Rat Activity")
    rodent["failed_other"] = result.str.contains("Other Reason")
    rodent["key_repeat"] = rodent.duplicated(
        ["job_id", "inspection_type", "inspection_date", "bbl"],
        keep="first",
    )
    log_cleaning_step(
        "rodent",
        "flag is_observation (Initial/Compliance)",
        rodent["is_observation"].sum(),
    )
    log_cleaning_step("rodent", "flag rat_active", rodent["rat_active"].sum())
    log_cleaning_step(
        "rodent",
        "flag key_repeat",
        rodent["key_repeat"].sum(),
        "same job + type + time + lot, different other fields",
    )

    rodent = rodent.sort_values(
        ["inspection_date", "job_id"],
        kind="stable",
    ).reset_index(drop=True)
    rodent = rodent.rename(
        columns={
            column: f"rod_{column}"
            for column in rodent.columns
            if column != "bbl"
        }
    )
    rodent.insert(0, "source", "rodent")
    rodent.insert(
        1,
        "event_id",
        "rod-" + pd.Series(np.arange(len(rodent)), dtype="string"),
    )
    rodent.insert(2, "event_date", rodent["rod_inspection_date"])
    log_cleaning_step("rodent", "final rows", len(rodent))

    return rodent

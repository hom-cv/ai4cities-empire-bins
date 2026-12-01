"""DSNY monthly tonnage transformation.

Produces one row per community district and month. The district key `cd`
uses the PLUTO convention (borough code * 100 + district number, e.g. 101 for
Manhattan CD 1, 312 for Brooklyn CD 12), so it joins to `pluto_cd`.
"""

import pandas as pd

from app.transformers.cleaning import load_raw_dataset, log_cleaning_step, to_numeric

BOROUGH_CODES = {
    "MANHATTAN": 1,
    "BRONX": 2,
    "BROOKLYN": 3,
    "QUEENS": 4,
    "STATEN ISLAND": 5,
}
DISTRICTS_PER_BOROUGH = {1: 12, 2: 12, 3: 18, 4: 14, 5: 3}
TONNAGE_COLUMNS = {
    "refusetonscollected": "dsny_refuse_tons",
    "papertonscollected": "dsny_paper_tons",
    "mgptonscollected": "dsny_mgp_tons",
    "resorganicstons": "dsny_res_organics_tons",
    "schoolorganictons": "dsny_school_organics_tons",
    "leavesorganictons": "dsny_leaves_tons",
    "xmastreetons": "dsny_xmas_tree_tons",
}
OUTPUT_COLUMNS = ["cd", "month", *TONNAGE_COLUMNS.values(), "dsny_organics_tons"]


def parse_tonnage_month(values):
    """Parse DSNY month labels such as '2024 / 07', '2024-07' or '2024/7'."""
    parts = values.astype("string").str.extract(r"^\s*(\d{4})\D+(\d{1,2})")
    year, month = to_numeric(parts[0]), to_numeric(parts[1])
    valid = year.notna() & month.between(1, 12)
    text = (
        year.where(valid).astype("Int64").astype("string")
        + "-"
        + month.where(valid).astype("Int64").astype("string").str.zfill(2)
        + "-01"
    )

    return pd.to_datetime(text, format="%Y-%m-%d", errors="coerce")


def clean_tonnage(raw=None):
    """Return DSNY tonnage aggregated to unique (cd, month) rows."""
    data = load_raw_dataset("tonnage") if raw is None else raw.astype("string")
    data = data.copy()

    names = data["borough"].str.strip().str.upper().str.replace(r"\s+", " ", regex=True)
    borough = names.map(BOROUGH_CODES).astype("Int64")

    if "borough_id" in data:
        borough_id = to_numeric(data["borough_id"]).astype("Int64")
        disagree = borough.notna() & borough_id.notna() & (borough != borough_id)
        log_cleaning_step(
            "tonnage",
            "borough name disagrees with borough_id (name used)",
            disagree.sum(),
        )
        borough = borough.fillna(borough_id)

    district = to_numeric(data["communitydistrict"].str.extract(r"(\d+)")[0])
    limits = borough.map(DISTRICTS_PER_BOROUGH)
    month = parse_tonnage_month(data["month"])
    valid = (
        borough.notna()
        & district.notna()
        & limits.notna()
        & district.between(1, limits.fillna(0).astype(float))
        & month.notna()
    )
    log_cleaning_step(
        "tonnage",
        "dropped rows with unknown borough, district or month",
        (~valid).sum(),
    )

    clean = pd.DataFrame(
        {
            "cd": (borough * 100 + district.astype("Int64"))[valid].astype("int16"),
            "month": month[valid],
        }
    )

    for source, target in TONNAGE_COLUMNS.items():
        clean[target] = (
            to_numeric(data.loc[valid, source]).astype("float64")
            if source in data
            else float("nan")
        )

    duplicates = clean.duplicated(["cd", "month"], keep=False)
    log_cleaning_step(
        "tonnage",
        "rows sharing a district-month (summed)",
        duplicates.sum(),
    )
    value_columns = list(TONNAGE_COLUMNS.values())
    clean = (
        clean.groupby(["cd", "month"], as_index=False)[value_columns]
        .sum(min_count=1)
        .sort_values(["cd", "month"], ignore_index=True)
    )
    clean["dsny_organics_tons"] = clean[
        ["dsny_res_organics_tons", "dsny_school_organics_tons"]
    ].sum(axis=1, min_count=1)
    log_cleaning_step(
        "tonnage",
        "final district-months",
        len(clean),
        f"{clean['cd'].nunique()} districts, "
        f"{clean['month'].min():%Y-%m} to {clean['month'].max():%Y-%m}"
        if len(clean)
        else "",
    )

    return clean[OUTPUT_COLUMNS]

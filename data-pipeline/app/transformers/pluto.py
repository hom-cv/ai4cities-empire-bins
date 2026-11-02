"""PLUTO transformation."""

from app.transformers.bbl import build_bbl, normalize_bbl
from app.transformers.cleaning import load_raw_dataset, log_cleaning_step, to_numeric


def clean_pluto():
    pluto = load_raw_dataset("pluto")
    pluto["bbl"] = normalize_bbl(pluto["bbl"])
    constructed_bbl = build_bbl(
        pluto["borocode"],
        pluto["block"],
        pluto["lot"],
    )
    bbl_differs = pluto["bbl"].notna() & constructed_bbl.notna() & (
        pluto["bbl"] != constructed_bbl
    )
    log_cleaning_step(
        "pluto",
        "bbl differs from borocode/block/lot",
        bbl_differs.sum(),
    )

    pluto["bbl"] = pluto["bbl"].fillna(constructed_bbl)
    original_rows = len(pluto)
    pluto = pluto.dropna(subset=["bbl"]).drop_duplicates("bbl")
    log_cleaning_step(
        "pluto",
        "dropped rows with no bbl or duplicate bbl",
        original_rows - len(pluto),
    )

    numeric_columns = [
        "unitsres",
        "unitstotal",
        "bldgarea",
        "builtfar",
        "numfloors",
        "yearbuilt",
        "latitude",
        "longitude",
    ]

    for column in numeric_columns:
        pluto[column] = to_numeric(pluto[column])

    pluto["yearbuilt"] = pluto["yearbuilt"].where(pluto["yearbuilt"] > 0)
    pluto = pluto.rename(
        columns={
            column: f"pluto_{column}"
            for column in pluto.columns
            if column != "bbl"
        }
    )
    log_cleaning_step("pluto", "final rows", len(pluto))

    return pluto

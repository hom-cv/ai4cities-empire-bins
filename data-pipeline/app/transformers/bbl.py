"""BBL construction and PLUTO lot matching."""

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree  # pyright: ignore[reportAttributeAccessIssue]

from app.core.settings import settings
from app.transformers.cleaning import log_cleaning_step


def normalize_bbl(values):
    """Normalize valid ten-digit borough-block-lot identifiers."""
    values = values.astype("string").str.strip().str.split(".").str[0]
    valid = values.str.fullmatch(r"[1-5]\d{9}") & ~values.str.endswith("0000")

    return values.where(valid.fillna(False))


def build_bbl(borough, block, lot):
    """Build a BBL from borough code, block, and lot."""
    borough_text, block_text, lot_text = (
        value.astype("string").str.strip().str.split(".").str[0]
        for value in (borough, block, lot)
    )

    return normalize_bbl(
        borough_text + block_text.str.zfill(5) + lot_text.str.zfill(4)
    )


def project_coordinates(latitude, longitude):
    """Convert latitude and longitude to approximate meters."""

    return np.column_stack(
        [
            longitude * 111_320 * np.cos(np.radians(40.7)),
            latitude * 110_540,
        ]
    )


class PlutoLotIndex:
    """Searchable PLUTO BBL and coordinate index."""

    def __init__(self, pluto):
        self.bbls = set(pluto["bbl"].dropna())
        lots_with_coordinates = pluto.dropna(
            subset=["pluto_latitude", "pluto_longitude"]
        )
        self.tree = cKDTree(
            project_coordinates(
                lots_with_coordinates["pluto_latitude"].to_numpy(),
                lots_with_coordinates["pluto_longitude"].to_numpy(),
            )
        )
        self.tree_bbl = lots_with_coordinates["bbl"].to_numpy()


def resolve_bbl(data, dataset, pluto_index, constructed_bbl=None):
    """Resolve each row to its best available PLUTO BBL."""
    data["bbl_original"] = data["bbl"]
    bbl = normalize_bbl(data["bbl"])
    source = pd.Series(pd.NA, index=data.index, dtype="string").mask(
        bbl.notna(),
        "reported",
    )
    in_pluto = bbl.isin(pluto_index.bbls).fillna(False)
    log_cleaning_step(dataset, "bbl missing or invalid", bbl.isna().sum())
    log_cleaning_step(dataset, "reported bbl found in PLUTO", in_pluto.sum())

    if constructed_bbl is not None:
        both = bbl.notna() & constructed_bbl.notna()
        log_cleaning_step(
            dataset,
            "reported bbl differs from borough/block/lot",
            (both & (bbl != constructed_bbl)).sum(),
            "often condo billing lot vs unit lot",
        )
        use_constructed = (
            ~in_pluto & constructed_bbl.isin(pluto_index.bbls).fillna(False)
        )
        bbl = bbl.mask(use_constructed, constructed_bbl)
        source = source.mask(use_constructed, "constructed")
        in_pluto |= use_constructed
        log_cleaning_step(
            dataset,
            "bbl built from borough/block/lot",
            use_constructed.sum(),
        )

    needs_match = ~in_pluto & data["latitude"].notna()

    if needs_match.any():
        points = project_coordinates(
            data.loc[needs_match, "latitude"].to_numpy(),
            data.loc[needs_match, "longitude"].to_numpy(),
        )
        distances, indexes = pluto_index.tree.query(points)
        close = distances <= settings.snap_meters
        rows = needs_match[needs_match].index[close]
        bbl.loc[rows] = pluto_index.tree_bbl[indexes[close]]
        source.loc[rows] = "nearest_lot"
        in_pluto.loc[rows] = True
        log_cleaning_step(
            dataset,
            f"bbl from nearest lot within {settings.snap_meters:g} m",
            len(rows),
        )

    if constructed_bbl is not None:
        fill = bbl.isna() & constructed_bbl.notna()
        bbl = bbl.mask(fill, constructed_bbl)
        source = source.mask(fill, "constructed")

    log_cleaning_step(dataset, "bbl not matched to PLUTO", (~in_pluto).sum())

    data["bbl"] = bbl
    data["bbl_source"] = source
    data["bbl_in_pluto"] = in_pluto

    return data

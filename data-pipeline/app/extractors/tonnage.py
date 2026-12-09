"""DSNY monthly tonnage extraction."""

from app.extractors.common import extract_full_dataset


def extract_dsny_tonnage():
    """Download DSNY monthly tonnage by community district.

    The table is small (tens of thousands of rows) and gains a month at a time,
    so it is always downloaded again instead of resuming.
    """
    extract_full_dataset("tonnage", overwrite=True)

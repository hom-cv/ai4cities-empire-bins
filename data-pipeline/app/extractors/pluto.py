"""PLUTO extraction."""

from app.extractors.common import extract_full_dataset


def extract_pluto_lots():
    """Download PLUTO tax lots."""
    extract_full_dataset("pluto")

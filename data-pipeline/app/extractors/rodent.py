"""Rodent inspection extraction."""

from app.extractors.common import extract_full_dataset


def extract_rodent_inspections():
    """Download DOHMH rodent inspections."""
    extract_full_dataset("rodent")

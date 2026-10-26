"""Build filtered event tables and the BBL monthly modeling panel.

Usage (from the data-pipeline directory, after transform.py):
  pipenv run python build.py --start-month 2020-01 --end-month 2026-09

Reads   data/transform/
Writes  data/build/
"""

import argparse
from pathlib import Path

import duckdb

from app.builders.constants import PANEL_COLUMNS
from app.builders.pipeline import build
from app.core.settings import settings

__all__ = ["PANEL_COLUMNS", "build"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=settings.transform_data_dir,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=settings.build_data_dir,
    )
    parser.add_argument(
        "--start-month",
        required=True,
        help="First confirmed complete month, YYYY-MM",
    )
    parser.add_argument(
        "--end-month",
        required=True,
        help="Last confirmed complete month, YYYY-MM",
    )
    arguments = parser.parse_args()

    try:
        build(
            arguments.input_dir,
            arguments.output_dir,
            arguments.start_month,
            arguments.end_month,
        )
    except (ValueError, OSError, duckdb.Error) as error:
        parser.exit(2, f"build failed: {error}\n")


if __name__ == "__main__":
    main()

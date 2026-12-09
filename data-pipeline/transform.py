"""Clean raw downloads and build the combined table.

Usage (from the data-pipeline directory, after extract.py):
  pipenv run python transform.py           # everything
  pipenv run python transform.py tonnage   # only DSNY tonnage (fast)

Reads   data/extract/{pluto,311,rodent,tonnage}/
Writes  data/transform/
"""

import sys

import pandas as pd
from app.core.settings import settings
from app.transformers.bbl import PlutoLotIndex
from app.transformers.cleaning import CLEANING_LOG
from app.transformers.combined import write_combined_table
from app.transformers.pluto import clean_pluto
from app.transformers.rodent import clean_rodent
from app.transformers.service_requests import clean_311
from app.transformers.tonnage import clean_tonnage


def write_tonnage():
    path = settings.transform_data_dir / "tonnage.parquet"
    clean_tonnage().to_parquet(path, index=False)
    print(f"Tonnage -> {path}")


def write_log():
    pd.DataFrame(CLEANING_LOG).to_csv(
        settings.transform_data_dir / "cleaning_log.csv",
        index=False,
    )

    print(f"Log -> {settings.transform_data_dir / 'cleaning_log.csv'}")


def main():
    settings.transform_data_dir.mkdir(parents=True, exist_ok=True)
    arguments = sys.argv[1:]

    if arguments == ["tonnage"]:
        write_tonnage()
        return

    if arguments:
        sys.exit(__doc__)

    pluto = clean_pluto()
    pluto_index = PlutoLotIndex(pluto)
    pluto.to_parquet(settings.transform_data_dir / "pluto.parquet", index=False)
    clean_311(pluto_index).to_parquet(
        settings.transform_data_dir / "sr311.parquet",
        index=False,
    )
    clean_rodent(pluto_index).to_parquet(
        settings.transform_data_dir / "rodent.parquet",
        index=False,
    )
    del pluto

    write_combined_table()
    write_tonnage()
    write_log()


if __name__ == "__main__":
    main()

"""Clean raw downloads and build the combined table.

Usage (from the data-pipeline directory, after extract.py):
  pipenv run python transform.py

Reads   data/extract/{pluto,311,rodent}/
Writes  data/transform/
"""

import pandas as pd

from app.core.settings import settings
from app.transformers.bbl import PlutoLotIndex
from app.transformers.cleaning import CLEANING_LOG
from app.transformers.combined import write_combined_table
from app.transformers.pluto import clean_pluto
from app.transformers.rodent import clean_rodent
from app.transformers.service_requests import clean_311


def main():
    settings.transform_data_dir.mkdir(parents=True, exist_ok=True)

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

    pd.DataFrame(CLEANING_LOG).to_csv(
        settings.transform_data_dir / "cleaning_log.csv",
        index=False,
    )

    print(f"Log -> {settings.transform_data_dir / 'cleaning_log.csv'}")


if __name__ == "__main__":
    main()

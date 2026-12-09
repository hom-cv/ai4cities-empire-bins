"""Shared extraction helpers."""

import pandas as pd

from app.constants.datasets import SCHEMAS
from app.core.settings import settings
from app.services.socrata import SocrataClient

client = SocrataClient(
    settings.api_base_url,
    settings.socrata_app_token,
)


def extract_full_dataset(name, *, overwrite=False):
    """Download a whole dataset in resumable Parquet pages.

    With overwrite=True, existing pages are downloaded again and leftover pages
    from an older, longer download are removed. Used for small datasets that
    gain rows every month.
    """
    schema = SCHEMAS[name]
    columns = client.columns_for(name, schema)
    total = client.count_rows(schema)

    print(f"[{name}] {total:,} rows, {len(columns)} columns")

    folder = settings.extract_data_dir / name
    folder.mkdir(parents=True, exist_ok=True)
    page_count = -(-total // settings.page_size)

    if overwrite:
        for stale in folder.glob("part-*.parquet"):
            if int(stale.stem.removeprefix("part-")) >= page_count:
                stale.unlink()

    for part_number, offset in enumerate(range(0, total, settings.page_size)):
        part = folder / f"part-{part_number:05d}.parquet"

        if part.exists() and not overwrite:
            continue

        rows = client.query(
            schema,
            {
                "$select": ",".join(columns),
                "$order": ":id",
                "$limit": settings.page_size,
                "$offset": offset,
            },
        )
        data = pd.DataFrame(rows, columns=columns).astype("string")
        data.to_parquet(part, index=False)

        print(f"  {min(offset + settings.page_size, total):,} / {total:,}")

    print(f"[{name}] done -> {folder}")

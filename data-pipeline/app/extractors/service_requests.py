"""311 service request extraction and exploration."""

import pandas as pd

from app.constants.datasets import COMPLAINT_PATTERNS, SCHEMAS
from app.core.settings import settings
from app.extractors.common import client

COMPLAINT_FILTER = "(" + " OR ".join(
    f"upper(complaint_type) like '%{pattern}%'" for pattern in COMPLAINT_PATTERNS
) + ")"


def extract_311_requests(since="2020-01-01"):
    """Download 311 requests one month per file."""
    schema = SCHEMAS["311"]
    columns = client.columns_for("311", schema)

    if settings.types_311:
        type_filter = "complaint_type in (" + ",".join(
            f"'{complaint_type}'" for complaint_type in settings.types_311
        ) + ")"
    else:
        type_filter = COMPLAINT_FILTER

    folder = settings.extract_data_dir / "311"
    folder.mkdir(parents=True, exist_ok=True)

    for month in pd.date_range(since, pd.Timestamp.now(), freq="MS"):
        part = folder / f"{month:%Y-%m}.parquet"

        if part.exists():
            continue

        next_month = month + pd.offsets.MonthBegin(1)
        where = (
            f"created_date >= '{month:%Y-%m-%d}T00:00:00' "
            f"AND created_date < '{next_month:%Y-%m-%d}T00:00:00' "
            f"AND {type_filter}"
        )
        frames = []
        offset = 0

        while True:
            rows = client.query(
                schema,
                {
                    "$select": ",".join(columns),
                    "$where": where,
                    "$order": ":id",
                    "$limit": settings.page_size,
                    "$offset": offset,
                },
            )
            frames.append(pd.DataFrame(rows, columns=columns).astype("string"))

            if len(rows) < settings.page_size:
                break

            offset += settings.page_size

        data = pd.concat(frames, ignore_index=True)
        data.to_parquet(part, index=False)

        print(f"  [311] {month:%Y-%m}: {len(data):,} rows")

    print(f"[311] done -> {folder}")


def extract_311_descriptors(year="2025"):
    """Save complaint type and descriptor counts for one year."""
    schema = SCHEMAS["311"]
    where = f"created_date between '{year}-01-01T00:00:00' and '{year}-12-31T23:59:59'"
    settings.extract_data_dir.mkdir(parents=True, exist_ok=True)

    print(f"Counting complaint types in {year} (about a minute)...")

    complaint_types = pd.DataFrame(
        client.query(
            schema,
            {
                "$select": "complaint_type, count(*) AS n",
                "$where": where,
                "$group": "complaint_type",
                "$order": "n DESC",
                "$limit": 5000,
            },
        )
    )
    complaint_types["n"] = complaint_types["n"].astype(int)
    complaint_names = complaint_types["complaint_type"].fillna("").str.upper()
    complaint_types["matches_filter"] = complaint_names.str.contains(
        "|".join(COMPLAINT_PATTERNS)
    )
    complaint_types.to_csv(
        settings.extract_data_dir / f"311_complaint_types_{year}.csv",
        index=False,
    )

    print(complaint_types[complaint_types.matches_filter].to_string(index=False))

    print("\nCounting descriptors for those types...")

    descriptors = pd.DataFrame(
        client.query(
            schema,
            {
                "$select": "complaint_type, descriptor, count(*) AS n",
                "$where": f"{where} AND {COMPLAINT_FILTER}",
                "$group": "complaint_type, descriptor",
                "$order": "n DESC",
                "$limit": 5000,
            },
        )
    )
    descriptors.to_csv(
        settings.extract_data_dir / f"311_descriptors_{year}.csv",
        index=False,
    )

    print(
        f"\nSaved {settings.extract_data_dir}/311_complaint_types_{year}.csv "
        f"and {settings.extract_data_dir}/311_descriptors_{year}.csv"
    )

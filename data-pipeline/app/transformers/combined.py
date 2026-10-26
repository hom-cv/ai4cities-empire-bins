"""Combined PLUTO and event output."""

import duckdb

from app.core.settings import settings
from app.transformers.cleaning import log_cleaning_step


def fetch_row(connection, sql):
    """Run a query that must return one row."""
    row = connection.execute(sql).fetchone()

    if row is None:
        raise RuntimeError(f"Query returned no rows: {sql}")

    return row


def write_combined_table():
    """Join clean PLUTO lots to all clean events."""
    pluto_path = settings.transform_data_dir / "pluto.parquet"
    requests_path = settings.transform_data_dir / "sr311.parquet"
    rodent_path = settings.transform_data_dir / "rodent.parquet"
    output_path = settings.transform_data_dir / "raw_combined.parquet"

    with duckdb.connect() as connection:
        connection.execute(f"""
            CREATE VIEW events AS
            SELECT * FROM read_parquet('{requests_path}')
            UNION ALL BY NAME
            SELECT * FROM read_parquet('{rodent_path}')
        """)
        connection.execute(f"""
            COPY (
                SELECT
                    COALESCE(p.bbl, e.bbl) AS bbl,
                    p.bbl IS NOT NULL AS in_pluto,
                    e.* EXCLUDE (bbl),
                    p.* EXCLUDE (bbl)
                FROM read_parquet('{pluto_path}') p
                FULL OUTER JOIN events e ON p.bbl = e.bbl
            ) TO '{output_path}' (FORMAT parquet)
        """)
        connection.execute(f"""
            CREATE VIEW combined AS
            SELECT * FROM read_parquet('{output_path}')
        """)

        total_rows = fetch_row(connection, "SELECT count(*) FROM combined")[0]
        column_count = len(connection.execute("DESCRIBE combined").fetchall())
        event_count, unique_event_count = fetch_row(
            connection,
            "SELECT count(event_id), count(DISTINCT event_id) FROM combined",
        )
        lots_no_events = fetch_row(
            connection,
            "SELECT count(*) FROM combined WHERE event_id IS NULL",
        )[0]
        events_no_lot = fetch_row(
            connection,
            "SELECT count(*) FROM combined "
            "WHERE event_id IS NOT NULL AND NOT in_pluto",
        )[0]

    log_cleaning_step("combined", "rows", total_rows, f"{column_count} columns")
    log_cleaning_step("combined", "events", event_count)
    log_cleaning_step(
        "combined",
        "duplicate event_id",
        event_count - unique_event_count,
        "should be 0",
    )
    log_cleaning_step("combined", "PLUTO lots with no events", lots_no_events)
    log_cleaning_step("combined", "events with no PLUTO lot", events_no_lot)

    if event_count != unique_event_count:
        raise SystemExit("Validation failed: duplicate event_id in combined table")

    print(f"\nWrote {output_path}")

"""Second-stage event filtering and monthly aggregation."""

from datetime import date

from app.builders.common import next_month, sql_path
from app.builders.constants import (
    KEEP_SERVICE_REQUEST,
    NEW_CORE,
    RODENT_FILTERS,
    SERVICE_REQUEST_FILTERS,
)


def filter_events(connection, output_dir, log):
    """Filter clean event tables and write retained events."""
    input_rows = connection.execute(
        "SELECT count(*) FROM input_sr311"
    ).fetchone()[0]
    connection.execute(
        "CREATE VIEW retained_sr AS "
        f"SELECT * FROM input_sr311 WHERE {KEEP_SERVICE_REQUEST}"
    )
    retained_rows = connection.execute(
        "SELECT count(*) FROM retained_sr"
    ).fetchone()[0]
    log(
        "311",
        "drop_dirty_nontrash",
        input_rows,
        retained_rows,
        input_rows - retained_rows,
    )

    source = "retained_sr"

    for step, flag in (
        ("drop_same_day_repeat", "sr_same_day_repeat"),
        ("drop_referred_duplicate", "sr_referred_duplicate"),
    ):
        view = step + "_sr"
        connection.execute(
            f"CREATE VIEW {view} AS SELECT * FROM {source} WHERE NOT {flag}"
        )
        remaining_rows = connection.execute(
            f"SELECT count(*) FROM {view}"
        ).fetchone()[0]
        log(
            "311",
            step,
            retained_rows,
            remaining_rows,
            retained_rows - remaining_rows,
            note=f"Drop {flag}=TRUE among rows remaining after prior filters",
        )
        retained_rows = remaining_rows
        source = view

    changed_rows = connection.execute(
        f"SELECT count(*) FROM {source} "
        f"WHERE NOT sr_core_type AND ({NEW_CORE})"
    ).fetchone()[0]
    connection.execute(
        "CREATE VIEW sr AS "
        f"SELECT * REPLACE (CASE WHEN {NEW_CORE} THEN TRUE ELSE sr_core_type END "
        f"AS sr_core_type) FROM {source}"
    )
    core_rows = connection.execute(
        "SELECT count(*) FROM sr WHERE sr_core_type"
    ).fetchone()[0]
    log(
        "311",
        "update_core",
        retained_rows,
        retained_rows,
        changed_rows,
        "core_rows",
        core_rows,
    )
    log(
        "311",
        "noncore_rows",
        retained_rows,
        retained_rows,
        metric="noncore_rows",
        value=retained_rows - core_rows,
    )
    connection.execute(
        f"COPY sr TO {sql_path(output_dir / 'sr311.parquet')} "
        "(FORMAT PARQUET, COMPRESSION ZSTD)"
    )

    connection.execute(
        "CREATE VIEW rod AS "
        "SELECT * FROM input_rodent WHERE NOT rod_key_repeat"
    )
    input_rows = connection.execute(
        "SELECT count(*) FROM input_rodent"
    ).fetchone()[0]
    retained_rows = connection.execute(
        "SELECT count(*) FROM rod"
    ).fetchone()[0]
    log(
        "rodent",
        "drop_key_repeat",
        input_rows,
        retained_rows,
        input_rows - retained_rows,
        note="Drop rod_key_repeat=TRUE",
    )
    connection.execute(
        f"COPY rod TO {sql_path(output_dir / 'rodent.parquet')} "
        "(FORMAT PARQUET, COMPRESSION ZSTD)"
    )


def aggregate_events(connection, start, end, log):
    """Create eligible monthly event counts for each source."""
    totals = {}

    for dataset, source, prefix, filters in (
        ("311", "sr", "sr", SERVICE_REQUEST_FILTERS),
        ("rodent", "rod", "rod", RODENT_FILTERS),
    ):
        connection.execute(
            f"CREATE VIEW dated_{prefix} AS "
            "SELECT *, TRY_CAST(event_date AS TIMESTAMP) AS _date "
            f"FROM {source}"
        )
        source_start = date(2009, 1, 1) if prefix == "rod" else start
        exclusions = [
            ("invalid_date", "_date IS NULL"),
            ("date_before_source_start", f"_date < DATE '{source_start}'"),
            ("before_panel_period", f"_date < DATE '{start}'"),
            ("after_panel_period", f"_date >= DATE '{next_month(end)}'"),
            (
                "unmatched_bbl",
                "NOT EXISTS (SELECT 1 FROM input_pluto p WHERE p.bbl = e.bbl)",
            ),
        ]
        remaining_rows = connection.execute(
            f"SELECT count(*) FROM dated_{prefix}"
        ).fetchone()[0]
        conditions = []

        for step, condition in exclusions:
            where = " AND ".join(conditions + [f"({condition})"])
            affected_rows = connection.execute(
                f"SELECT count(*) FROM dated_{prefix} e WHERE {where}"
            ).fetchone()[0]
            log(
                dataset,
                step,
                remaining_rows,
                remaining_rows - affected_rows,
                affected_rows,
                note=condition,
            )
            remaining_rows -= affected_rows
            conditions.append(f"NOT ({condition})")

        where = " AND ".join(conditions)
        connection.execute(
            f"CREATE VIEW valid_{prefix} AS "
            "SELECT *, date_trunc('month', _date)::DATE AS month "
            f"FROM dated_{prefix} e WHERE {where}"
        )
        counts = ", ".join(
            f"count(*) FILTER (WHERE {predicate})::BIGINT AS {name}"
            for name, predicate in filters.items()
        )
        connection.execute(
            f"CREATE TABLE {prefix}_monthly AS "
            "SELECT bbl, month, "
            f"count(*)::BIGINT AS {prefix}_count, {counts} "
            f"FROM valid_{prefix} "
            "GROUP BY bbl, month "
            "ORDER BY bbl, month"
        )
        group_count = connection.execute(
            f"SELECT count(*) FROM {prefix}_monthly"
        ).fetchone()[0]
        log(
            dataset,
            "aggregate_monthly",
            remaining_rows,
            group_count,
            metric="eligible_events",
            value=remaining_rows,
            note="input unit=events; output unit=BBL-months",
            unit="events_to_bbl_months",
        )
        totals[prefix] = remaining_rows

    return totals

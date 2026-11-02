"""Monthly BBL panel generation."""

from contextlib import ExitStack

import pyarrow.compute as pc
import pyarrow.parquet as pq

from app.builders.constants import (
    PANEL_COLUMNS,
    RODENT_FILTERS,
    SERVICE_REQUEST_FILTERS,
)


def panel_query(start, end):
    """Build the SQL query for one batch of complete lot histories."""
    count_columns = {
        "sr": ["sr_count", *SERVICE_REQUEST_FILTERS],
        "rod": ["rod_count", *RODENT_FILTERS],
    }
    counts = ", ".join(
        f"coalesce({prefix}.{name}, 0)::BIGINT AS {name}"
        for prefix, names in count_columns.items()
        for name in names
    )
    future_targets = ", ".join(
        f"lead(sr_count, {horizon}) OVER w AS y_sr_count_next_{horizon}m, "
        f"lead(sr_core_count, {horizon}) OVER w "
        f"AS y_sr_core_count_next_{horizon}m, "
        f"lead(sr_count, {horizon}) OVER w IS NOT NULL "
        f"AS sr_label_observed_{horizon}m, "
        f"CASE WHEN lead(rod_initial_count, {horizon}) OVER w > 0 THEN "
        f"(lead(rod_initial_active_count, {horizon}) OVER w > 0)::TINYINT "
        f"END AS y_rat_active_next_{horizon}m, "
        f"coalesce(lead(rod_initial_count, {horizon}) OVER w > 0, FALSE) "
        f"AS rat_label_observed_{horizon}m"
        for horizon in (1, 2, 3)
    )

    return f"""
        WITH base AS (
            SELECT
                p.bbl,
                dates.month::DATE AS month,
                month(dates.month)::SMALLINT AS month_of_year,
                (date_diff('month', DATE '{start}', dates.month) + 1)::INTEGER
                    AS history_months,
                {counts}
            FROM batch_lots p
            CROSS JOIN generate_series(
                DATE '{start}',
                DATE '{end}',
                INTERVAL '1 month'
            ) dates(month)
            LEFT JOIN sr_monthly sr
                ON sr.bbl = p.bbl AND sr.month = dates.month
            LEFT JOIN rod_monthly rod
                ON rod.bbl = p.bbl AND rod.month = dates.month
        ),
        features AS (
            SELECT
                *,
                rod_initial_active_count::DOUBLE
                    / nullif(rod_initial_count, 0) AS rod_initial_active_rate,
                lag(sr_core_count) OVER w AS sr_core_count_prev_month,
                CASE WHEN history_months >= 3 THEN
                    sum(sr_core_count) OVER (
                        w ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
                    )::BIGINT
                END AS sr_core_count_3m,
                CASE WHEN history_months >= 12 THEN
                    sum(sr_core_count) OVER yr::BIGINT
                END AS sr_core_count_12m,
                CASE WHEN history_months >= 12 THEN
                    sum(rod_initial_count) OVER yr::BIGINT
                END AS rod_initial_count_12m,
                CASE WHEN history_months >= 12 THEN
                    sum(rod_initial_active_count) OVER yr::BIGINT
                END AS rod_initial_active_count_12m,
                CASE WHEN history_months >= 12 THEN
                    sum(rod_initial_active_count) OVER yr::DOUBLE
                        / nullif(sum(rod_initial_count) OVER yr, 0)
                END AS rod_initial_active_rate_12m,
                {future_targets}
            FROM base
            WINDOW
                w AS (PARTITION BY bbl ORDER BY month),
                yr AS (w ROWS BETWEEN 11 PRECEDING AND CURRENT ROW)
        )
        SELECT {', '.join(PANEL_COLUMNS)}
        FROM features
        ORDER BY bbl, month
    """


def write_panel(connection, input_dir, output_dir, start, end, batch_size, totals, log):
    """Write complete lot histories into annual Parquet files."""
    lots = pq.read_table(input_dir / "pluto.parquet", columns=["bbl"])
    sort_order = pc.sort_indices(  # pyright: ignore[reportAttributeAccessIssue]
        lots,
        sort_keys=[("bbl", "ascending")],
    )
    lots = lots.take(sort_order)
    panel_dir = output_dir / "monthly_panel"
    panel_dir.mkdir()
    written_rows = 0
    service_request_total = 0
    rodent_total = 0
    rat_labels_observed = {horizon: 0 for horizon in (1, 2, 3)}
    writers = {}

    with ExitStack() as stack:

        for offset in range(0, len(lots), batch_size):
            connection.register("batch_lots", lots.slice(offset, batch_size))
            reader = connection.execute(
                panel_query(start, end)
            ).to_arrow_reader(65_536)

            for batch in reader:

                month = batch.column("month")
                years = pc.year(month)  # pyright: ignore[reportAttributeAccessIssue]
                unique_years = pc.unique(  # pyright: ignore[reportAttributeAccessIssue]
                    years
                ).to_pylist()

                for year in unique_years:
                    year_mask = pc.equal(  # pyright: ignore[reportAttributeAccessIssue]
                        years,
                        year,
                    )
                    year_batch = batch.filter(year_mask)

                    if year not in writers:
                        writers[year] = stack.enter_context(
                            pq.ParquetWriter(
                                panel_dir / f"{year}.parquet",
                                batch.schema,
                                compression="zstd",
                            )
                        )

                    writers[year].write_batch(year_batch)

                written_rows += len(batch)
                service_request_total += pc.sum(  # pyright: ignore[reportAttributeAccessIssue]
                    batch.column("sr_count")
                ).as_py()
                rodent_total += pc.sum(  # pyright: ignore[reportAttributeAccessIssue]
                    batch.column("rod_count")
                ).as_py()

                for horizon in (1, 2, 3):
                    observed = pc.cast(
                        batch.column(f"rat_label_observed_{horizon}m"),
                        "int64",
                    )
                    observed_count = pc.sum(  # pyright: ignore[reportAttributeAccessIssue]
                        observed
                    ).as_py()
                    rat_labels_observed[horizon] += observed_count

            log(
                "panel",
                "write_lot_batch",
                written_rows,
                written_rows,
                metric="lots_written",
                value=min(offset + batch_size, len(lots)),
                unit="bbl_months",
            )

    month_count = (end.year - start.year) * 12 + end.month - start.month + 1
    totals_match = (
        written_rows == len(lots) * month_count
        and service_request_total == totals["sr"]
        and rodent_total == totals["rod"]
    )

    if not totals_match:
        raise ValueError("Panel row/event totals do not reconcile")

    for path in sorted(panel_dir.glob("*.parquet")):
        parquet = pq.ParquetFile(path)

        if parquet.schema_arrow.names != PANEL_COLUMNS:
            raise ValueError(f"Unexpected panel schema: {path}")

    log(
        "panel",
        "output_rows",
        written_rows,
        written_rows,
        metric="rows",
        value=written_rows,
        unit="bbl_months",
    )
    log(
        "panel",
        "reconcile_311",
        totals["sr"],
        service_request_total,
        metric="sum_sr_count",
        value=service_request_total,
    )
    log(
        "panel",
        "reconcile_rodent",
        totals["rod"],
        rodent_total,
        metric="sum_rod_count",
        value=rodent_total,
    )

    for horizon in (1, 2, 3):
        observed_service_request_labels = len(lots) * max(month_count - horizon, 0)
        log(
            "panel",
            f"label_coverage_{horizon}m",
            written_rows,
            written_rows,
            metric="observed_sr_labels",
            value=observed_service_request_labels,
            unit="bbl_months",
        )
        log(
            "panel",
            f"rat_label_coverage_{horizon}m",
            written_rows,
            written_rows,
            metric="observed_rat_labels",
            value=rat_labels_observed[horizon],
            note=(
                "Complete target month with at least one retained "
                "Initial inspection"
            ),
            unit="bbl_months",
        )

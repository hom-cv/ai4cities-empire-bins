"""Second-stage cleaning and BBL/month features. See docs/data-build.md."""
import argparse
import csv
import re
import shutil
import tempfile
from contextlib import ExitStack
from datetime import date
from pathlib import Path

import duckdb
import pyarrow.compute as pc
import pyarrow.parquet as pq


LOG_COLUMNS = ["dataset", "step", "unit", "input_rows", "output_rows",
               "affected_rows", "metric", "value", "note"]
NEW_CORE = """sr_complaint_type IN ('Missed Collection (All Materials)', 'Dirty Conditions')
    OR (sr_complaint_type = 'Sanitation Condition'
        AND sr_descriptor = '15 Street Cond/Dump-Out/Drop-Off')"""
KEEP_SR = """sr_complaint_type IS DISTINCT FROM 'Dirty Condition'
    OR sr_descriptor IS NOT DISTINCT FROM 'Trash'"""
SR_FILTERS = {
    "sr_core_count": "sr_core_type",
    "sr_noncore_count": "NOT sr_core_type",
    "sr_dirty_trash_count": "sr_complaint_type = 'Dirty Condition' AND sr_descriptor = 'Trash'",
    "sr_dirty_conditions_count": "sr_complaint_type = 'Dirty Conditions'",
    "sr_missed_collection_count": "sr_complaint_type IN ('Missed Collection', 'Missed Collection (All Materials)')",
    "sr_illegal_dumping_count": "sr_complaint_type = 'Illegal Dumping'",
    "sr_sanitation_dumping_count": "sr_complaint_type = 'Sanitation Condition' AND sr_descriptor = '15 Street Cond/Dump-Out/Drop-Off'",
    "sr_rodent_count": "sr_complaint_type = 'Rodent'",
    "sr_residential_disposal_count": "sr_complaint_type = 'Residential Disposal Complaint'",
    "sr_litter_basket_complaint_count": "sr_complaint_type = 'Litter Basket Complaint'",
    "sr_dumpster_complaint_count": "sr_complaint_type = 'Dumpster Complaint'",
    "sr_nearest_lot_count": "sr_bbl_source = 'nearest_lot'",
}
ROD_FILTERS = {
    "rod_initial_count": "rod_inspection_type = 'Initial'",
    "rod_initial_active_count": "rod_inspection_type = 'Initial' AND rod_rat_active",
    "rod_compliance_count": "rod_inspection_type = 'Compliance'",
    "rod_compliance_active_count": "rod_inspection_type = 'Compliance' AND rod_rat_active",
    "rod_treatment_count": "rod_inspection_type = 'Treatments'",
    "rod_other_count": "rod_inspection_type NOT IN ('Initial', 'Compliance', 'Treatments') OR rod_inspection_type IS NULL",
    "rod_nearest_lot_count": "rod_bbl_source = 'nearest_lot'",
}
PANEL_COLUMNS = [
    "bbl", "month", "month_of_year", "history_months", "sr_count", *SR_FILTERS,
    "rod_count", *list(ROD_FILTERS)[:-1], "rod_initial_active_rate", "rod_nearest_lot_count",
    "sr_core_count_prev_month", "sr_core_count_3m", "sr_core_count_12m",
    "rod_initial_count_12m", "rod_initial_active_count_12m", "rod_initial_active_rate_12m",
    *[name for h in (1, 2, 3) for name in
      (f"y_sr_count_next_{h}m", f"y_sr_core_count_next_{h}m", f"sr_label_observed_{h}m")],
    *[name for h in (1, 2, 3) for name in
      (f"y_rat_active_next_{h}m", f"rat_label_observed_{h}m")],
]


def parse_month(text):
    if not re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", text):
        raise ValueError(f"Expected YYYY-MM, got {text!r}")
    return date.fromisoformat(text + "-01")


def next_month(month):
    return date(month.year + month.month // 12, month.month % 12 + 1, 1)


def sql_path(path):
    return "'" + Path(path).as_posix().replace("'", "''") + "'"


def validate_inputs(con, clean, output):
    if not clean.is_dir():
        raise ValueError(f"Input directory does not exist: {clean}")
    if output.is_relative_to(clean) or clean.is_relative_to(output):
        raise ValueError("Output must be separate from the clean input directory")
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Output directory is not empty: {output}")
    required = {
        "pluto": {"bbl"},
        "sr311": {"bbl", "event_id", "event_date", "sr_complaint_type", "sr_descriptor",
                  "sr_core_type", "sr_bbl_source", "sr_same_day_repeat", "sr_referred_duplicate"},
        "rodent": {"bbl", "event_id", "event_date", "rod_inspection_type",
                   "rod_rat_active", "rod_bbl_source", "rod_key_repeat"},
    }
    for name, columns in required.items():
        path = clean / f"{name}.parquet"
        if not path.is_file():
            raise ValueError(f"Missing clean input: {path}")
        con.read_parquet(str(path)).create_view("input_" + name)
        schema = {r[0]: r[1] for r in con.execute(f"DESCRIBE input_{name}").fetchall()}
        missing = columns - schema.keys()
        if missing:
            raise ValueError(f"{name}: missing columns {sorted(missing)}")
        if schema["bbl"] != "VARCHAR":
            raise ValueError(f"{name}: bbl must be stored as a string")
        key = "bbl" if name == "pluto" else "event_id"
        count, distinct, present = con.execute(
            f"SELECT count(*), count(DISTINCT {key}), count({key}) FROM input_{name}"
        ).fetchone()
        if count != distinct or count != present or (name == "pluto" and count == 0):
            raise ValueError(f"{name}: {key} must be non-null and unique (PLUTO cannot be empty)")
        flags = {"pluto": (), "sr311": ("sr_core_type", "sr_same_day_repeat", "sr_referred_duplicate"),
                 "rodent": ("rod_rat_active", "rod_key_repeat")}[name]
        for flag in flags:
            if schema[flag] != "BOOLEAN" or con.execute(
                    f"SELECT count(*) FROM input_{name} WHERE {flag} IS NULL").fetchone()[0]:
                raise ValueError(f"{name}: {flag} must contain non-null booleans")


def aggregate_events(con, start, end, log):
    """Exclude unusable events only from the panel, preserving event-table rows."""
    totals = {}
    for dataset, source, prefix, filters in (
            ("311", "sr", "sr", SR_FILTERS),
            ("rodent", "rod", "rod", ROD_FILTERS)):
        con.execute(f"CREATE VIEW dated_{prefix} AS SELECT *, TRY_CAST(event_date AS TIMESTAMP) AS _date FROM {source}")
        floor = date(2009, 1, 1) if prefix == "rod" else start
        exclusions = [
            ("invalid_date", "_date IS NULL"),
            ("date_before_source_start", f"_date < DATE '{floor}'"),
            ("before_panel_period", f"_date < DATE '{start}'"),
            ("after_panel_period", f"_date >= DATE '{next_month(end)}'"),
            ("unmatched_bbl", "NOT EXISTS (SELECT 1 FROM input_pluto p WHERE p.bbl = e.bbl)"),
        ]
        remaining = con.execute(f"SELECT count(*) FROM dated_{prefix}").fetchone()[0]
        conditions = []
        for step, condition in exclusions:
            where = " AND ".join(conditions + [f"({condition})"])
            affected = con.execute(f"SELECT count(*) FROM dated_{prefix} e WHERE {where}").fetchone()[0]
            log(dataset, step, remaining, remaining - affected, affected, note=condition)
            remaining -= affected
            conditions.append(f"NOT ({condition})")
        where = " AND ".join(conditions)
        con.execute(f"CREATE VIEW valid_{prefix} AS SELECT *, date_trunc('month', _date)::DATE AS month FROM dated_{prefix} e WHERE {where}")
        counts = ", ".join(f"count(*) FILTER (WHERE {predicate})::BIGINT AS {name}"
                           for name, predicate in filters.items())
        con.execute(f"CREATE TABLE {prefix}_monthly AS SELECT bbl, month, count(*)::BIGINT AS {prefix}_count, {counts} FROM valid_{prefix} GROUP BY bbl, month ORDER BY bbl, month")
        groups = con.execute(f"SELECT count(*) FROM {prefix}_monthly").fetchone()[0]
        log(dataset, "aggregate_monthly", remaining, groups, metric="eligible_events", value=remaining,
            note="input unit=events; output unit=BBL-months", unit="events_to_bbl_months")
        totals[prefix] = remaining
    return totals


def panel_query(start, end):
    counts = {"sr": ["sr_count", *SR_FILTERS], "rod": ["rod_count", *ROD_FILTERS]}
    columns = ", ".join(f"coalesce({prefix}.{name}, 0)::BIGINT AS {name}"
                        for prefix, names in counts.items() for name in names)
    future = ", ".join(
        f"lead(sr_count, {h}) OVER w AS y_sr_count_next_{h}m, "
        f"lead(sr_core_count, {h}) OVER w AS y_sr_core_count_next_{h}m, "
        f"lead(sr_count, {h}) OVER w IS NOT NULL AS sr_label_observed_{h}m, "
        f"CASE WHEN lead(rod_initial_count, {h}) OVER w > 0 THEN "
        f"(lead(rod_initial_active_count, {h}) OVER w > 0)::TINYINT "
        f"END AS y_rat_active_next_{h}m, "
        f"coalesce(lead(rod_initial_count, {h}) OVER w > 0, FALSE) AS rat_label_observed_{h}m"
        for h in (1, 2, 3))
    return f"""
        WITH base AS (
            SELECT p.bbl, dates.month::DATE AS month,
                   month(dates.month)::SMALLINT AS month_of_year,
                   (date_diff('month', DATE '{start}', dates.month) + 1)::INTEGER AS history_months,
                   {columns}
            FROM batch_lots p
            CROSS JOIN generate_series(DATE '{start}', DATE '{end}', INTERVAL '1 month') dates(month)
            LEFT JOIN sr_monthly sr ON sr.bbl = p.bbl AND sr.month = dates.month
            LEFT JOIN rod_monthly rod ON rod.bbl = p.bbl AND rod.month = dates.month
        ), features AS (
            SELECT *, rod_initial_active_count::DOUBLE / nullif(rod_initial_count, 0) AS rod_initial_active_rate,
                   lag(sr_core_count) OVER w AS sr_core_count_prev_month,
                   CASE WHEN history_months >= 3 THEN
                       sum(sr_core_count) OVER (w ROWS BETWEEN 2 PRECEDING AND CURRENT ROW)::BIGINT
                   END AS sr_core_count_3m,
                   CASE WHEN history_months >= 12 THEN
                       sum(sr_core_count) OVER yr::BIGINT END AS sr_core_count_12m,
                   CASE WHEN history_months >= 12 THEN
                       sum(rod_initial_count) OVER yr::BIGINT END AS rod_initial_count_12m,
                   CASE WHEN history_months >= 12 THEN
                       sum(rod_initial_active_count) OVER yr::BIGINT END AS rod_initial_active_count_12m,
                   CASE WHEN history_months >= 12 THEN
                       sum(rod_initial_active_count) OVER yr::DOUBLE / nullif(sum(rod_initial_count) OVER yr, 0)
                   END AS rod_initial_active_rate_12m,
                   {future}
            FROM base
            WINDOW w AS (PARTITION BY bbl ORDER BY month),
                   yr AS (w ROWS BETWEEN 11 PRECEDING AND CURRENT ROW)
        )
        SELECT {', '.join(PANEL_COLUMNS)} FROM features ORDER BY bbl, month
    """


def write_panel(con, clean, output, start, end, batch_size, totals, log):
    # Each lot's entire history stays together, so year boundaries never truncate windows.
    lots = pq.read_table(clean / "pluto.parquet", columns=["bbl"])
    lots = lots.take(pc.sort_indices(lots, sort_keys=[("bbl", "ascending")]))
    folder = output / "monthly_panel"
    folder.mkdir()
    written = sr_total = rod_total = 0
    rat_observed = {h: 0 for h in (1, 2, 3)}
    writers = {}
    with ExitStack() as stack:
        for offset in range(0, len(lots), batch_size):
            con.register("batch_lots", lots.slice(offset, batch_size))
            reader = con.execute(panel_query(start, end)).to_arrow_reader(65_536)
            for batch in reader:
                for year in pc.unique(pc.year(batch.column("month"))).to_pylist():
                    part = batch.filter(pc.equal(pc.year(batch.column("month")), year))
                    if year not in writers:
                        writers[year] = stack.enter_context(pq.ParquetWriter(
                            folder / f"{year}.parquet", batch.schema, compression="zstd"))
                    writers[year].write_batch(part)
                written += len(batch)
                sr_total += pc.sum(batch.column("sr_count")).as_py()
                rod_total += pc.sum(batch.column("rod_count")).as_py()
                for h in (1, 2, 3):
                    rat_observed[h] += pc.sum(pc.cast(batch.column(f"rat_label_observed_{h}m"), "int64")).as_py()
            log("panel", "write_lot_batch", written, written, metric="lots_written",
                value=min(offset + batch_size, len(lots)), unit="bbl_months")
    months = (end.year - start.year) * 12 + end.month - start.month + 1
    if written != len(lots) * months or sr_total != totals["sr"] or rod_total != totals["rod"]:
        raise ValueError("Panel row/event totals do not reconcile")
    for path in sorted(folder.glob("*.parquet")):
        parquet = pq.ParquetFile(path)
        if parquet.schema_arrow.names != PANEL_COLUMNS:
            raise ValueError(f"Unexpected panel schema: {path}")
    log("panel", "output_rows", written, written, metric="rows", value=written, unit="bbl_months")
    log("panel", "reconcile_311", totals["sr"], sr_total, metric="sum_sr_count", value=sr_total)
    log("panel", "reconcile_rodent", totals["rod"], rod_total, metric="sum_rod_count", value=rod_total)
    for h in (1, 2, 3):
        observed = len(lots) * max(months - h, 0)
        log("panel", f"label_coverage_{h}m", written, written, metric="observed_sr_labels",
            value=observed, unit="bbl_months")
        log("panel", f"rat_label_coverage_{h}m", written, written, metric="observed_rat_labels",
            value=rat_observed[h], note="Complete target month with at least one retained Initial inspection",
            unit="bbl_months")


def build(clean_dir, output_dir, start_month, end_month, *, batch_size=10_000, memory_limit="2GB"):
    clean, output = (Path(p).resolve() for p in (clean_dir, output_dir))
    start, end = parse_month(start_month), parse_month(end_month)
    if end < start:
        raise ValueError("end-month must not be earlier than start-month")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    with tempfile.TemporaryDirectory(prefix="ai4c-build-") as scratch, duckdb.connect(
            config={"memory_limit": memory_limit, "threads": 2, "temp_directory": scratch}) as con:
        validate_inputs(con, clean, output)
        output.mkdir(parents=True, exist_ok=True)
        with (output / "build_log.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=LOG_COLUMNS)
            writer.writeheader()

            def log(dataset, step, before, after, affected=0, metric="", value="", note="", unit="events"):
                writer.writerow(dict(zip(LOG_COLUMNS, [dataset, step, unit, before, after,
                                                        affected, metric, value, note])))
                stream.flush()
                print(f"[{dataset}] {step}: {before} -> {after}; {metric}={value}", flush=True)

            log("panel", "analysis_period", 0, 0, note=f"{start:%Y-%m} through {end:%Y-%m}; clean={clean}", unit="months")
            n = con.execute("SELECT count(*) FROM input_sr311").fetchone()[0]
            con.execute(f"CREATE VIEW retained_sr AS SELECT * FROM input_sr311 WHERE {KEEP_SR}")
            retained = con.execute("SELECT count(*) FROM retained_sr").fetchone()[0]
            log("311", "drop_dirty_nontrash", n, retained, n - retained)
            source = "retained_sr"
            for step, flag in (("drop_same_day_repeat", "sr_same_day_repeat"),
                               ("drop_referred_duplicate", "sr_referred_duplicate")):
                view = step + "_sr"
                con.execute(f"CREATE VIEW {view} AS SELECT * FROM {source} WHERE NOT {flag}")
                remaining = con.execute(f"SELECT count(*) FROM {view}").fetchone()[0]
                log("311", step, retained, remaining, retained - remaining,
                    note=f"Drop {flag}=TRUE among rows remaining after prior filters")
                retained, source = remaining, view
            changed = con.execute(f"SELECT count(*) FROM {source} WHERE NOT sr_core_type AND ({NEW_CORE})").fetchone()[0]
            con.execute(f"CREATE VIEW sr AS SELECT * REPLACE (CASE WHEN {NEW_CORE} THEN TRUE ELSE sr_core_type END AS sr_core_type) FROM {source}")
            core = con.execute("SELECT count(*) FROM sr WHERE sr_core_type").fetchone()[0]
            log("311", "update_core", retained, retained, changed, "core_rows", core)
            log("311", "noncore_rows", retained, retained, metric="noncore_rows", value=retained - core)
            con.execute(f"COPY sr TO {sql_path(output / 'sr311.parquet')} (FORMAT PARQUET, COMPRESSION ZSTD)")
            con.execute("CREATE VIEW rod AS SELECT * FROM input_rodent WHERE NOT rod_key_repeat")
            n = con.execute("SELECT count(*) FROM input_rodent").fetchone()[0]
            retained = con.execute("SELECT count(*) FROM rod").fetchone()[0]
            log("rodent", "drop_key_repeat", n, retained, n - retained, note="Drop rod_key_repeat=TRUE")
            con.execute(f"COPY rod TO {sql_path(output / 'rodent.parquet')} (FORMAT PARQUET, COMPRESSION ZSTD)")
            shutil.copy2(clean / "pluto.parquet", output / "pluto.parquet")
            rows = pq.ParquetFile(output / "pluto.parquet").metadata.num_rows
            log("pluto", "preserve_clean_table", rows, rows, note="All clean input rows retained", unit="lots")
            totals = aggregate_events(con, start, end, log)
            write_panel(con, clean, output, start, end, batch_size, totals, log)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--start-month", required=True, help="First confirmed complete month, YYYY-MM")
    parser.add_argument("--end-month", required=True, help="Last confirmed complete month, YYYY-MM")
    args = parser.parse_args()
    try:
        build(args.clean_dir, args.output_dir, args.start_month, args.end_month)
    except (ValueError, OSError, duckdb.Error) as exc:
        parser.exit(2, f"build failed: {exc}\n")


if __name__ == "__main__":
    main()

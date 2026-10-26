"""Second-stage event and monthly-panel build pipeline."""

import csv
import shutil
import tempfile
from pathlib import Path

import duckdb
import pyarrow.parquet as pq

from app.builders.common import parse_month, validate_inputs
from app.builders.constants import LOG_COLUMNS
from app.builders.events import aggregate_events, filter_events
from app.builders.panel import write_panel


def build(
    input_dir,
    output_dir,
    start_month,
    end_month,
    *,
    batch_size=10_000,
    memory_limit="2GB",
):
    """Build filtered event tables and the monthly modeling panel."""
    input_dir = Path(input_dir).resolve()
    output_dir = Path(output_dir).resolve()
    start = parse_month(start_month)
    end = parse_month(end_month)

    if end < start:
        raise ValueError("end-month must not be earlier than start-month")

    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    with tempfile.TemporaryDirectory(prefix="ai4c-build-") as scratch:
        connection_config = {
            "memory_limit": memory_limit,
            "threads": 2,
            "temp_directory": scratch,
        }

        with duckdb.connect(config=connection_config) as connection:
            validate_inputs(connection, input_dir, output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            log_path = output_dir / "build_log.csv"

            with log_path.open(
                "w",
                encoding="utf-8-sig",
                newline="",
            ) as stream:
                writer = csv.DictWriter(stream, fieldnames=LOG_COLUMNS)
                writer.writeheader()

                def log(
                    dataset,
                    step,
                    before,
                    after,
                    affected=0,
                    metric="",
                    value="",
                    note="",
                    unit="events",
                ):
                    writer.writerow(
                        {
                            "dataset": dataset,
                            "step": step,
                            "unit": unit,
                            "input_rows": before,
                            "output_rows": after,
                            "affected_rows": affected,
                            "metric": metric,
                            "value": value,
                            "note": note,
                        }
                    )
                    stream.flush()

                    print(
                        f"[{dataset}] {step}: {before} -> {after}; "
                        f"{metric}={value}",
                        flush=True,
                    )

                log(
                    "panel",
                    "analysis_period",
                    0,
                    0,
                    note=(
                        f"{start:%Y-%m} through {end:%Y-%m}; "
                        f"input={input_dir}"
                    ),
                    unit="months",
                )
                filter_events(connection, output_dir, log)
                shutil.copy2(
                    input_dir / "pluto.parquet",
                    output_dir / "pluto.parquet",
                )
                pluto_rows = pq.ParquetFile(
                    output_dir / "pluto.parquet"
                ).metadata.num_rows
                log(
                    "pluto",
                    "preserve_clean_table",
                    pluto_rows,
                    pluto_rows,
                    note="All clean input rows retained",
                    unit="lots",
                )
                totals = aggregate_events(connection, start, end, log)
                write_panel(
                    connection,
                    input_dir,
                    output_dir,
                    start,
                    end,
                    batch_size,
                    totals,
                    log,
                )

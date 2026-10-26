"""Shared validation and date helpers for the dataset builder."""

import re
from datetime import date
from pathlib import Path


def parse_month(text):

    if not re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", text):
        raise ValueError(f"Expected YYYY-MM, got {text!r}")

    return date.fromisoformat(text + "-01")


def next_month(month):

    return date(month.year + month.month // 12, month.month % 12 + 1, 1)


def sql_path(path):

    return "'" + Path(path).as_posix().replace("'", "''") + "'"


def validate_inputs(connection, input_dir, output_dir):
    """Validate transformed tables before creating any output."""

    if not input_dir.is_dir():
        raise ValueError(f"Input directory does not exist: {input_dir}")

    if output_dir.is_relative_to(input_dir) or input_dir.is_relative_to(output_dir):
        raise ValueError("Output must be separate from the input directory")

    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(f"Output directory is not empty: {output_dir}")

    required_columns = {
        "pluto": {"bbl"},
        "sr311": {
            "bbl",
            "event_id",
            "event_date",
            "sr_complaint_type",
            "sr_descriptor",
            "sr_core_type",
            "sr_bbl_source",
            "sr_same_day_repeat",
            "sr_referred_duplicate",
        },
        "rodent": {
            "bbl",
            "event_id",
            "event_date",
            "rod_inspection_type",
            "rod_rat_active",
            "rod_bbl_source",
            "rod_key_repeat",
        },
    }

    for name, columns in required_columns.items():
        path = input_dir / f"{name}.parquet"

        if not path.is_file():
            raise ValueError(f"Missing transformed input: {path}")

        connection.read_parquet(str(path)).create_view("input_" + name)
        schema = {
            row[0]: row[1]
            for row in connection.execute(f"DESCRIBE input_{name}").fetchall()
        }
        missing = columns - schema.keys()

        if missing:
            raise ValueError(f"{name}: missing columns {sorted(missing)}")

        if schema["bbl"] != "VARCHAR":
            raise ValueError(f"{name}: bbl must be stored as a string")

        key = "bbl" if name == "pluto" else "event_id"
        count, distinct, present = connection.execute(
            f"SELECT count(*), count(DISTINCT {key}), count({key}) "
            f"FROM input_{name}"
        ).fetchone()

        if count != distinct or count != present or (name == "pluto" and count == 0):
            raise ValueError(
                f"{name}: {key} must be non-null and unique "
                "(PLUTO cannot be empty)"
            )

        boolean_columns = {
            "pluto": (),
            "sr311": (
                "sr_core_type",
                "sr_same_day_repeat",
                "sr_referred_duplicate",
            ),
            "rodent": ("rod_rat_active", "rod_key_repeat"),
        }[name]

        for column in boolean_columns:
            null_count = connection.execute(
                f"SELECT count(*) FROM input_{name} WHERE {column} IS NULL"
            ).fetchone()[0]

            if schema[column] != "BOOLEAN" or null_count:
                raise ValueError(
                    f"{name}: {column} must contain non-null booleans"
                )

import contextlib
import csv
import hashlib
import io
import tempfile
import unittest
from datetime import datetime
from itertools import pairwise
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

import build


class BuildTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.clean = self.root / "clean"
        self.output = self.root / "final"
        self.clean.mkdir()
        self.a, self.b, self.c = "1000010001", "1000010002", "1000010003"
        pluto = pa.table(
            {
                "bbl": [self.a, self.b, self.c],
                "pluto_version": ["test"] * 3,
            }
        )
        pq.write_table(pluto, self.clean / "pluto.parquet")

        def sr(key, kind, descriptor, core, month=1, year=2024, bbl=None, date=True):
            return {
                "source": "311",
                "event_id": "311-" + key,
                "sr_unique_key": key,
                "bbl": bbl or self.a,
                "event_date": datetime(year, month, 10) if date else None,
                "sr_complaint_type": kind,
                "sr_descriptor": descriptor,
                "sr_core_type": core,
                "sr_bbl_source": "reported",
                "sr_same_day_repeat": key == "repeat",
                "sr_referred_duplicate": key == "repeat",
            }

        self.sr = [
            sr("trash", "Dirty Condition", "Trash", True),
            sr("dog", "Dirty Condition", "Dog Waste", True),
            sr("null_descriptor", "Dirty Condition", None, True),
            sr("mouse", "Rodent", "Mouse Sighting", True),
            sr("bite", "Rodent", "Rodent Bite - PCS Only", True),
            sr("plural", "Dirty Conditions", "E15 Illegal Postering", False),
            sr(
                "old_collection",
                "Missed Collection (All Materials)",
                "1R Missed Recycling-All Materials",
                False,
            ),
            sr(
                "sanitation",
                "Sanitation Condition",
                "15 Street Cond/Dump-Out/Drop-Off",
                False,
            ),
            sr("weeds", "Sanitation Condition", "22 Weeds", False),
            sr("commercial", "Commercial Disposal Complaint", "Waste Disposal", False),
            sr("repeat", "Missed Collection", "Trash", True),
            sr(
                "unmatched",
                "Rodent",
                "Rat Sighting",
                True,
                month=2,
                bbl="9999999999",
            ),
            sr("no_date", "Rodent", "Rat Sighting", True, date=False),
        ]
        for month, number in ((2, 1), (3, 2), (4, 3), (12, 2)):
            events = (
                sr(
                    f"m{month}-{i}",
                    "Illegal Dumping",
                    "Removal Request",
                    True,
                    month=month,
                )
                for i in range(number)
            )
            self.sr.extend(events)
        new_year_events = (
            sr(
                f"newyear-{i}",
                "Illegal Dumping",
                "Removal Request",
                True,
                month=1,
                year=2025,
            )
            for i in range(4)
        )
        self.sr.extend(new_year_events)
        self.sr[0]["sr_bbl_source"] = "nearest_lot"
        pq.write_table(pa.Table.from_pylist(self.sr), self.clean / "sr311.parquet")
        self.rod = []
        inspections = [
            (datetime(2024, 1, 1), "Initial", False),
            (datetime(2024, 1, 2), "Compliance", True),
            (datetime(2024, 2, 1), "Initial", True),
            (datetime(2024, 2, 2), "Treatments", False),
            (datetime(2024, 3, 1), "Initial", False),
            (datetime(1918, 1, 1), "Initial", True),
            (datetime(2045, 1, 1), "Initial", True),
            (None, "Initial", True),
        ]

        for i, (date, kind, active) in enumerate(inspections):
            self.rod.append(
                {
                    "source": "rodent",
                    "event_id": f"rod-{i}",
                    "bbl": self.a,
                    "event_date": date,
                    "rod_inspection_type": kind,
                    "rod_rat_active": active,
                    "rod_bbl_source": "nearest_lot",
                    "rod_key_repeat": False,
                }
            )
        pq.write_table(pa.Table.from_pylist(self.rod), self.clean / "rodent.parquet")

    def run_build(self):
        with contextlib.redirect_stdout(io.StringIO()):
            build.build(self.clean, self.output, "2024-01", "2025-03", batch_size=2)
        return [
            row
            for path in sorted((self.output / "monthly_panel").glob("*.parquet"))
            for row in pq.read_table(path).to_pylist()
        ]

    def test_requested_filters_preserve_other_flags_and_input_files(self):
        hashes = {
            path: hashlib.sha256(path.read_bytes()).digest()
            for path in self.clean.glob("*.parquet")
        }
        self.run_build()
        events = pq.read_table(self.output / "sr311.parquet").to_pylist()
        rows = {row["sr_unique_key"]: row for row in events}
        self.assertNotIn("dog", rows)
        self.assertNotIn("null_descriptor", rows)
        self.assertNotIn("repeat", rows)
        for key in ("mouse", "bite", "unmatched", "no_date"):
            self.assertIn(key, rows)
        for key in ("plural", "old_collection", "sanitation"):
            self.assertTrue(rows[key]["sr_core_type"])
        for key in ("weeds", "commercial"):
            self.assertFalse(rows[key]["sr_core_type"])
        no_duplicates = all(
            not row["sr_same_day_repeat"] and not row["sr_referred_duplicate"]
            for row in rows.values()
        )
        self.assertTrue(no_duplicates)
        for path, digest in hashes.items():
            self.assertEqual(hashlib.sha256(path.read_bytes()).digest(), digest)
        rodent_rows = len(pq.read_table(self.output / "rodent.parquet"))
        self.assertEqual(rodent_rows, len(self.rod))

    def test_monthly_grid_zero_months_and_no_many_to_many_multiplication(self):
        rows = self.run_build()
        self.assertEqual(len(rows), 3 * 15)
        self.assertEqual(len({(r["bbl"], r["month"]) for r in rows}), 45)
        jan = next(
            row
            for row in rows
            if row["bbl"] == self.a and str(row["month"]) == "2024-01-01"
        )
        self.assertEqual(
            (jan["sr_count"], jan["sr_core_count"], jan["sr_noncore_count"]),
            (8, 6, 2),
        )
        self.assertEqual(
            (
                jan["rod_count"],
                jan["rod_initial_count"],
                jan["rod_compliance_count"],
            ),
            (2, 1, 1),
        )
        self.assertEqual(jan["sr_nearest_lot_count"], 1)
        self.assertEqual(jan["history_months"], 1)
        self.assertIsNone(jan["sr_core_count_3m"])
        empty = next(r for r in rows if r["bbl"] == self.c)
        self.assertEqual(empty["sr_count"], 0)
        self.assertEqual(empty["rod_count"], 0)
        self.assertIsNone(empty["rod_initial_active_rate"])
        self.assertEqual(empty["y_sr_count_next_1m"], 0)
        self.assertTrue(empty["sr_label_observed_1m"])
        for horizon in (1, 2, 3):
            self.assertIsNone(empty[f"y_rat_active_next_{horizon}m"])
            self.assertFalse(empty[f"rat_label_observed_{horizon}m"])
        self.assertEqual(len(jan), 47)

    def test_three_targets_are_individual_months_and_masks_are_independent(self):
        rows = {str(r["month"]): r for r in self.run_build() if r["bbl"] == self.a}
        jan = rows["2024-01-01"]
        self.assertEqual(
            [jan[f"y_sr_count_next_{horizon}m"] for horizon in (1, 2, 3)],
            [1, 2, 3],
        )
        self.assertEqual(
            [jan[f"y_rat_active_next_{horizon}m"] for horizon in (1, 2, 3)],
            [1, 0, None],
        )
        self.assertEqual(rows["2024-02-01"]["y_rat_active_next_1m"], 0)
        self.assertIsNone(rows["2024-03-01"]["y_rat_active_next_1m"])
        self.assertEqual(rows["2024-12-01"]["y_sr_count_next_1m"], 4)
        jan2025 = rows["2025-01-01"]
        self.assertEqual(
            [jan2025[f"sr_label_observed_{horizon}m"] for horizon in (1, 2, 3)],
            [True, True, False],
        )
        self.assertIsNone(jan2025["y_sr_count_next_3m"])
        for horizon in (1, 2, 3):
            self.assertFalse(rows["2025-03-01"][f"sr_label_observed_{horizon}m"])
            self.assertIsNone(rows["2025-03-01"][f"y_sr_core_count_next_{horizon}m"])

    def test_rolling_features_use_only_past_and_work_across_year_files(self):
        rows = {str(r["month"]): r for r in self.run_build() if r["bbl"] == self.a}
        dec = rows["2024-12-01"]
        self.assertEqual(dec["sr_core_count_12m"], 14)
        self.assertAlmostEqual(dec["rod_initial_active_rate_12m"], 1 / 3)
        jan = rows["2025-01-01"]
        self.assertEqual(jan["sr_core_count_prev_month"], 2)
        self.assertEqual(jan["sr_core_count_3m"], 6)
        self.assertEqual(jan["sr_core_count_12m"], 12)
        self.assertAlmostEqual(jan["rod_initial_active_rate_12m"], 1 / 2)

    def test_rat_targets_are_independent_single_months_across_year_boundaries(self):
        future_inspections = [
            (datetime(2024, 12, 1), "Initial", False),
            (datetime(2025, 1, 1), "Initial", True),
            (datetime(2025, 1, 2), "Initial", False),
            (datetime(2025, 2, 1), "Compliance", True),
            (datetime(2025, 3, 1), "Initial", False),
        ]

        for i, (date, kind, active) in enumerate(future_inspections):
            self.rod.append(
                dict(
                    self.rod[0],
                    event_id=f"rod-future-{i}",
                    event_date=date,
                    rod_inspection_type=kind,
                    rod_rat_active=active,
                )
            )
        pq.write_table(pa.Table.from_pylist(self.rod), self.clean / "rodent.parquet")
        rows = {str(r["month"]): r for r in self.run_build() if r["bbl"] == self.a}
        for month, targets, observed in (
            ("2024-11-01", [0, 1, None], [True, True, False]),
            ("2024-12-01", [1, None, 0], [True, False, True]),
            ("2025-01-01", [None, 0, None], [False, True, False]),
            ("2025-02-01", [0, None, None], [True, False, False]),
            ("2025-03-01", [None, None, None], [False, False, False]),
        ):
            row = rows[month]
            self.assertEqual(
                [row[f"y_rat_active_next_{h}m"] for h in (1, 2, 3)],
                targets,
            )
            self.assertEqual(
                [row[f"rat_label_observed_{h}m"] for h in (1, 2, 3)],
                observed,
            )
        for path in (self.output / "monthly_panel").glob("*.parquet"):
            schema = pq.read_schema(path)
            self.assertEqual(schema.names, build.PANEL_COLUMNS)
            self.assertNotIn("y_rat_active_next_month", schema.names)
            self.assertNotIn("rat_label_observed", schema.names)
            for horizon in (1, 2, 3):
                rat_target = schema.field(f"y_rat_active_next_{horizon}m")
                rat_observed = schema.field(f"rat_label_observed_{horizon}m")
                self.assertEqual(rat_target.type, pa.int8())
                self.assertEqual(rat_observed.type, pa.bool_())

    def test_single_month_panel_has_no_future_targets(self):
        with contextlib.redirect_stdout(io.StringIO()):
            build.build(self.clean, self.output, "2024-01", "2024-01", batch_size=2)
        rows = pq.read_table(self.output / "monthly_panel/2024.parquet").to_pylist()
        self.assertEqual(len(rows), 3)
        for row in rows:
            for horizon in (1, 2, 3):
                self.assertIsNone(row[f"y_sr_count_next_{horizon}m"])
                self.assertFalse(row[f"sr_label_observed_{horizon}m"])
                self.assertIsNone(row[f"y_rat_active_next_{horizon}m"])
                self.assertFalse(row[f"rat_label_observed_{horizon}m"])

    def test_log_reconciles_filter_and_core_changes(self):
        self.run_build()
        log_path = self.output / "build_log.csv"
        with log_path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        metrics = {(r["dataset"], r["step"]): r for r in rows}
        self.assertEqual(
            int(metrics[("311", "drop_dirty_nontrash")]["affected_rows"]),
            2,
        )
        self.assertEqual(
            int(metrics[("311", "drop_same_day_repeat")]["affected_rows"]),
            1,
        )
        self.assertEqual(
            int(metrics[("311", "drop_referred_duplicate")]["affected_rows"]),
            0,
        )
        self.assertEqual(
            int(metrics[("rodent", "drop_key_repeat")]["affected_rows"]),
            0,
        )
        self.assertEqual(int(metrics[("311", "update_core")]["affected_rows"]), 3)
        self.assertEqual(int(metrics[("panel", "output_rows")]["value"]), 45)
        self.assertEqual(
            int(metrics[("rodent", "invalid_date")]["affected_rows"]),
            1,
        )
        self.assertEqual(
            int(metrics[("rodent", "date_before_source_start")]["affected_rows"]),
            1,
        )
        self.assertEqual(
            int(metrics[("rodent", "after_panel_period")]["affected_rows"]),
            1,
        )
        self.assertEqual(int(metrics[("311", "unmatched_bbl")]["affected_rows"]), 1)
        self.assertEqual(metrics[("pluto", "preserve_clean_table")]["unit"], "lots")
        for horizon, expected in ((1, 2), (2, 1), (3, 0)):
            metric = metrics[("panel", f"rat_label_coverage_{horizon}m")]
            self.assertEqual(metric["metric"], "observed_rat_labels")
            self.assertEqual(int(metric["value"]), expected)

    def test_duplicate_filters_update_events_targets_and_mutually_exclusive_logs(self):
        duplicate_events = (
            ("same-only", True, False),
            ("referred-only", False, True),
            ("both", True, True),
        )

        for key, same_day, referred in duplicate_events:
            event = dict(
                self.sr[3],
                event_id="311-" + key,
                sr_unique_key=key,
                event_date=datetime(2024, 2, 10),
                sr_same_day_repeat=same_day,
                sr_referred_duplicate=referred,
            )
            self.sr.append(event)

        dirty_repeat = dict(
            self.sr[1],
            event_id="311-dirty-repeat",
            sr_unique_key="dirty-repeat",
            sr_same_day_repeat=True,
            sr_referred_duplicate=True,
        )
        self.sr.append(dirty_repeat)
        self.rod[2]["rod_key_repeat"] = True
        self.rod[4]["rod_key_repeat"] = True
        self.rod.append(
            dict(
                self.rod[0],
                event_id="rod-extra-negative",
                event_date=datetime(2024, 2, 3),
            )
        )
        pq.write_table(pa.Table.from_pylist(self.sr), self.clean / "sr311.parquet")
        pq.write_table(pa.Table.from_pylist(self.rod), self.clean / "rodent.parquet")
        rows = {str(r["month"]): r for r in self.run_build() if r["bbl"] == self.a}
        events = pq.read_table(self.output / "sr311.parquet").to_pylist()
        no_request_duplicates = all(
            not row["sr_same_day_repeat"] and not row["sr_referred_duplicate"]
            for row in events
        )
        rodent_events = pq.read_table(self.output / "rodent.parquet").to_pylist()
        no_rodent_duplicates = all(not row["rod_key_repeat"] for row in rodent_events)
        self.assertTrue(no_request_duplicates)
        self.assertTrue(no_rodent_duplicates)
        self.assertEqual(rows["2024-02-01"]["sr_count"], 1)
        self.assertEqual(rows["2024-01-01"]["y_sr_count_next_1m"], 1)
        self.assertEqual(rows["2024-02-01"]["rod_initial_active_count"], 0)
        self.assertEqual(rows["2024-01-01"]["y_rat_active_next_1m"], 0)
        self.assertIsNone(rows["2024-01-01"]["y_rat_active_next_2m"])
        self.assertFalse(rows["2024-01-01"]["rat_label_observed_2m"])
        self.assertIsNone(rows["2024-02-01"]["y_rat_active_next_1m"])
        self.assertFalse(rows["2024-02-01"]["rat_label_observed_1m"])
        self.assertEqual(rows["2024-03-01"]["rod_initial_count"], 0)
        log_path = self.output / "build_log.csv"
        with log_path.open(encoding="utf-8-sig", newline="") as stream:
            metrics = {(r["dataset"], r["step"]): r for r in csv.DictReader(stream)}
        step_names = (
            "drop_dirty_nontrash",
            "drop_same_day_repeat",
            "drop_referred_duplicate",
        )
        steps = [metrics[("311", name)] for name in step_names]
        self.assertEqual([int(r["affected_rows"]) for r in steps], [3, 3, 1])
        self.assertEqual(int(steps[0]["input_rows"]) - int(steps[-1]["output_rows"]), 7)
        for before, after in pairwise(steps):
            self.assertEqual(before["output_rows"], after["input_rows"])
        rod = metrics[("rodent", "drop_key_repeat")]
        self.assertEqual(int(rod["affected_rows"]), 2)
        self.assertEqual(int(rod["output_rows"]), len(self.rod) - 2)

    def test_output_values_are_independent_of_lot_batch_size(self):
        expected = self.run_build()
        alternate = self.root / "alternate"
        with contextlib.redirect_stdout(io.StringIO()):
            build.build(self.clean, alternate, "2024-01", "2025-03", batch_size=1)
        actual = [
            row
            for path in sorted((alternate / "monthly_panel").glob("*.parquet"))
            for row in pq.read_table(path).to_pylist()
        ]
        self.assertEqual(actual, expected)

    def test_duplicate_event_id_and_missing_core_flag_are_rejected(self):
        path = self.clean / "sr311.parquet"
        pq.write_table(pa.Table.from_pylist(self.sr + [self.sr[0]]), path)
        with self.assertRaisesRegex(ValueError, "event_id"):
            self.run_build()
        rows = [
            dict(row, sr_core_type=None) if index == 0 else row
            for index, row in enumerate(self.sr)
        ]
        pq.write_table(pa.Table.from_pylist(rows), path)
        with self.assertRaisesRegex(ValueError, "sr_core_type"):
            self.run_build()
        self.assertFalse(self.output.exists())

    def test_duplicate_flags_must_exist_and_contain_non_null_booleans(self):
        datasets = (
            ("sr311", self.sr, ("sr_same_day_repeat", "sr_referred_duplicate")),
            ("rodent", self.rod, ("rod_key_repeat",)),
        )

        for dataset, rows, flags in datasets:
            path = self.clean / f"{dataset}.parquet"
            for flag in flags:
                for invalid in ("missing", "null", "string"):
                    with self.subTest(dataset=dataset, flag=flag, invalid=invalid):
                        changed = [dict(r) for r in rows]
                        if invalid == "missing":
                            for row in changed:
                                row.pop(flag)
                        elif invalid == "null":
                            changed[0][flag] = None
                        else:
                            for row in changed:
                                row[flag] = str(row[flag])
                        pq.write_table(pa.Table.from_pylist(changed), path)
                        with self.assertRaisesRegex(ValueError, flag):
                            self.run_build()
                        self.assertFalse(self.output.exists())
                pq.write_table(pa.Table.from_pylist(rows), path)

    def test_end_before_start_is_rejected_before_writing_output(self):
        with self.assertRaisesRegex(ValueError, "end-month.*start-month"):
            build.build(self.clean, self.output, "2024-02", "2024-01")
        self.assertFalse(self.output.exists())

    def test_explicit_start_includes_months_before_first_event(self):
        with contextlib.redirect_stdout(io.StringIO()):
            build.build(self.clean, self.output, "2023-11", "2025-03", batch_size=2)
        rows = pq.read_table(self.output / "monthly_panel" / "2023.parquet").to_pylist()
        self.assertEqual(len(rows), 3 * 2)
        self.assertTrue(all(r["sr_count"] == 0 and r["rod_count"] == 0 for r in rows))
        nov = next(
            row
            for row in rows
            if row["bbl"] == self.a and str(row["month"]) == "2023-11-01"
        )
        self.assertEqual(nov["history_months"], 1)
        self.assertEqual(nov["y_sr_count_next_1m"], 0)
        self.assertEqual(nov["y_sr_count_next_2m"], 8)

    def test_input_and_nonempty_output_are_protected(self):
        with self.assertRaises(ValueError):
            build.build(self.clean, self.clean, "2024-01", "2025-03")
        self.output.mkdir()
        sentinel = self.output / "keep.txt"
        sentinel.write_text("keep")
        with self.assertRaises(ValueError):
            self.run_build()
        self.assertEqual(sentinel.read_text(), "keep")


if __name__ == "__main__":
    unittest.main()

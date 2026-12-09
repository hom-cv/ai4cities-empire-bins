import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.transformers.tonnage import OUTPUT_COLUMNS, clean_tonnage, parse_tonnage_month


def raw(rows):
    columns = ["month", "borough", "communitydistrict", "refusetonscollected",
               "papertonscollected", "mgptonscollected", "borough_id",
               "resorganicstons", "schoolorganictons"]
    return pd.DataFrame(rows, columns=columns).astype("string")


class TonnageTests(unittest.TestCase):
    def test_month_formats(self):
        parsed = parse_tonnage_month(pd.Series(["2024 / 07", "2024-7", "2024/12", "bad", None]))
        self.assertEqual(parsed.iloc[0], pd.Timestamp("2024-07-01"))
        self.assertEqual(parsed.iloc[1], pd.Timestamp("2024-07-01"))
        self.assertEqual(parsed.iloc[2], pd.Timestamp("2024-12-01"))
        self.assertTrue(parsed.iloc[3:].isna().all())

    def test_pluto_district_keys_aggregation_and_invalid_rows(self):
        clean = clean_tonnage(raw([
            ["2024 / 01", "Manhattan", "01", "100", "10", "5", "1", "2", None],
            ["2024 / 01", "Manhattan", "1", "50", "0", "0", "1", None, None],   # same CD-month: summed
            ["2024 / 01", "Brooklyn", "12", "300", "20", "8", "3", None, "1"],
            ["2024 / 02", "Staten Island", "03", "70", "7", "3", "5", None, None],
            ["2024 / 02", "Staten Island", "04", "1", "1", "1", "5", None, None],  # SI has 3 CDs
            ["2024 / 02", "Nowhere", "01", "1", "1", "1", None, None, None],
            ["not a month", "Bronx", "01", "1", "1", "1", "2", None, None],
        ]))
        self.assertEqual(list(clean.columns), OUTPUT_COLUMNS)
        self.assertEqual(clean.cd.tolist(), [101, 312, 503])
        self.assertFalse(clean.duplicated(["cd", "month"]).any())
        manhattan = clean.set_index("cd").loc[101]
        self.assertEqual(manhattan.dsny_refuse_tons, 150)
        self.assertEqual(manhattan.dsny_organics_tons, 2)
        self.assertEqual(clean.set_index("cd").loc[312, "dsny_organics_tons"], 1)
        self.assertTrue(np.isnan(clean.set_index("cd").loc[503, "dsny_organics_tons"]))
        self.assertTrue(clean.set_index("cd").dsny_leaves_tons.isna().all())

    def test_borough_name_wins_over_id_and_id_fills_missing_name(self):
        clean = clean_tonnage(raw([
            ["2024 / 01", "queens", "02", "1", "1", "1", "1", None, None],
            ["2024 / 01", None, "02", "1", "1", "1", "2", None, None],
        ]))
        self.assertEqual(sorted(clean.cd.tolist()), [202, 402])


if __name__ == "__main__":
    unittest.main()

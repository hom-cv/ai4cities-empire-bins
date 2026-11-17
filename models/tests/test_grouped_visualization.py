import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from models import visualize


class GroupedVisualizationTests(unittest.TestCase):
    def test_nearby_groups_use_coordinates_keep_remainder_and_ignore_missing_locations(self):
        lots = pd.DataFrame({
            "bbl": ["a", "b", "c", "d", "e", "missing"],
            "pluto_latitude": [40.70] * 5 + [np.nan],
            "pluto_longitude": [-74., -73.90, -73.9999, -73.8999, -73.80, np.nan]})
        groups = visualize.assign_nearby_groups(lots, 2)
        self.assertEqual(set(groups.index), set(lots.bbl) - {"missing"})
        self.assertEqual(groups["a"], groups["c"])
        self.assertEqual(groups["b"], groups["d"])
        self.assertEqual(sorted(groups.value_counts()), [1, 2, 2])
        pd.testing.assert_series_equal(
            groups, visualize.assign_nearby_groups(lots.sample(frac=1, random_state=42), 2))

    def test_duplicate_coordinates_assign_every_lot_once(self):
        lots = pd.DataFrame({"bbl": list("abcdefg"), "pluto_latitude": 40.7,
                             "pluto_longitude": -74.})
        groups = visualize.assign_nearby_groups(lots, 3)
        self.assertEqual(sorted(groups.value_counts()), [1, 3, 3])
        self.assertEqual(groups.index.nunique(), 7)

    def test_group_totals_mask_predictions_with_unknown_truth_and_keep_zero_groups(self):
        evaluation = pd.DataFrame({"bbl": list("abcde"), "month": pd.Timestamp("2026-06-01")})
        for horizon in (1, 2, 3):
            evaluation[f"y_rat_active_next_{horizon}m"] = [1., np.nan, 0., 0., np.nan]
            evaluation[f"pred_rat_active_probability_next_{horizon}m"] = [.8, .9, .2, .1, .99]
        groups = pd.Series([0, 0, 1, 1, 2], index=list("abcde"), name="group")
        totals = visualize.aggregate_group_totals(evaluation, groups, "rodent")
        first = totals[totals.horizon == 1].set_index("group")
        self.assertAlmostEqual(first.loc[0, "expected"], .8)
        self.assertEqual(first.loc[0, "actual"], 1.)
        self.assertEqual(first.loc[0, "n_lots"], 2)
        self.assertEqual(first.loc[0, "n_observed"], 1)
        self.assertAlmostEqual(first.loc[0, "absolute_percentage_error_pct"], 20.)
        self.assertAlmostEqual(first.loc[1, "absolute_error"], .3)
        self.assertTrue(np.isnan(first.loc[1, "absolute_percentage_error_pct"]))
        self.assertTrue(first.loc[2, ["actual", "expected", "absolute_error"]].isna().all())

    def test_plots_and_csv_use_weighted_percentage_and_all_units_groups(self):
        units = [0., 1., 2., 4., 5., 9., 10., 19., 20., 49., 50., 99., 100., np.nan]
        lots = pd.DataFrame({"bbl": [str(i) for i in range(len(units))], "pluto_unitsres": units,
            "pluto_latitude": [40.7] * 13 + [np.nan],
            "pluto_longitude": [-74. + i * .001 for i in range(13)] + [np.nan]})
        evaluation = lots[["bbl"]].assign(month=pd.Timestamp("2026-06-01"))
        for horizon in (1, 2, 3):
            evaluation[f"y_sr_core_any_next_{horizon}m"] = [1.] + [0.] * 13
            evaluation[f"pred_sr_core_probability_next_{horizon}m"] = .2
            evaluation[f"y_rat_active_next_{horizon}m"] = [1., 0.] + [np.nan] * 12
            evaluation[f"pred_rat_active_probability_next_{horizon}m"] = .4
        with tempfile.TemporaryDirectory() as directory:
            paths = visualize.plot_grouped_evaluation(evaluation, lots, Path(directory))
            self.assertEqual({path.name for path in paths},
                             {"nearby_group_errors.png", "units_positive_rates.png"})
            for path in paths:
                self.assertGreater(path.stat().st_size, 1000)
            metrics = pd.read_csv(Path(directory) / "nearby_group_metrics.csv")
            self.assertEqual(len(metrics), 36)
            self.assertEqual(set(metrics.group_size), {100, 200, 500, 1000, 2000, 5000})
            complaint = metrics[(metrics.task == "complaint") & (metrics.horizon == 1)]
            np.testing.assert_allclose(complaint.mae, 1.6)
            np.testing.assert_allclose(complaint.absolute_error_pct, 160.)
            self.assertEqual(set(complaint.excluded_missing_coordinates), {1})
            totals = pd.read_csv(Path(directory) / "units_group_totals.csv")
            rows = totals[(totals.task == "complaint") & (totals.horizon == 1)]
            self.assertEqual(rows.n_lots.sum(), len(lots))
            self.assertEqual(rows.loc[rows.group == "2-4", "n_lots"].item(), 2)
            self.assertEqual(rows.loc[rows.group == "Unknown", "n_lots"].item(), 1)
            self.assertAlmostEqual(rows.expected.sum(), 2.8)
            self.assertAlmostEqual(rows.loc[rows.group == "2-4", "expected_rate"].item(), .2)
            self.assertEqual(rows.loc[rows.group == "0", "actual_rate"].item(), 1.)
            rat_rows = totals[(totals.task == "rodent") & (totals.horizon == 1)]
            self.assertTrue(rat_rows.loc[rat_rows.group == "2-4", ["actual_rate", "expected_rate"]].isna().all().all())

    def test_zero_positive_groups_contribute_to_percentage_and_unknown_labels_stay_unknown(self):
        lots = pd.DataFrame({"bbl": [f"{i:03}" for i in range(120)], "pluto_unitsres": 1,
                             "pluto_latitude": 40.7, "pluto_longitude": -74. + np.arange(120) * .0001})
        evaluation = lots[["bbl"]].assign(month=pd.Timestamp("2026-06-01"))
        for horizon in (1, 2, 3):
            evaluation[f"y_sr_core_any_next_{horizon}m"] = [1.] + [0.] * 119
            evaluation[f"pred_sr_core_probability_next_{horizon}m"] = .01
            evaluation[f"y_rat_active_next_{horizon}m"] = np.nan
            evaluation[f"pred_rat_active_probability_next_{horizon}m"] = .9
        with tempfile.TemporaryDirectory() as directory:
            visualize.plot_grouped_evaluation(evaluation, lots, Path(directory))
            metrics = pd.read_csv(Path(directory) / "nearby_group_metrics.csv")
            rows = metrics[(metrics.task == "complaint") & (metrics.group_size == 100)]
            np.testing.assert_allclose(rows.mae, .1, atol=1e-12)
            np.testing.assert_allclose(rows.absolute_error_pct, 20., atol=1e-12)
            self.assertTrue(metrics.loc[metrics.task == "rodent", "absolute_error_pct"].isna().all())

    def test_nearby_error_is_mean_of_each_group_absolute_count_error(self):
        lots = pd.DataFrame({"bbl": [f"{i:03}" for i in range(200)], "pluto_unitsres": 1,
                             "pluto_latitude": 40.7, "pluto_longitude": -74. + np.arange(200) * .0001})
        evaluation = lots[["bbl"]].assign(month=pd.Timestamp("2026-06-01"))
        for horizon in (1, 2, 3):
            evaluation[f"y_sr_core_any_next_{horizon}m"] = [1.] * 3 + [0.] * 197
            evaluation[f"pred_sr_core_probability_next_{horizon}m"] = .01
            evaluation[f"y_rat_active_next_{horizon}m"] = np.nan
            evaluation[f"pred_rat_active_probability_next_{horizon}m"] = .4
        with tempfile.TemporaryDirectory() as directory:
            visualize.plot_grouped_evaluation(evaluation, lots, Path(directory))
            metrics = pd.read_csv(Path(directory) / "nearby_group_metrics.csv")
            rows = metrics[(metrics.task == "complaint") & (metrics.group_size == 100)]
            # Group errors are |1 - 3| = 2 and |1 - 0| = 1, so their mean is 1.5.
            np.testing.assert_allclose(rows.mae, 1.5)
            np.testing.assert_allclose(rows.absolute_error_pct, 100.)


if __name__ == "__main__":
    unittest.main()

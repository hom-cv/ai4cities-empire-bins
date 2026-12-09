import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from models import tonnage_model as tm


def synthetic(path, cds=(101, 102, 305), start="2016-01-01", end="2024-06-01", seed=0):
    rng = np.random.default_rng(seed)
    months = pd.date_range(start, end, freq="MS")
    cdays = tm.collection_days(months)
    rows = []
    for k, cd in enumerate(cds):
        for i, month in enumerate(months):
            level = (50 + 20 * k) * (1 + .1 * np.sin(2 * np.pi * month.month / 12)) * cdays[i]
            rows.append({"cd": cd, "month": month, "dsny_refuse_tons": level * np.exp(rng.normal(0, .02)),
                         "dsny_paper_tons": .1 * level, "dsny_mgp_tons": .08 * level})
    pd.DataFrame(rows).to_parquet(path, index=False)


class TonnageModelTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.path = self.root / "tonnage.parquet"
        synthetic(self.path)

    def test_collection_days_skip_sundays(self):
        days = tm.collection_days(pd.DatetimeIndex(["2026-11-01", "2026-02-01", "2024-02-01"]))
        np.testing.assert_array_equal(days, [25, 24, 25])

    def test_features_use_only_months_up_to_the_origin(self):
        series = tm.load_series(self.path, tm.DEFAULT_TARGETS)
        origin = pd.Timestamp("2022-06-01")
        changed = series.copy()
        changed.loc[changed.month > origin, "tons"] *= 5
        before = tm.build_samples(series, 2).query("origin == @origin")
        after = tm.build_samples(changed, 2).query("origin == @origin")
        features = [c for c in tm.FEATURES if c != "stream"] + ["seasonal_daily", "base"]
        pd.testing.assert_frame_equal(before[features].reset_index(drop=True),
                                      after[features].reset_index(drop=True))
        self.assertFalse(np.allclose(before.ratio, after.ratio))

    def test_targets_and_seasonal_naive_line_up(self):
        series = tm.load_series(self.path, ("dsny_paper_tons",))
        samples = tm.build_samples(series, 3)
        row = samples[(samples.cd == 102) & (samples.origin == pd.Timestamp("2023-01-01"))].iloc[0]
        tons = series.set_index(["cd", "month"]).tons
        april = pd.Timestamp("2023-04-01")
        self.assertEqual(row.target_month, april)
        cdays = tm.collection_days(pd.DatetimeIndex([april]))[0]
        self.assertAlmostEqual(row.ratio * row.base * cdays, tons[(102, april)], places=6)
        last_april = pd.Timestamp("2022-04-01")
        self.assertAlmostEqual(row.seasonal_daily,
                               tons[(102, last_april)] / tm.collection_days(pd.DatetimeIndex([last_april]))[0])

    def test_training_rows_never_include_unobserved_targets(self):
        samples = tm.build_samples(tm.load_series(self.path, tm.DEFAULT_TARGETS), 3)
        origin = pd.Timestamp("2023-01-01")
        train = tm.training_rows(samples, origin, exclude_covid=True)
        self.assertLessEqual(train.target_month.max(), origin)
        self.assertFalse(train.target_month.between("2020-03-01", "2020-12-01").any())
        self.assertTrue(tm.training_rows(samples, origin, exclude_covid=False)
                        .target_month.between("2020-03-01", "2020-12-01").any())

    def test_run_writes_backtest_metrics_and_forecasts(self):
        output = self.root / "out"
        metrics = tm.run(self.path, output, horizons=2, backtest_origins=3, start=None)
        for name in ("backtest_predictions.csv", "metrics.csv", "forecasts.csv", "backtest_citywide.png", "run.json"):
            self.assertTrue((output / name).exists(), name)
        backtest = pd.read_csv(output / "backtest_predictions.csv", parse_dates=["origin", "month"])
        self.assertEqual(set(backtest.origin.dt.strftime("%Y-%m")), {"2024-03", "2024-04", "2024-05"})
        self.assertTrue((backtest.month <= "2024-06-01").all())
        forecasts = pd.read_csv(output / "forecasts.csv", parse_dates=["month"])
        self.assertEqual(len(forecasts), 3 * 3 * 2)
        self.assertEqual(sorted(forecasts.month.dt.strftime("%Y-%m").unique()), ["2024-07", "2024-08"])
        self.assertTrue(((forecasts.lower_80 <= forecasts.forecast) & (forecasts.forecast <= forecasts.upper_80)).all())
        self.assertEqual(set(metrics.method), {"model", "seasonal_naive", "last_value"})
        overall = metrics.query("stream == 'all' and method == 'model'")
        self.assertTrue((overall.wape < .1).all())
        self.assertEqual(json.loads((output / "run.json").read_text())["districts"], 3)

    def test_bad_input_is_rejected(self):
        with self.assertRaises(ValueError):
            tm.load_series(self.path, ("dsny_nope_tons",))
        with self.assertRaises(ValueError):
            tm.run(self.path, self.root / "x", horizons=13)


if __name__ == "__main__":
    unittest.main()

import importlib
import json
import tempfile
import unittest
import weakref
from datetime import date
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import joblib

pipeline = importlib.import_module("models.main")
LOT_A, LOT_B, LOT_C = "1000010001", "2000010001", "3000010001"


class ComplaintDouble:
    """A mean baseline used only to test the unfinished model boundary."""

    def __init__(self, estimator=None):
        self.estimator = estimator

    def fit(self, X, y, *, X_val=None, y_val=None):
        self.feature_names_in_ = X.columns.to_numpy()
        self.values_ = np.nanmean(y, axis=0)
        self.threshold_ = .5
        self.validation_index_ = X_val.index.copy() if X_val is not None else None
        self.validation_targets_ = y_val.copy() if y_val is not None else None
        return self

    def predict(self, X):
        np.testing.assert_array_equal(X.columns, self.feature_names_in_)
        return (np.tile(self.values_, (len(X), 1)) >= self.threshold_).astype(int)

    def predict_proba(self, X):
        np.testing.assert_array_equal(X.columns, self.feature_names_in_)
        return [np.tile([1 - p, p], (len(X), 1)) for p in self.values_]


class RodentDouble(ComplaintDouble):
    """A class-prior baseline, not an implementation of the project model."""

    def predict(self, X):
        return (super().predict(X) >= .5).astype(int)

    def predict_proba(self, X):
        np.testing.assert_array_equal(X.columns, self.feature_names_in_)
        return [np.tile([1 - p, p], (len(X), 1)) for p in self.values_]


class MainTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "monthly_panel").mkdir()
        self.static = pipeline.DEFAULT_STATIC
        dates = pd.date_range("2024-01-01", "2025-09-01", freq="MS")
        rows = []
        for lot, offset in ((LOT_A, 0), (LOT_B, 100), (LOT_C, 200)):
            for i, month in enumerate(dates):
                if lot == LOT_B and month == pd.Timestamp("2024-06-01"):
                    continue
                row = {"bbl": lot, "month": month, "month_of_year": month.month,
                       "sr_count": i + offset + 3, "sr_core_count": i + offset,
                       "sr_noncore_count": 3, "sr_rodent_count": i % 2,
                       "rod_initial_count": np.nan if i == 4 else i % 3,
                       "rod_initial_active_count": int(i % 3 == 2),
                       "rod_compliance_count": (i + 1) % 3,
                       "rod_compliance_active_count": int(i % 3 == 0),
                       "rod_treatment_count": i % 2, "rod_other_count": i % 4,
                       "rod_nearest_lot_count": i % 2, "sr_core_count_12m": 9999}
                for h in (1, 2, 3):
                    covered = i + h < len(dates)
                    inspected = covered and (i + h) % 2 == 0
                    row[f"y_sr_core_count_next_{h}m"] = (i + h) % 4 if covered else np.nan
                    row[f"sr_label_observed_{h}m"] = covered
                    row[f"y_rat_active_next_{h}m"] = int((i + h) % 4 == 0) if inspected else np.nan
                    row[f"rat_label_observed_{h}m"] = inspected
                rows.append(row)
        panel = pd.DataFrame(rows)
        for year, group in panel.groupby(panel.month.dt.year):
            group.to_parquet(self.root / "monthly_panel" / f"{year}.parquet", index=False)
        pd.DataFrame({"bbl": [LOT_A, LOT_B, LOT_C], **{name: [10, 20, 30] for name in self.static}}).to_parquet(
            self.root / "pluto.parquet", index=False)

    def test_history_alignment_cutoff_and_missing_calendar_rows(self):
        window = (date(2024, 12, 1), date(2025, 3, 1), date(2025, 2, 1))
        X_core, core = pipeline.prepare_data(self.root, self.static, window, "complaint")
        X_rat, rat = pipeline.prepare_data(self.root, self.static, window, "rodent")
        self.assertEqual(X_core.shape, (4, 56))
        self.assertEqual(X_rat.shape, (4, 128))
        pd.testing.assert_index_equal(X_core.index, X_rat.index)
        self.assertEqual(X_core.index.names, ["bbl", "month"])
        self.assertEqual(X_core.columns[0], "month_of_year_lag_11m")
        self.assertEqual(X_rat.columns[0], "rod_initial_count_lag_11m")
        self.assertEqual(X_core.loc[(LOT_A, "2024-12-01"), "sr_core_count_lag_11m"], 0)
        self.assertEqual(X_core.loc[(LOT_A, "2024-12-01"), "sr_core_count_lag_0m"], 11)
        self.assertEqual(X_core.loc[(LOT_C, "2024-12-01"), "sr_core_count_lag_11m"], 200)
        self.assertTrue(np.isnan(X_rat.loc[(LOT_A, "2024-12-01"), "rod_initial_count_lag_7m"]))
        self.assertFalse(any("_12m_lag_" in name or name.startswith("rod_") for name in X_core.columns))
        self.assertFalse(any("_12m_lag_" in name or name.startswith("sr_noncore_") for name in X_rat.columns))
        np.testing.assert_allclose(core[0], [0, 1, np.nan], equal_nan=True)
        np.testing.assert_allclose(core[1], [np.nan, np.nan, np.nan], equal_nan=True)
        np.testing.assert_allclose(rat[0], [1, np.nan, np.nan], equal_nan=True)
        self.assertNotIn(LOT_B, X_core.index.get_level_values("bbl"))
        self.assertEqual(set(X_core.index.get_level_values("month")),
                         {pd.Timestamp("2024-12-01"), pd.Timestamp("2025-03-01")})
        self.assertEqual(X_core.loc[(LOT_A, "2025-03-01"), "sr_core_count_lag_11m"], 3)
        self.assertEqual(X_core.loc[(LOT_A, "2025-03-01"), "sr_core_count_lag_1m"], 13)

    def test_split_cohorts_cover_training_rows_and_preserve_prediction_order(self):
        window = (date(2024, 12, 1), date(2025, 3, 1), date(2025, 6, 1))
        splits = pipeline.lot_splits(self.root, None, 3)
        self.assertEqual(sorted(np.concatenate(splits)), [LOT_A, LOT_B, LOT_C])
        for a, b in zip(splits, pipeline.lot_splits(self.root, None, 3)):
            np.testing.assert_array_equal(a, b)
        prepare = pipeline.prepare_data

        def prepare_one_shard(*args, lot_ids, **kwargs):
            self.assertEqual(len(lot_ids), 1)
            X, y = prepare(*args, lot_ids=lot_ids, **kwargs)
            self.assertTrue(X.index.get_level_values("bbl").isin(lot_ids).all())
            return X, y

        with tempfile.TemporaryDirectory() as dest:
            output = Path(dest)
            with patch.object(pipeline, "prepare_data", side_effect=prepare_one_shard):
                predictions = pipeline.main(self.root, self.static, window, date(2025, 9, 1),
                                            num_splits=3, output_dir=output)
            run = json.loads((output / "run.json").read_text())
            self.assertEqual(run["num_splits"], 3)
            self.assertEqual(predictions.bbl.tolist(), [LOT_A, LOT_B, LOT_C])
            cv = pd.read_csv(output / "borough_cv_metrics.csv")
            self.assertEqual(len(cv), 30)
            for task in ("complaint", "rodent"):
                X, y = pipeline.prepare_data(self.root, self.static, window, task, training=True)
                stats = run["training_splits"][task]
                self.assertEqual(sum(s["rows"] for s in stats), len(y))
                np.testing.assert_array_equal(np.sum([s["labels"] for s in stats], axis=0),
                                              np.isfinite(y).sum(axis=0))
                counts = cv[(cv.task == task) & (cv.horizon == 1)]
                self.assertEqual(counts.n_validation_rows.sum(), len(predictions))
                for fold in counts.itertuples():
                    train_codes = X.index.get_level_values("bbl").str[0].astype(int)
                    self.assertEqual(fold.n_train_rows, (train_codes != fold.borough_code).sum())
                model = joblib.load(output / run["model_files"][task])
                X, _ = pipeline.prepare_data(self.root, self.static, (date(2025, 9, 1),) * 3, task)
                family = "sr_core" if task == "complaint" else "rat_active"
                np.testing.assert_allclose(np.column_stack([p[:, 1] for p in model.predict_proba(X)]),
                                           predictions.filter(like=f"pred_{family}_probability"))

    def test_split_count_is_a_positive_integer_within_the_sampled_cohort(self):
        for count in (0, -1, True, 1.5, 3):
            with self.subTest(count=count), self.assertRaisesRegex(ValueError, "num_splits"):
                pipeline.lot_splits(self.root, 2, count)

    def test_stratification_balances_both_selected_lots_and_each_borough(self):
        lots = pd.DataFrame({"bbl": [f"{b}{i:09d}" for b in range(1, 6) for i in range(3 * b + 1)]})
        lots.to_parquet(self.root / "pluto.parquet", index=False)
        splits = pipeline.lot_splits(self.root, 37, 4)
        self.assertCountEqual(np.concatenate(splits), lots.sample(n=37, random_state=42).bbl)
        self.assertLessEqual(np.ptp([len(s) for s in splits]), 1)
        for code in "12345":
            self.assertLessEqual(np.ptp([sum(lot[0] == code for lot in s) for s in splits]), 1)

    def test_complaint_counts_become_presence_labels_without_changing_source(self):
        X, y = pipeline.prepare_data(self.root, self.static,
            (date(2024, 12, 1), date(2024, 12, 1), date(2025, 3, 1)), "complaint")
        np.testing.assert_array_equal(y, [[0, 1, 1], [0, 1, 1]])
        self.assertEqual(X.loc[(LOT_A, "2024-12-01"), "sr_core_count_lag_0m"], 11)
        source = pd.read_parquet(self.root / "monthly_panel" / "2024.parquet")
        self.assertEqual(source.loc[(source.bbl == LOT_A) & (source.month.dt.month == 12),
                                    "y_sr_core_count_next_3m"].iloc[0], 2)

    def test_stride_is_anchored_to_start_and_training_keeps_partial_labels(self):
        window = (date(2025, 1, 1), date(2025, 7, 1), date(2025, 7, 1))
        X, y = pipeline.prepare_data(self.root, self.static, window, "rodent", training=True)
        self.assertEqual(set(X.index.get_level_values("month")),
                         {pd.Timestamp("2025-01-01"), pd.Timestamp("2025-04-01")})
        self.assertTrue(np.isnan(y).any())
        self.assertTrue(np.isfinite(y).any(axis=1).all())

    def test_active_counts_require_their_own_inspection_type(self):
        X_rat, _ = pipeline.prepare_data(
            self.root, self.static, (date(2024, 12, 1), date(2024, 12, 1), date(2025, 3, 1)), "rodent")
        sample = X_rat.loc[(LOT_A, "2024-12-01")]
        self.assertEqual(sample["rod_initial_count_lag_11m"], 0)
        self.assertTrue(np.isnan(sample["rod_initial_active_count_lag_11m"]))
        self.assertEqual(sample["rod_compliance_active_count_lag_11m"], 1)
        self.assertEqual(sample["rod_initial_active_count_lag_10m"], 0)
        self.assertEqual(sample["rod_compliance_active_count_lag_10m"], 0)
        self.assertEqual(sample["rod_initial_active_count_lag_9m"], 1)
        self.assertTrue(np.isnan(sample["rod_compliance_active_count_lag_9m"]))
        self.assertTrue(np.isnan(sample["rod_initial_active_count_lag_7m"]))
        source = pd.read_parquet(self.root / "monthly_panel" / "2024.parquet")
        self.assertEqual(source.loc[(source.bbl == LOT_A) & (source.month.dt.month == 1),
                                    "rod_initial_active_count"].iloc[0], 0)

    def test_prediction_rows_without_labels_and_stable_cohort(self):
        window = (date(2025, 6, 1), date(2025, 6, 1), date(2025, 6, 1))
        X_core, core = pipeline.prepare_data(self.root, self.static, window, "complaint")
        X_rat, rat = pipeline.prepare_data(self.root, self.static, window, "rodent")
        self.assertEqual(len(X_core), 3)
        pd.testing.assert_index_equal(X_core.index, X_rat.index)
        self.assertTrue(np.isnan(core).all() and np.isnan(rat).all())
        first = pipeline.prepare_data(self.root, self.static, window, "complaint", max_lots=2)[0]
        second = pipeline.prepare_data(self.root, self.static,
            (date(2025, 7, 1), date(2025, 7, 1), date(2025, 7, 1)), "rodent", max_lots=2)[0]
        self.assertEqual(set(first.index.get_level_values("bbl")), set(second.index.get_level_values("bbl")))

    def test_rejects_target_static_features_and_duplicate_pluto(self):
        window = (date(2025, 6, 1),) * 3
        with self.assertRaises(ValueError):
            pipeline.prepare_data(self.root, ("y_sr_core_count_next_1m",), window, "complaint")
        pluto = pd.read_parquet(self.root / "pluto.parquet")
        pd.concat([pluto, pluto.iloc[:1]]).to_parquet(self.root / "pluto.parquet", index=False)
        with self.assertRaises(ValueError):
            pipeline.prepare_data(self.root, self.static, window, "complaint")

    def test_probability_shapes_and_fixed_class_order(self):
        class Complaint:
            def predict_proba(self, X):
                return [np.tile([1 - p, p], (len(X), 1)) for p in (.25, .5, .75)]
        class Rodent:
            def predict_proba(self, X):
                return [np.tile([.2, .8], (len(X), 1)), np.tile([1., 0.], (len(X), 1)),
                        np.tile([0., 1.], (len(X), 1))]
        result, evaluation = pipeline.predict_models(
            (Complaint(), Rodent()), self.root, self.static, date(2025, 6, 1))
        self.assertEqual(result.shape, (3, 8))
        self.assertEqual(evaluation.shape, (3, 14))
        np.testing.assert_allclose(result.filter(like="probability").iloc[0], [.25, .5, .75, .8, 0, 1])
        self.assertTrue(np.isin(evaluation.filter(like="y_sr_core_any").to_numpy(), [0, 1]).all())
        class BadRodent:
            def predict_proba(self, X):
                return [np.ones((len(X), 1))] * 3
        with self.assertRaises(ValueError):
            pipeline.predict_models((Complaint(), BadRodent()), self.root, self.static, date(2025, 6, 1))
        with self.assertRaises(ValueError):
            pipeline.predict_models((BadRodent(), Rodent()), self.root, self.static, date(2025, 6, 1))

    def test_training_passes_each_model_its_own_features(self):
        prepare = pipeline.prepare_data
        references = []
        def check_release(*args, **kwargs):
            if kwargs.get("training"):
                self.assertTrue(all(ref() is None for ref in references))
            X, y = prepare(*args, **kwargs)
            references.append(weakref.ref(X))
            return X, y
        with patch.object(pipeline, "ComplaintForecaster", ComplaintDouble), patch.object(
                pipeline, "RatActivityForecaster", RodentDouble), patch.object(
                pipeline, "prepare_data", side_effect=check_release):
            models, info = pipeline.train_models(self.root, self.static,
                (date(2024, 12, 1), date(2025, 3, 1), date(2025, 6, 1)))
        self.assertEqual(len(models[0].feature_names_in_), 56)
        self.assertEqual(len(models[1].feature_names_in_), 128)
        self.assertEqual(info["training_rows"], {"complaint": 4, "rodent": 4})
        self.assertIsNone(references[-1]())

    def test_each_borough_is_scored_only_by_a_model_that_never_saw_it(self):
        training_months = pd.to_datetime(["2024-12-01", "2025-03-01"])
        calibration_month = pd.Timestamp("2025-06-01")
        lots = [f"{code}000010001" for code in range(1, 6)]
        index = pd.MultiIndex.from_product([lots, training_months], names=["bbl", "month"])
        X = pd.DataFrame({"feature": np.zeros(len(index))}, index=index)
        y = np.tile([[1., 0., np.nan], [0., 1., 1.]], (5, 1))
        X_val = X.iloc[::2].copy()
        X_val.index = pd.MultiIndex.from_product([lots, [calibration_month]], names=X.index.names)
        test_month = pd.Timestamp("2025-09-01")
        X_test = X_val.copy()
        X_test.index = pd.MultiIndex.from_product([lots, [test_month]], names=X.index.names)
        scored = []
        case = self

        class AuditedForecaster(ComplaintDouble):
            def fit(self, X, y, *, X_val=None, y_val=None):
                self.lots_ = set(X.index.get_level_values("bbl"))
                case.assertEqual(set(X.index.get_level_values("month")), set(training_months))
                case.assertIsNotNone(X_val)
                case.assertEqual(self.lots_, set(X_val.index.get_level_values("bbl")))
                case.assertEqual(set(X_val.index.get_level_values("month")), {calibration_month})
                self.threshold_ = .25 if lots[0] in self.lots_ else .75
                return self

            def predict_proba(self, X):
                held_out = set(X.index.get_level_values("bbl"))
                case.assertEqual(len(held_out), 1)
                case.assertEqual(self.lots_, set(lots) - held_out)
                case.assertEqual(set(X.index.get_level_values("month")), {test_month})
                scored.extend(held_out)
                return [np.tile([.75, .25], (len(X), 1)) for _ in range(3)]

        def prepare(*args, training=False, **kwargs):
            if training:
                return X, y
            return (X_val, y[::2]) if args[2][0] == calibration_month else (X_test, y[1::2])

        with patch.object(pipeline, "ComplaintForecaster", AuditedForecaster), patch.object(
                pipeline, "RatActivityForecaster", AuditedForecaster), patch.object(
                pipeline, "prepare_data", side_effect=prepare):
            models, info = pipeline.train_models(self.root, (), (*training_months, calibration_month),
                                                 validation_month=calibration_month)
        self.assertCountEqual(scored, lots * 2)
        self.assertTrue(all(model.lots_ == set(lots) for model in models))
        cv = pd.DataFrame(info["borough_cv_metrics"])
        self.assertEqual(len(cv), 30)
        third = cv[cv.horizon == 3]
        self.assertTrue((third.n_rows == 1).all())
        self.assertTrue(third.roc_auc.isna().all())
        np.testing.assert_allclose(third.brier, (1 - .25) ** 2)
        pooled = pd.DataFrame(info["borough_cv_pooled_metrics"])
        third = pooled[pooled.horizon == 3]
        np.testing.assert_allclose(third.recall, 4 / 5)
        np.testing.assert_allclose(third.f1, 8 / 9)
        self.assertTrue(third.threshold.isna().all())

    def test_full_entry_writes_metrics_predictions_and_plots(self):
        output_temp = tempfile.TemporaryDirectory()
        self.addCleanup(output_temp.cleanup)
        output = Path(output_temp.name)
        with patch.object(pipeline, "ComplaintForecaster", ComplaintDouble), patch.object(
                pipeline, "RatActivityForecaster", RodentDouble):
            result = pipeline.main(
                self.root, self.static,
                (date(2024, 12, 1), date(2025, 3, 1), date(2025, 6, 1)),
                date(2025, 6, 1),
                output_dir=output, run_label="Interface test")
        self.assertEqual(len(result), 3)
        metrics = pd.read_csv(output / "metrics.csv")
        self.assertEqual(len(metrics), 6)
        pooled = pd.read_csv(output / "borough_cv_pooled_metrics.csv")
        count_columns = ["n_rows", "n_positive", "coverage"]
        pd.testing.assert_frame_equal(pooled.set_index(["task", "horizon"])[count_columns].sort_index(),
                                      metrics.set_index(["task", "horizon"])[count_columns].sort_index())
        cv = pd.read_csv(output / "borough_cv_metrics.csv")
        self.assertEqual(len(cv), 30)
        self.assertEqual(set(cv.borough), {"Manhattan", "Bronx", "Brooklyn", "Queens", "Staten Island"})
        self.assertEqual(set(cv.task), {"complaint", "rodent"})
        self.assertTrue(cv.loc[cv.borough == "Queens", "brier"].isna().all())
        self.assertTrue({'precision', 'recall', 'f1', 'threshold', 'accuracy', 'brier'} <= set(metrics.columns))
        self.assertNotIn('mae', metrics.columns)
        self.assertTrue(metrics.loc[metrics.task == "complaint", "accuracy"].between(0, 1).all())
        for task in ("complaint", "rodent"):
            np.testing.assert_allclose(metrics.loc[metrics.task == task, "threshold"], [.5, .5, .5])
        self.assertTrue(metrics.loc[metrics.task == "rodent", "roc_auc"].isna().all())
        self.assertTrue((output / "predictions.parquet").exists())
        self.assertTrue((output / "run.json").exists())
        metadata = json.loads((output / "run.json").read_text())
        self.assertEqual(len(metadata["feature_columns"]["complaint"]), 56)
        self.assertEqual(len(metadata["feature_columns"]["rodent"]), 128)
        self.assertEqual(metadata["stride_months"], 3)
        self.assertEqual(metadata["model_files"],
                         {"complaint": "complaint_model.joblib", "rodent": "rodent_model.joblib"})
        for task, name in metadata["model_files"].items():
            loaded = joblib.load(output / name)
            X, _ = pipeline.prepare_data(self.root, self.static,
                (date(2025, 6, 1), date(2025, 6, 1), date(2025, 9, 1)), task)
            np.testing.assert_array_equal(loaded.feature_names_in_, X.columns)
            self.assertEqual(loaded.n_features_in_, X.shape[1])
            if task == "complaint":
                actual = np.column_stack([p[:, 1] for p in loaded.predict_proba(X)])
                expected = result.filter(like="pred_sr_core_probability").to_numpy()
            else:
                actual = np.column_stack([p[:, 1] for p in loaded.predict_proba(X)])
                expected = result.filter(like="pred_rat_active_probability").to_numpy()
            np.testing.assert_array_equal(actual, expected)
        self.assertIn("scikit-learn", metadata["library_versions"])
        self.assertIsNone(metadata["loss_validation_month"])
        self.assertEqual(metadata["complaint_threshold"], .5)
        self.assertTrue((output / "loss_history.csv").exists())
        self.assertTrue((output / "loss_curves.png").exists())
        self.assertTrue((output / "complaint_probability.png").exists())
        self.assertTrue((output / "complaint_positive_totals.png").exists())
        self.assertTrue((output / "nearby_group_errors.png").exists())
        self.assertTrue((output / "units_positive_rates.png").exists())
        self.assertTrue((output / "nearby_group_metrics.csv").exists())
        self.assertGreaterEqual(len(list(output.glob("*.png"))), 2)

    def test_models_are_saved_before_prediction_or_plotting_can_fail(self):
        output_temp = tempfile.TemporaryDirectory()
        self.addCleanup(output_temp.cleanup)
        output = Path(output_temp.name)
        with patch.object(pipeline, "ComplaintForecaster", ComplaintDouble), patch.object(
                pipeline, "RatActivityForecaster", RodentDouble), patch.object(
                pipeline, "predict_models", side_effect=RuntimeError("prediction failed")):
            with self.assertRaisesRegex(RuntimeError, "prediction failed"):
                pipeline.main(self.root, self.static,
                    (date(2024, 12, 1), date(2025, 3, 1), date(2025, 6, 1)), date(2025, 6, 1),
                    output_dir=output)
        self.assertEqual(joblib.load(output / "complaint_model.joblib").n_features_in_, 56)
        self.assertEqual(joblib.load(output / "rodent_model.joblib").n_features_in_, 128)

    def test_time_validation_is_between_training_labels_and_final_evaluation(self):
        output_temp = tempfile.TemporaryDirectory()
        self.addCleanup(output_temp.cleanup)
        output = Path(output_temp.name)
        with patch.object(pipeline, "ComplaintForecaster", ComplaintDouble), patch.object(
                pipeline, "RatActivityForecaster", RodentDouble):
            pipeline.main(self.root, self.static,
                (date(2024, 12, 1), date(2025, 3, 1), date(2025, 6, 1)), date(2025, 9, 1),
                output_dir=output)
        metadata = json.loads((output / "run.json").read_text())
        self.assertEqual(metadata["loss_validation_month"], "2025-06-01")
        self.assertEqual(metadata["loss_validation_labels"]["complaint"], [3, 3, 3])
        for filename in metadata["model_files"].values():
            model = joblib.load(output / filename)
            self.assertIsNotNone(model.validation_index_)
            self.assertEqual(set(model.validation_index_.get_level_values("month")),
                             {pd.Timestamp("2025-06-01")})
            self.assertEqual(model.validation_targets_.shape, (3, 3))
        with self.assertRaises(ValueError):
            pipeline.main(self.root, self.static,
                (date(2024, 12, 1), date(2025, 3, 1), date(2025, 6, 1)), date(2025, 9, 1),
                validation_month=date(2025, 3, 1), output_dir=output)


if __name__ == "__main__":
    unittest.main()

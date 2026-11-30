import unittest

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier

from models.complaint_model import ComplaintForecaster
from models.rodent_model import RatActivityForecaster


class RecordingRegressor(BaseEstimator):
    def fit(self, X, y, *, X_val=None, y_val=None):
        self.X_, self.y_ = X.copy(), y.copy()
        self.X_val_, self.y_val_ = X_val, y_val
        return self

    def predict(self, X):
        return np.full(len(X), self.y_.mean())


class ReversedClassifier(RecordingRegressor):
    def fit(self, X, y, *, X_val=None, y_val=None):
        super().fit(X, y, X_val=X_val, y_val=y_val)
        self.classes_ = np.array([1, 0])
        return self

    def predict_proba(self, X):
        self.prediction_batch_sizes_ = getattr(self, 'prediction_batch_sizes_', []) + [len(X)]
        return np.column_stack([X[:, 0], 1 - X[:, 0]])


class ForecasterTests(unittest.TestCase):
    def test_sparse_complaints_return_binary_labels_and_probabilities(self):
        X = np.zeros((20_000, 2), dtype=np.float32)
        y = np.zeros((len(X), 3))
        X[-200:, 0], y[-200:] = 1, 1
        model = ComplaintForecaster().fit(X, y)
        self.assertIsInstance(model.model_, HistGradientBoostingClassifier)
        self.assertEqual((model.model_.learning_rate, model.model_.max_iter), (.05, 300))
        prediction = model.predict(np.array([[0., 0.], [1., 0.]]))
        self.assertEqual(prediction.shape, (2, 3))
        self.assertTrue(np.isfinite(prediction).all())
        self.assertTrue(np.isin(prediction, [0, 1]).all())
        self.assertGreater(prediction[1].mean(), prediction[0].mean())
        probabilities = model.predict_proba(np.array([[0., 0.], [1., 0.]]))
        self.assertEqual(len(probabilities), 3)
        for probability in probabilities:
            self.assertEqual(probability.shape, (2, 2))
            np.testing.assert_allclose(probability.sum(axis=1), 1)
            self.assertGreater(probability[1, 1], probability[0, 1])

    def test_zero_complaint_counts_are_a_valid_training_set(self):
        X = np.zeros((30, 2))
        model = ComplaintForecaster().fit(X, np.zeros((len(X), 3)))
        np.testing.assert_allclose(model.predict(X[:2]), np.zeros((2, 3)))

    def test_constant_fold_calibrates_only_with_both_validation_classes(self):
        X = np.zeros((1, 2))
        for forecaster in (ComplaintForecaster, RatActivityForecaster):
            for labels, expected in (([0, 1, np.nan], 0.), ([1, 1, np.nan], .5)):
                model = forecaster().fit(X, np.zeros((1, 3)), X_val=X, y_val=np.array([labels]))
                self.assertEqual(model.threshold_, expected)

    def test_small_training_folds_can_fit_without_a_stratified_holdout(self):
        for forecaster in (ComplaintForecaster, RatActivityForecaster):
            for n, positives in ((20, 1), (3, 2)):
                with self.subTest(model=forecaster.__name__, rows=n, positives=positives):
                    X = np.arange(n, dtype=float)[:, None]
                    y = np.zeros((n, 3))
                    y[:positives, 0] = 1
                    model = forecaster().fit(X, y)
                    self.assertIsNone(model.model_.validation_fraction)
                    self.assertTrue(np.isfinite(model.predict_proba(X)[0]).all())

    def test_sparse_borough_features_preserve_unknown_inspections(self):
        X = np.full((240, 3), np.nan, dtype=np.float32)
        X[0, 1] = 2
        X[::2, 2] = 0  # An observed negative and an unknown inspection are informative here.
        y = np.full((len(X), 3), np.nan)
        y[:, 0] = np.isnan(X[:, 2])
        original = X.copy()
        for forecaster in (ComplaintForecaster, RatActivityForecaster):
            with self.subTest(model=forecaster.__name__):
                model = forecaster().fit(X, y)
                probabilities = model.predict_proba(X[:2])[0][:, 1]
                self.assertGreater(probabilities[1], probabilities[0])
                alternative = X[:2].copy()
                alternative[:, :2] = 100
                np.testing.assert_allclose(model.predict_proba(alternative)[0][:, 1], probabilities)
                np.testing.assert_equal(X, original)

    def test_observed_pairs_and_time_validation_remain_separate(self):
        X = np.array([[10.], [20.], [30.]])
        y = np.array([[1., np.nan, 0.], [np.nan, 1., 0.], [0., np.nan, np.nan]])
        X_val = np.array([[.2], [.8]])
        y_val = np.array([[0., np.nan, 0.], [np.nan, 1., np.nan]])
        model = ComplaintForecaster(ReversedClassifier()).fit(X, y, X_val=X_val, y_val=y_val)
        np.testing.assert_array_equal(model.model_.X_, [[10, 1], [30, 1], [20, 2], [10, 3], [20, 3]])
        np.testing.assert_array_equal(model.model_.y_, [1, 0, 1, 0, 0])
        np.testing.assert_allclose(model.model_.X_val_, [[.2, 1], [.8, 2], [.2, 3]])
        np.testing.assert_array_equal(model.model_.y_val_, [0, 1, 0])

    def test_custom_estimator_can_omit_validation_arguments(self):
        X = np.array([[0.], [1.]])
        model = ComplaintForecaster(DummyClassifier(strategy='most_frequent')).fit(
            X, np.array([[0, 1, 1], [1, 1, 1]]), X_val=X, y_val=np.zeros((2, 3)))
        np.testing.assert_array_equal(model.predict(X), np.ones((2, 3)))

    def test_rat_threshold_uses_time_validation_and_class_one(self):
        X = np.array([[.1], [.8]])
        X_val = np.array([[.1], [.2], [.35], [.4]])
        y_val = np.tile(np.array([0, 0, 1, 1])[:, None], (1, 3))
        model = RatActivityForecaster(ReversedClassifier()).fit(
            X, np.array([[0, 0, np.nan], [1, 1, 1]]), X_val=X_val, y_val=y_val)
        self.assertAlmostEqual(model.threshold_, .35)
        np.testing.assert_array_equal(model.predict(X_val), y_val)
        for probability in model.predict_proba(X_val):
            np.testing.assert_allclose(probability[:, 1], X_val[:, 0])
            np.testing.assert_allclose(probability.sum(axis=1), 1)

    def test_complaint_threshold_uses_validation_and_class_one(self):
        X = np.array([[.1], [.8]])
        X_val = np.array([[.1], [.2], [.35], [.4]])
        y_val = np.tile(np.array([0, 0, 1, 1])[:, None], (1, 3))
        model = ComplaintForecaster(ReversedClassifier()).fit(
            X, np.array([[0, 0, np.nan], [1, 1, 1]]), X_val=X_val, y_val=y_val)
        self.assertAlmostEqual(model.threshold_, .35)
        np.testing.assert_array_equal(model.predict(X_val), y_val)
        for probability in model.predict_proba(X_val):
            np.testing.assert_allclose(probability[:, 1], X_val[:, 0])

    def test_single_complaint_class_has_canonical_probabilities(self):
        X = np.zeros((30, 2))
        for label in (0, 1):
            with self.subTest(label=label):
                model = ComplaintForecaster().fit(X, np.full((len(X), 3), label))
                np.testing.assert_array_equal(model.classes_, [0, 1])
                np.testing.assert_array_equal(model.predict(X[:2]), np.full((2, 3), label))
                for probability in model.predict_proba(X[:2]):
                    np.testing.assert_array_equal(probability[:, 1], [label, label])

    def test_complaint_prediction_never_expands_all_three_horizons_together(self):
        X = np.array([[.1], [.5], [.9]])
        y = np.array([[0, 0, 0], [0, 1, 0], [1, 1, 1]])
        model = ComplaintForecaster(ReversedClassifier()).fit(X, y)
        probabilities = model.predict_proba(X)
        self.assertEqual(model.model_.prediction_batch_sizes_, [len(X)] * 3)
        for probability in probabilities:
            np.testing.assert_allclose(probability[:, 1], X[:, 0])

    def test_lightgbm_uses_time_validation_and_records_native_loss(self):
        X = pd.DataFrame({'month_of_year_lag_0m': [1, 2, 3, 4], 'sr_count_lag_0m': [0, 1, 0, 1]})
        y = np.array([[0, 0, 1], [1, 1, 0], [0, np.nan, 0], [1, 0, 1]])
        estimator = LGBMClassifier(n_estimators=3, num_leaves=3, min_child_samples=1,
                                   n_jobs=1, verbosity=-1)
        model = ComplaintForecaster(estimator).fit(X, y, X_val=X, y_val=y)
        self.assertTrue(model.validation_used_)
        self.assertEqual(set(model.model_.evals_result_), {'train', 'validation'})
        self.assertGreater(model.model_.best_iteration_, 0)
        self.assertEqual(model.model_.booster_.params['categorical_column'], [0, 2])

    def test_single_rat_class_and_missing_validation_labels(self):
        X = np.zeros((30, 2))
        for label in (0, 1):
            with self.subTest(label=label):
                model = RatActivityForecaster().fit(X, np.full((len(X), 3), label),
                    X_val=X[:2], y_val=np.full((2, 3), np.nan))
                np.testing.assert_array_equal(model.classes_, [0, 1])
                np.testing.assert_array_equal(model.predict(X[:2]), np.full((2, 3), label))
                for probability in model.predict_proba(X[:2]):
                    np.testing.assert_array_equal(probability[:, 1], [label, label])


if __name__ == "__main__":
    unittest.main()

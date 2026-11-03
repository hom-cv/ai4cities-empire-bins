import unittest

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.dummy import DummyRegressor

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
        return np.column_stack([X[:, 0], 1 - X[:, 0]])


class ForecasterTests(unittest.TestCase):
    def test_sparse_complaint_counts_do_not_explode(self):
        X = np.zeros((20_000, 2), dtype=np.float32)
        y = np.zeros((len(X), 3))
        X[-20:, 0], y[-20:] = 1, 20
        model = ComplaintForecaster().fit(X, y)
        prediction = model.predict(np.array([[0., 0.], [1., 0.]]))
        self.assertEqual(prediction.shape, (2, 3))
        self.assertTrue(np.isfinite(prediction).all())
        self.assertLess(prediction.max(), 40)
        self.assertGreater(prediction[1].mean(), prediction[0].mean())

    def test_zero_complaint_counts_are_a_valid_training_set(self):
        X = np.zeros((30, 2))
        model = ComplaintForecaster().fit(X, np.zeros((len(X), 3)))
        np.testing.assert_allclose(model.predict(X[:2]), np.zeros((2, 3)))

    def test_observed_pairs_and_time_validation_remain_separate(self):
        X = np.array([[10.], [20.], [30.]])
        y = np.array([[1., np.nan, 3.], [np.nan, 5., 6.], [0., np.nan, np.nan]])
        X_val = np.array([[90.], [100.]])
        y_val = np.array([[7., np.nan, 8.], [np.nan, 9., np.nan]])
        model = ComplaintForecaster(RecordingRegressor()).fit(X, y, X_val=X_val, y_val=y_val)
        np.testing.assert_array_equal(model.model_.X_, [[10, 1], [30, 1], [20, 2], [10, 3], [20, 3]])
        np.testing.assert_array_equal(model.model_.y_, [1, 0, 5, 3, 6])
        np.testing.assert_array_equal(model.model_.X_val_, [[90, 1], [100, 2], [90, 3]])
        np.testing.assert_array_equal(model.model_.y_val_, [7, 9, 8])

    def test_custom_estimator_can_omit_validation_arguments(self):
        X = np.array([[0.], [1.]])
        model = ComplaintForecaster(DummyRegressor()).fit(
            X, np.ones((2, 3)), X_val=X, y_val=np.zeros((2, 3)))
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

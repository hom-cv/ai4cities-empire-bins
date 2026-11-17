import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss

from models import visualize
from models.complaint_model import ComplaintForecaster
from models.rodent_model import RatActivityForecaster


class LossCurveTests(unittest.TestCase):
    def setUp(self):
        self.X = pd.DataFrame({"feature": [0., np.nan]})
        self.y = np.array([[1., np.nan, 1.], [1., 1., 1.]])

    def test_complaint_curve_weights_observed_labels_and_keeps_feature_nans(self):
        class Stages:
            classes_ = np.array([0, 1])

            def staged_predict_proba(self, X):
                self.saw_missing = getattr(self, "saw_missing", False) or np.isnan(X[:, 0]).any()
                yield np.tile([.5, .5], (len(X), 1))
                yield np.tile([.1, .9], (len(X), 1))
        estimator = Stages()
        history = visualize.collect_loss_history(
            SimpleNamespace(model_=estimator), self.X, self.y, "complaint", "train")
        np.testing.assert_allclose(history.loss, [-np.log(.5), -np.log(.9)], atol=1e-12)
        self.assertEqual(history.iteration.tolist(), [1, 2])
        self.assertEqual(history.n_labels.tolist(), [5, 5])
        self.assertTrue(estimator.saw_missing)

    def test_binary_curve_uses_probabilities_and_ignores_unknown_labels(self):
        class Stages:
            classes_ = np.array([0, 1])
            def staged_predict_proba(self, X):
                yield np.tile([.5, .5], (len(X), 1))
                yield np.tile([.1, .9], (len(X), 1))
        history = visualize.collect_loss_history(
            SimpleNamespace(model_=Stages()), self.X, self.y, "rodent", "validation")
        np.testing.assert_allclose(history.loss, [-np.log(.5), -np.log(.9)])
        self.assertEqual(history.n_labels.tolist(), [5, 5])

    def test_complaint_curve_accepts_reversed_class_order(self):
        class Stages:
            classes_ = np.array([1, 0])

            def staged_predict_proba(self, X):
                yield np.tile([.8, .2], (len(X), 1))
        history = visualize.collect_loss_history(
            SimpleNamespace(model_=Stages()), self.X, self.y, 'complaint', 'validation')
        np.testing.assert_allclose(history.loss, [-np.log(.8)])
        self.assertEqual(set(history.loss_name), {'log_loss'})

    def test_constant_model_and_missing_labels_have_no_invented_curve(self):
        for model, y, expected in ((SimpleNamespace(model_=None), self.y, "staged"),
                                   (SimpleNamespace(), np.full((2, 3), np.nan), "observed")):
            history = visualize.collect_loss_history(model, self.X, y, "rodent", "train")
            self.assertTrue(history.loss.isna().all())
            self.assertIn(expected, history.reason.iloc[0])

    def test_native_history_avoids_recomputing_full_training_predictions(self):
        estimator = SimpleNamespace(evals_result_={
            'train': {'binary_logloss': [.6, .5, .4]},
            'validation': {'binary_logloss': [.65, .55, .56]}}, best_iteration_=2)
        for split, expected in (('train', [.6, .5, .4]), ('validation', [.65, .55, .56])):
            history = visualize.collect_loss_history(
                SimpleNamespace(model_=estimator), self.X, self.y, 'complaint', split)
            np.testing.assert_allclose(history.loss, expected)
            self.assertEqual(history.n_labels.tolist(), [5, 5, 5])
            self.assertEqual(history.selected_iteration.tolist(), [2, 2, 2])

    def test_complaint_cached_hist_gradient_loss_matches_actual_predictions(self):
        X = pd.DataFrame({'feature': [0., 1., 2., 3.]})
        y = np.tile(np.array([0., 1., 0., 1.])[:, None], (1, 3))
        y[0, 1] = np.nan
        estimator = HistGradientBoostingClassifier(max_iter=3, min_samples_leaf=1,
                                                  early_stopping=True, random_state=42)
        model = ComplaintForecaster(estimator).fit(X, y, X_val=X, y_val=y)
        valid = np.isfinite(y)
        probability = np.column_stack([p[:, 1] for p in model.predict_proba(X)])[valid]
        expected = log_loss(y[valid], probability, labels=[0, 1])
        for split in ('train', 'validation'):
            history = visualize.collect_loss_history(model, X, y, 'complaint', split)
            self.assertAlmostEqual(history.loss.iloc[-1], expected)
            self.assertEqual(history.n_labels.iloc[-1], int(valid.sum()))

    def test_rat_loss_uses_staged_predictions_instead_of_cached_scores(self):
        X = pd.DataFrame({'feature': [0., 1., 2., 3.]})
        y = np.tile(np.array([0., 1., 0., 1.])[:, None], (1, 3))
        y[0, 1] = np.nan
        estimator = HistGradientBoostingClassifier(max_iter=3, min_samples_leaf=1,
                                                  early_stopping=True, random_state=42)
        model = RatActivityForecaster(estimator).fit(X, y, X_val=X, y_val=y)
        valid = np.isfinite(y)
        probability = np.column_stack([p[:, 1] for p in model.predict_proba(X)])[valid]
        expected = log_loss(y[valid], probability, labels=[0, 1])
        model.model_.train_score_[:] = 123.
        model.model_.validation_score_[:] = 123.
        for split in ('train', 'validation'):
            history = visualize.collect_loss_history(model, X, y, 'rodent', split)
            self.assertAlmostEqual(history.loss.iloc[-1], expected)
            self.assertNotIn('selected_iteration', history.columns)


if __name__ == "__main__":
    unittest.main()

import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from models import visualize


class LossCurveTests(unittest.TestCase):
    def setUp(self):
        self.X = pd.DataFrame({"feature": [0., np.nan]})
        self.y = np.array([[1., np.nan, 1.], [1., 1., 1.]])

    def test_poisson_curve_weights_observed_labels_and_keeps_feature_nans(self):
        class Stages:
            def staged_predict(self, X):
                self.saw_missing = getattr(self, "saw_missing", False) or np.isnan(X[:, 0]).any()
                yield np.full(len(X), 2.)
                yield np.ones(len(X))
        estimator = Stages()
        history = visualize.collect_loss_history(
            SimpleNamespace(model_=estimator), self.X, self.y, "complaint", "train")
        np.testing.assert_allclose(history.loss, [1 - np.log(2), 0], atol=1e-12)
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

    def test_squared_error_curve_reports_rmse(self):
        class Stages:
            loss = 'squared_error'

            def staged_predict(self, X):
                yield np.full(len(X), 2.)
                yield np.ones(len(X))
        history = visualize.collect_loss_history(
            SimpleNamespace(model_=Stages()), self.X, self.y, 'complaint', 'validation')
        np.testing.assert_allclose(history.loss, [1, 0])
        self.assertEqual(set(history.loss_name), {'rmse'})

    def test_constant_model_and_missing_labels_have_no_invented_curve(self):
        for model, y, expected in ((SimpleNamespace(model_=None), self.y, "staged"),
                                   (SimpleNamespace(), np.full((2, 3), np.nan), "observed")):
            history = visualize.collect_loss_history(model, self.X, y, "rodent", "train")
            self.assertTrue(history.loss.isna().all())
            self.assertIn(expected, history.reason.iloc[0])


if __name__ == "__main__":
    unittest.main()

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss

from models.complaint_model import ComplaintForecaster
from models.split_training import TrainingShard, evaluate_shards, fit_shards, update_leaves, validate_split_boroughs
from models.validation import f1_threshold, positive_probabilities


class LeafUpdateTests(unittest.TestCase):
    def test_newton_update_preserves_topology_and_sklearn_routing(self):
        X = np.tile([[0., 1.], [1., 0.], [np.nan, 2.]], (40, 1))
        y = np.tile([1, 0, 1], 40)
        model = HistGradientBoostingClassifier(max_iter=1, min_samples_leaf=2, learning_rate=.1,
            categorical_features=[1], l2_regularization=2, early_stopping=False).fit(X, y)
        probe = np.array([[np.nan, 7.], [np.nan, 2.], [1., 0.], [0., 1.]])
        # Discover which inputs reach each leaf using native prediction.
        nodes = model._predictors[0][0].nodes
        self.assertTrue(nodes["is_categorical"].any())
        original = nodes.copy()
        leaf_ids = np.flatnonzero(nodes['is_leaf'])
        nodes['value'][leaf_ids] = leaf_ids
        reached = np.rint(model.decision_function(probe) - model._baseline_prediction.item()).astype(int)
        nodes['value'] = original['value']
        p = model.predict_proba(probe[:2])[:, 1]
        expected = original['value'].copy()
        for leaf in np.unique(reached[:2]):
            at_leaf = reached[:2] == leaf
            expected[leaf] -= .1 * p[at_leaf].sum() / (2 + (p[at_leaf] * (1 - p[at_leaf])).sum())
        update_leaves(model, probe[:2], np.zeros(2))
        self.assertEqual(model.n_iter_, 1)
        for field in nodes.dtype.names:
            if field != 'value':
                np.testing.assert_array_equal(nodes[field], original[field])
        np.testing.assert_allclose(nodes['value'], expected)
        np.testing.assert_allclose(model.decision_function(probe), model._baseline_prediction.item() + expected[reached])


class ShardTrainingTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.estimator = HistGradientBoostingClassifier(max_iter=3, min_samples_leaf=2,
            early_stopping=False, random_state=42, l2_regularization=2)

    def shard(self, number, targets):
        lots = [f"{i % 5 + 1}{number:02d}{i:07d}" for i in range(len(targets))]
        index = pd.MultiIndex.from_arrays([lots, [pd.Timestamp("2025-01-01")] * len(lots)], names=["bbl", "month"])
        X = pd.DataFrame({"id": number * 100 + np.arange(len(lots))}, index=index, dtype="float32")
        return TrainingShard.save(self.directory / f"{number}.joblib", X, np.asarray(targets, dtype=float))

    def test_each_fold_excludes_held_borough_from_both_fit_and_leaf_updates(self):
        shards = [self.shard(i, [[0, 1, np.nan]] * 10) for i in range(3)]
        calibration = [self.shard(i + 3, [[1, 0, np.nan]] * 10) for i in range(3)]
        backtest = [self.shard(i + 6, [[0, 1, np.nan]] * 10) for i in range(3)]
        seen_scores = []
        case = self

        class AuditedForecaster(ComplaintForecaster):
            def fit(self, X, y, **kwargs):
                allowed = set(X.index.get_level_values("bbl").str[0])
                case.assertEqual(set(kwargs["X_val"].index.get_level_values("bbl").str[0]), allowed)
                super().fit(X, y, **kwargs)
                self.model_.seen = set(X.id)
                return self

            def predict_proba(self, X):
                if X.id.max() < 600:
                    codes = set(X.index.get_level_values("bbl").str[0])
                    case.assertEqual(codes, {str(int(i) % 5 + 1) for i in self.model_.seen})
                    # Later shards put positives at 0.2; a seed-only threshold would be 0.4.
                    p = .4 if X.id.max() < 400 else .2
                    return [np.tile([1 - p, p], (len(X), 1)) for _ in range(3)]
                code = int(X.index[0][0][0])
                expected = {i * 100 + j for i in range(3) for j in range(10) if j % 5 + 1 != code}
                case.assertEqual(self.model_.seen, expected)
                seen_scores.extend(X.id)
                return super().predict_proba(X)

        def record_update(estimator, features, targets):
            estimator.seen.update(features[:, 0])
            update_leaves(estimator, features, targets)

        with patch("models.split_training.update_leaves", side_effect=record_update):
            result, pooled = validate_split_boroughs(AuditedForecaster(self.estimator), shards, "complaint",
                                                     calibration, backtest)
        self.assertCountEqual(seen_scores, [i * 100 + j for i in range(6, 9) for j in range(10)])
        self.assertTrue(all(row["threshold"] == .2 for row in result))
        self.assertEqual([row["n_rows"] for row in pooled], [30, 30, 0])
        self.assertEqual(len(result), 15)
        self.assertTrue(all(row["n_train_rows"] == 24 and row["n_validation_rows"] == 6 for row in result))

    def test_first_mixed_shard_seeds_and_earlier_single_class_shards_still_update(self):
        shards = [self.shard(0, [[0, np.nan, 0]] * 5), self.shard(1, [[1, 0, 1]] * 10),
                  self.shard(2, [[1, np.nan, np.nan]] * 3)]
        model = ComplaintForecaster(self.estimator.set_params(early_stopping=True))
        with patch("models.split_training.update_leaves", wraps=update_leaves) as updates, patch(
                "models.complaint_model.f1_threshold") as premature_threshold:
            validation = Mock(return_value=shards[1].read())
            self.assertEqual(fit_shards(model, shards, initial_validation=validation), 1)
            validation.assert_called_once_with(1)
            premature_threshold.assert_not_called()
        self.assertEqual([len(call.args[2]) for call in updates.call_args_list], [10, 3])
        self.assertEqual(model.model_.n_iter_, 3)
        self.assertTrue(model.validation_used_)
        model.model_.validation_score_[:] = 123  # Cached scores predate the leaf updates.

        curve, counts = evaluate_shards(model, (s.read() for s in shards), "complaint", "validation")
        pairs = [s.read() for s in shards]
        X, y = pd.concat([x for x, _ in pairs]), np.vstack([v for _, v in pairs])
        valid = np.isfinite(y)
        prob = positive_probabilities(model, X, "complaint")[valid]
        self.assertAlmostEqual(curve[-1]["loss"], log_loss(y[valid], prob))
        self.assertEqual(counts, valid.sum(axis=0).tolist())
        self.assertEqual(model.threshold_, f1_threshold(y[valid], prob))

    def test_no_mixed_shard_pools_observed_labels(self):
        shards = [self.shard(0, [[0, np.nan, 0]]), self.shard(1, [[1, np.nan, np.nan]])]
        model = ComplaintForecaster()
        self.assertIsNone(fit_shards(model, shards))
        np.testing.assert_allclose(model.predict_proba([[0]])[0], [[2/3, 1/3]])
        with self.assertRaisesRegex(ValueError, "observed target"):
            fit_shards(model, [self.shard(2, [[np.nan] * 3])])

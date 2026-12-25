import unittest

import numpy as np

from adaboost import AdaBoost, DecisionStump
from adaboost.__main__ import experiment


class BoostingTests(unittest.TestCase):
    def test_best_feature_and_inclusive_threshold(self):
        X = [[0, 3], [0, 1], [0, 4], [0, 2]]
        y = [-1, 1, -1, 1]
        stump = DecisionStump().fit(X, y)
        self.assertEqual((stump.j_, stump.threshold_, stump.sign_), (1, 2.5, -1))
        np.testing.assert_array_equal(stump.predict([[0, 2.49], [0, 2.5]]), [1, -1])
        self.assertEqual(stump.loss(X, y), 0)

    def test_distribution_emphasizes_mistakes(self):
        X = np.arange(4)[:, None]
        stump = DecisionStump().fit(X, [-1, -1, 1, 1])
        y = np.array([-1, -1, -1, 1])
        dist = AdaBoost.calculate_next_dist_(X, y, np.full(4, 0.25), stump, 0.5 * np.log(3))
        np.testing.assert_allclose(dist, [1/6, 1/6, 1/2, 1/6])

    def test_prefix_votes_and_refit(self):
        np.random.seed(4)
        X = np.arange(20)[:, None]
        y = np.where((X[:, 0] % 3) == 0, 1, -1)
        model = AdaBoost(iterations=6)
        for _ in range(2):
            model.fit(X, y)
            self.assertEqual(len(model.models_), 6)
            self.assertEqual(len(model.D_), 7)
            np.testing.assert_allclose(np.sum(model.D_, axis=1), 1)
            votes = sum(stump.predict(X) * weight
                        for stump, weight in zip(model.models_[:3], model.weights_[:3]))
            np.testing.assert_array_equal(model.partial_predict(X, 3), np.sign(votes))
            self.assertEqual(model.partial_loss(X, y, 6), model.loss(X, y))

    def test_seeded_runs(self):
        np.random.seed(123)
        for noise, early, final in [(0, 0.246, 0.014), (0.4, 0.396, 0.358)]:
            result = experiment(noise)
            self.assertEqual(len(result["stumps"]), 250)
            self.assertEqual(result["testError"][4], early)
            self.assertEqual(result["testError"][-1], final)

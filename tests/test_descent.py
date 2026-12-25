import unittest

import numpy as np

from gradient_descent import ExponentialLR, FixedLR, GradientDescent, L1, L2


class DescentTests(unittest.TestCase):
    def test_quadratic_path(self):
        start = np.array([np.sqrt(2), np.e / 3])
        solver = GradientDescent(FixedLR(0.1))
        solver.fit(L2(start))
        self.assertEqual(solver.t_, 48)
        expected = 0.8 ** np.arange(49)[:, None] * start
        np.testing.assert_allclose(solver.res_t_, expected)
        self.assertLess(solver.delta_, solver.tol_)

    def test_oscillation_and_average(self):
        solver = GradientDescent(FixedLR(1), max_iter=3, out_type="average")
        result = solver.fit(L2([1]))
        np.testing.assert_array_equal(solver.res_t_, [[1], [-1], [1], [-1]])
        np.testing.assert_array_equal(result, [0])
        np.testing.assert_array_equal(solver.last, [-1])

    def test_subgradient_and_best_iterate(self):
        solver = GradientDescent(FixedLR(1), max_iter=2, out_type="best")
        result = solver.fit(L1([0, -0.75]))
        np.testing.assert_array_equal(result, [0, 0.25])
        np.testing.assert_array_equal(solver.last, [0, -0.75])

    def test_decay_and_callback(self):
        steps = []

        def record(t, eta, **kwargs):
            steps.append((t, eta))

        solver = GradientDescent(ExponentialLR(0.25, 0.5), max_iter=2, callback=record)
        result = solver.fit(L2([2]))
        self.assertEqual(steps, [(0, 0.25), (1, 0.125)])
        np.testing.assert_allclose(result, [0.75])

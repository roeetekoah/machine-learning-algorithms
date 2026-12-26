import unittest
import numpy as np
from sklearn.linear_model import Ridge
from model_selection.estimators import RidgeRegression
from model_selection.polynomial_fitting import PolynomialFitting
from model_selection.cross_validate import cross_validate


class TestSelection(unittest.TestCase):
    def test_polynomial(self):
        x = np.arange(10.)
        fit = PolynomialFitting(2)
        fit.fit(x, 3*x**2+4)
        self.assertAlmostEqual(fit.predict(np.array([10.]))[0], 304.)

    def test_ridge(self):
        x = np.arange(33.).reshape(11, 3)
        y = np.sin(x[:, 1])
        for intercept in (True, False):
            fit = RidgeRegression(.4, intercept)
            fit.fit(x, y)
            reference = Ridge(.4, fit_intercept=intercept).fit(x, y)
            np.testing.assert_allclose(fit.predict(x), reference.predict(x), atol=1e-9)

    def test_ragged_folds(self):
        x = np.arange(11.)[:, None]
        scores = cross_validate(RidgeRegression(0.), x, 5*x[:, 0]+3, 5)
        np.testing.assert_allclose(scores, [0, 0], atol=1e-9)

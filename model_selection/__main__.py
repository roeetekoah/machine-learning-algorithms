"""Export fitted examples for the portfolio."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.datasets import load_diabetes, make_moons
from .polynomial_fitting import PolynomialFitting
from .classifiers import ModelContainer, svm, decision_tree, knn
from .perform_model_selection import split_train_test, fit_hyperparameter
from .estimators import RidgeRegression, Lasso


def curves():
    rng = np.random.default_rng(42)
    x = np.linspace(-1, 1, 16)
    grid = np.linspace(-1, 1, 161)
    y = np.sin(3*x) + rng.normal(0, 0.19, x.size)
    models = []
    for degree in range(1, 15):
        fit = PolynomialFitting(degree)
        fit.fit(x, y)
        models.append(fit.predict(grid).round(4).tolist())
    return {"points": y.round(4).tolist(), "fits": models}


def boundaries():
    x, y = make_moons(n_samples=200, noise=.2, random_state=42)
    models = []
    gx, gy = np.meshgrid(np.linspace(-1.75, 2.75, 221), np.linspace(1.6, -1.1, 129))
    for model in (svm(), decision_tree().set_params(random_state=42), knn()):
        container = ModelContainer(model, x, y, "Moons", "", None)
        z = container.predict(np.c_[gx.ravel(), gy.ravel()]).reshape(gx.shape)
        models.append([np.flatnonzero(np.diff(row, prepend=0)).tolist() for row in z])
    points = np.c_[container.X_train, container.y_train]
    return {"points": points.round(4).tolist(), "maps": models}


def paths():
    np.random.seed(0)
    x, y, _, _ = split_train_test(*load_diabetes(return_X_y=True), 50)
    out = {}
    for name, cls, grid in (("ridge", RidgeRegression, np.logspace(-4, 3, 500)),
                            ("lasso", Lasso, np.linspace(.01, 2, 500))):
        _, validation = fit_hyperparameter(x, y, cls, 5, grid, True)
        best = int(np.argmin(validation))
        values = []
        for i in sorted(set(np.linspace(0, 499, 45, dtype=int).tolist()+[best])):
            model = cls(grid[i])
            model.fit(x, y)
            w = model.coefs_ if name == "ridge" else model.model.coef_
            values.append([round(float(grid[i]), 6), round(float(validation[i]), 2),
                           w.round(3).tolist(), i == best])
        out[name] = values
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = dict(curves=curves(), boundaries=boundaries(), penalties=paths())
    args.output.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False), encoding="utf-8")

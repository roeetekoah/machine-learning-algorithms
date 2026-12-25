"""Small standalone adapter for the binary classifiers in this project."""

import numpy as np


def misclassification_error(y_true: np.ndarray, y_pred: np.ndarray, normalize: bool = True) -> float:
    y_true = y_true.ravel()
    y_pred = y_pred.ravel()

    errors = (y_true != y_pred)

    return errors.mean() if normalize else int(errors.sum())


class Classifier:
    fitted_ = False

    def fit(self, X, y):
        samples, labels = np.asarray(X, dtype=float), np.asarray(y)
        if samples.ndim != 2 or len(samples) < 2 or samples.shape[1] < 1:
            raise ValueError("Expected at least two samples with one or more features")
        if labels.shape != (len(samples),) or not np.isin(labels, [-1, 1]).all():
            raise ValueError("Expected one label per row, either -1 or +1")
        if not np.isfinite(samples).all():
            raise ValueError("Features must be finite")
        self.fitted_ = False
        self.n_features_ = samples.shape[1]
        self._fit(samples, labels)
        self.fitted_ = True
        return self

    def predict(self, X):
        if not self.fitted_:
            raise ValueError("Fit the classifier first")
        samples = np.asarray(X, dtype=float)
        if samples.ndim != 2 or samples.shape[1] != self.n_features_:
            raise ValueError("Inconsistent feature count")
        return self._predict(samples)

    def loss(self, X, y):
        return self._loss(np.asarray(X), np.asarray(y))

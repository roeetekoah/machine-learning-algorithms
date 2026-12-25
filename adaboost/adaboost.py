"""AdaBoost with a weighted bootstrap sample for each learner."""

import numpy as np

from .classifier import Classifier, misclassification_error
from .decision_stump import DecisionStump


class AdaBoost(Classifier):
    """Train a series of classifiers, recording their votes and sampling weights."""

    def __init__(self, wl=DecisionStump, iterations=250):
        if not isinstance(iterations, int) or iterations <= 0:
            raise ValueError("The number of learners must be a positive integer")
        self.iterations_ = iterations
        self.wl_ = wl
        self.models_ = []
        self.weights_ = []
        self.D_ = []

    def fit(self, X, y):
        self.fitted_ = False
        self.models_.clear()
        self.weights_.clear()
        self.D_.clear()
        return super().fit(X, y)

    def get_dist(self, t: int):
        if t == -1:
            return self.D_[-1]

        return self.D_[t]

    def _fit_weak_learner(self, X: np.ndarray, y: np.ndarray, D: np.ndarray) -> tuple[Classifier, float]:
        n_samples, n_features = X.shape

        resampled_idxs = np.random.choice(np.arange(n_samples), size=n_samples, replace=True, p=D)
        x_resamp, y_resamp = X[resampled_idxs], y[resampled_idxs]

        model = self.wl_().fit(x_resamp, y_resamp)

        err = model.loss(x_resamp, y_resamp)
        err = np.clip(err, 1e-10, 1 - 1e-10)
        weight = 0.5 * np.log((1 - err) / err)

        return model, weight

    @staticmethod
    def calculate_next_dist_(X: np.ndarray, y: np.ndarray, D: np.ndarray, model_t: Classifier, weight_t: float) -> np.ndarray:
        pred_all = model_t.predict(X)

        next_D = D.copy()
        next_D *= np.exp(-weight_t * y * pred_all)
        next_D /= next_D.sum()

        return next_D

    def _fit(self, X: np.ndarray, y: np.ndarray) -> None:
        n = X.shape[0]
        self.D_.append(np.full(n, 1 / n))

        for k in range(self.iterations_):
            model_t, weight_t = self._fit_weak_learner(X, y, self.D_[-1])
            self.models_.append(model_t)
            self.weights_.append(weight_t)

            next_D = AdaBoost.calculate_next_dist_(X, y, self.D_[-1], model_t, weight_t)
            self.D_.append(next_D)

    def _predict(self, X):
        return self.partial_predict(X, len(self.models_))

    def _loss(self, X: np.ndarray, y: np.ndarray) -> float:
        return self.partial_loss(X, y, len(self.models_))

    def partial_predict(self, X: np.ndarray, T: int) -> np.ndarray:
        if not self.fitted_ or any(not model.fitted_ for model in self.models_):
            raise AttributeError("Not fitted properly")

        if not 1 <= T <= len(self.models_):
            raise ValueError("Choose a round between 1 and the number of fitted learners")
        X = np.asarray(X)
        weighted_votes = np.zeros(X.shape[0], dtype=float)
        for t in range(T):
            weighted_votes += self.weights_[t] * self.models_[t].predict(X)

        return np.sign(weighted_votes)

    def partial_loss(self, X: np.ndarray, y: np.ndarray, T: int) -> float:
        y_partial_pred = self.partial_predict(X, T)
        return misclassification_error(np.asarray(y), y_partial_pred)

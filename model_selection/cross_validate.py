from typing import Tuple
import numpy as np
from .base_estimator import BaseEstimator


def cross_validate(estimator: BaseEstimator, X: np.ndarray, y: np.ndarray, cv: int = 5) -> Tuple[float, float]:
    """
    Evaluate metric by cross-validation for given estimator

    Parameters
    ----------
    estimator: BaseEstimator
        Initialized estimator to use for fitting the data. Has functions: fit, predict, loss

    X: ndarray of shape (n_samples, n_features)
       Input data to fit

    y: ndarray of shape (n_samples, )
       Responses of input data to fit to

    cv: int
        Specify the number of folds.

    Returns
    -------
    train_score: float
        Average train score over folds

    validation_score: float
        Average validation score over folds
    """
    if not 2 <= cv <= len(X):
        raise ValueError("Choose between two and n folds.")
    scores = []
    for val in np.array_split(np.arange(len(X)), cv):
        train = np.ones(len(X), dtype=bool)
        train[val] = False
        estimator.fit(X[train], y[train])
        scores.append((estimator.loss(X[train], y[train]), estimator.loss(X[val], y[val])))
    return tuple(map(float, np.mean(scores, axis=0)))

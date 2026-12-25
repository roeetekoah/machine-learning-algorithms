"""Fit a one-feature split by scanning cumulative misclassification counts."""

import numpy as np

from .classifier import Classifier, misclassification_error


class DecisionStump(Classifier):
    """Return sign_ for feature j_ at or above threshold_, and its opposite below."""

    def _fit(self, X: np.ndarray, y: np.ndarray) -> None:
        n_samples, n_features = X.shape
        best_err = np.inf

        for sign in (+1, -1):
            for feat_col in range(n_features):
                threshold, err = self._find_threshold(X[:, feat_col], y, sign)
                if err >= best_err:
                    continue

                best_err = err
                self.threshold_, self.j_, self.sign_ = threshold, feat_col, sign

    def _predict(self, X: np.ndarray) -> np.ndarray:
        if not self.fitted_:
            raise AttributeError("Decision stump not fitted yet")

        feature_vals = X[:, self.j_]
        right_side = feature_vals >= self.threshold_

        y_pred = np.empty(X.shape[0], dtype=int)
        y_pred[right_side] = self.sign_
        y_pred[~right_side] = -self.sign_

        return y_pred

    def _find_threshold(self, values: np.ndarray, labels: np.ndarray, sign: int) -> tuple[float, float]:
        order = np.argsort(values)
        v_sorted = values[order]
        y_sorted = labels[order]

        pos = (y_sorted == sign).astype(int)
        neg = 1 - pos
        cum_pos = np.cumsum(pos)
        cum_neg = np.cumsum(neg)

        tot_neg = cum_neg[-1]
        errors = cum_pos[:-1] + (tot_neg - cum_neg[:-1])

        min_err = errors.min()
        tie_idxs = np.where(errors == min_err)[0]  # all indices with minimal error
        best_idx = tie_idxs[len(tie_idxs) // 2]  # take the *middle* one
        best_thr = 0.5 * (v_sorted[best_idx] + v_sorted[best_idx + 1])

        return float(best_thr), float(min_err)

    def _loss(self, X: np.ndarray, y: np.ndarray) -> float:
        return misclassification_error(y, self.predict(X))

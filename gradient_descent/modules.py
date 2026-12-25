"""Two scalar objectives over a real vector."""

import numpy as np


class VectorObjective:
    def __init__(self, weights):
        self.weights = np.array(weights, dtype=float, copy=True)
        if self.weights.ndim != 1 or self.weights.size == 0:
            raise ValueError("Expected a nonempty vector")
        if not np.isfinite(self.weights).all():
            raise ValueError("Weights must be finite")


class L2(VectorObjective):
    """Squared Euclidean norm."""

    def compute_output(self, **kwargs) -> np.ndarray:
        l2 = np.sum(self.weights ** 2)
        return np.array([l2])

    def compute_jacobian(self, **kwargs) -> np.ndarray:
        return 2 * self.weights


class L1(VectorObjective):
    """Sum of absolute values, with subgradient zero at the origin."""

    def compute_output(self, **kwargs) -> np.ndarray:
        return np.array([np.sum(np.abs(self.weights))])

    def compute_jacobian(self, **kwargs) -> np.ndarray:
        # for any wi = 0 will return 0, which is a valid subgradient
        return np.sign(self.weights)

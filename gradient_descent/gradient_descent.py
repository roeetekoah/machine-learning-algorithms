"""Gradient descent with iterate history and user-defined step sizes."""

import numpy as np

from .learning_rate import FixedLR

OUTPUT_VECTOR_TYPE = ("last", "best", "average")


def _ignore(**kwargs):
    return None


class GradientDescent:
    """Iterate until the step length falls below tol or the update budget runs out."""

    _NO_PREVIOUS = np.array([np.inf])

    def __init__(self, learning_rate=FixedLR(1e-3), tol=1e-5, max_iter=1000,
                 out_type="last", callback=_ignore):
        if out_type not in OUTPUT_VECTOR_TYPE:
            raise ValueError(f"Expected one of {OUTPUT_VECTOR_TYPE}")
        if tol < 0 or not isinstance(max_iter, int) or max_iter < 0:
            raise ValueError("Step tolerance and iteration budget must be nonnegative")
        self.t_, self.res_t_, self.vals_t_ = None, None, None
        self.max_iter_, self.tol_ = max_iter, tol
        self.learning_rate_, self.out_type_ = learning_rate, out_type
        self.callback_ = callback

    @property
    def fitted_(self):
        return self.t_ is not None and self.res_t_ is not None

    @property
    def cur(self):
        if not self.fitted_ or len(self.res_t_) == 0:
            raise ValueError("not fitted")

        return self.res_t_[-1]

    @property
    def prev(self):
        if not self.fitted_ or len(self.res_t_) < 2:
            return GradientDescent._NO_PREVIOUS

        return self.res_t_[-2]

    @property
    def delta_(self):
        if not self.fitted_ or len(self.res_t_) < 2:
            return np.inf

        return np.linalg.norm(self.cur - self.prev)

    @property
    def keep_going_(self) -> bool:
        if not self.fitted_:
            return True

        if self.t_ >= self.max_iter_ or self.delta_ < self.tol_:
            return False

        return True

    @property
    def averaged(self):
        if not self.fitted_:
            raise ValueError("not fitted")

        return np.mean(self.res_t_, axis=0)

    @property
    def best(self):
        if not self.fitted_:
            raise ValueError("not fitted")

        best_idx = np.argmin(self.vals_t_)
        return self.res_t_[best_idx].copy()

    @property
    def last(self):
        if not self.fitted_:
            raise ValueError("not fitted")

        return self.res_t_[-1].copy()

    @property
    def lr_t_(self) -> float:
        return self.learning_rate_.lr_step(t=self.t_)

    @property
    def out_vec(self):
        outvec_map = {
            'last': self.last,
            'best': self.best,
            'average': self.averaged,
        }

        if self.out_type_ not in OUTPUT_VECTOR_TYPE:
            raise ValueError("out_type not supported")

        return outvec_map[self.out_type_]

    def fit(self, f, X=None, y=None):
        self.t_ = 0
        self.res_t_ = [f.weights.copy()]
        self.vals_t_ = [f.compute_output(X=X, y=y).item()]

        while self.keep_going_:
            v_t = f.compute_jacobian(X=X, y=y)
            f.weights -= self.lr_t_ * v_t

            self.res_t_.append(f.weights.copy())
            self.vals_t_.append(f.compute_output(X=X, y=y).item())

            self.callback_(
                solver=self,
                weights=f.weights,
                val=self.vals_t_[-1],
                grad=v_t,
                t=self.t_,
                eta=self.lr_t_,
                delta=self.delta_
            )

            self.t_ += 1

        return self.out_vec

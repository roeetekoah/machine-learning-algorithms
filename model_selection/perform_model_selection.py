import numpy as np
from sklearn import datasets
import matplotlib.pyplot as plt
from typing import List, Tuple
import matplotlib.gridspec as gridspec

from .cross_validate import cross_validate
from .estimators import RidgeRegression, Lasso, LinearRegression

SEED = 0
FOLDS = 5


def plot_ridge_vs_lasso(lams, lasso_errs, ridge_errs):
    lasso_lams, ridge_lams = lams
    lasso_train_errs, lasso_val_errs = lasso_errs
    ridge_train_errs, ridge_val_errs = ridge_errs



    fig = plt.figure(figsize=(14, 5))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1, 1, 0.3])

    # Ridge subplot (log scale)
    ax1 = fig.add_subplot(gs[0])
    ridge_train_line = ax1.plot(ridge_lams, ridge_train_errs, color='blue', label='Ridge Train Error')[0]
    ridge_val_line = ax1.plot(ridge_lams, ridge_val_errs, color='orange', label='Ridge Validation Error')[0]
    ax1.set_xscale('log')
    ax1.set_title("Ridge Regression (Train and Validation Error vs Î»)")
    ax1.set_xlabel(r"$\lambda$")
    ax1.set_ylabel("Error")

    # Lasso subplot (linear scale)
    ax2 = fig.add_subplot(gs[1])
    lasso_train_line = ax2.plot(lasso_lams, lasso_train_errs, color='green', label='Lasso Train Error')[0]
    lasso_val_line = ax2.plot(lasso_lams, lasso_val_errs, color='red', label='Lasso Validation Error')[0]
    ax2.set_title("Lasso Regression (Train and Validation Error vs Î»)")
    ax2.set_xlabel(r"$\lambda$")

    # Legend-only axis
    ax_legend = fig.add_subplot(gs[2])
    ax_legend.axis('off')

    # Combine all legend handles and labels
    handles = [ridge_train_line, ridge_val_line, lasso_train_line, lasso_val_line]
    labels = [line.get_label() for line in handles]
    ax_legend.legend(handles, labels, loc='center', frameon=False)

    # Layout
    plt.tight_layout()
    plt.show()


def split_train_test(X: np.ndarray, y: np.ndarray, n_train: int):
    perm = np.random.permutation(len(X))
    X_shuffled, y_shuffled = X[perm], y[perm]

    X_train, X_test = X_shuffled[:n_train], X_shuffled[n_train:]
    y_train, y_test = y_shuffled[:n_train], y_shuffled[n_train:]

    return X_train, y_train, X_test, y_test


def fit_hyperparameter(X: np.ndarray, y: np.ndarray, estimator, folds: int, lams: np.ndarray,
                       include_intercept: bool) -> Tuple[List[float], List[float]]:
    t_errs, v_errs = [], []
    for lam in lams:
        model = estimator(lam, include_intercept)
        train_err, validation_err = cross_validate(model, X, y, folds)
        t_errs.append(train_err)
        v_errs.append(validation_err)

    return t_errs, v_errs

def best_plots(X_train: np.ndarray, y_train: np.ndarray, X_test, y_test, ridge_lam, lasso_lam):
    models = {
        "Least Squares (OLS)": LinearRegression(),
        f"Best Î» Ridge (Î»={ridge_lam:.4f})": RidgeRegression(lam=ridge_lam),
        f"Best Î» Lasso (Î»={lasso_lam:.4f})": Lasso(alpha=lasso_lam)
    }

    mses = []
    for model in models.values():
        model.fit(X_train, y_train)
        mses.append(model.loss(X_test, y_test))

    plt.figure(figsize=(7, 5))
    bars = plt.bar(models.keys(), mses, color=["gray", "blue", "green"])
    plt.ylim(top=max(mses) * 1.15)
    plt.ylabel("Training Mean Squared Error")
    plt.title("Training Error Comparison")
    plt.xticks(rotation=15)
    plt.tight_layout()

    for bar, mse in zip(bars, mses):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 50,
                 f"{mse:.2f}", ha='center', va='bottom')

    plt.show()


def select_regularization_parameter(n_samples: int = 50, n_evaluations: int = 500):
    """
    Using sklearn's diabetes dataset use cross-validation to select the best fitting regularization parameter
    values for Ridge and Lasso regressions

    Parameters
    ----------
    n_samples: int, default=50
        Number of samples to generate

    n_evaluations: int, default = 500
        Number of regularization parameter values to evaluate for each of the algorithms
    """
    folds = FOLDS

    # Question 1 - Load diabetes dataset and split into training and testing portions
    X, y = datasets.load_diabetes(return_X_y=True)
    X_train, y_train, X_test, y_test = split_train_test(X, y, n_samples)

    # Question 2 - Perform Cross Validation for different values of the regularization parameter for Ridge and
    # Lasso regressions
    lasso_lams = np.linspace(1e-2, 2, n_evaluations)
    lasso_t_errs, lasso_v_errs = fit_hyperparameter(X_train, y_train, Lasso, folds, lasso_lams, True)

    ridge_lams = np.logspace(-4, 3, n_evaluations)
    ridge_t_errs, ridge_v_errs = fit_hyperparameter(X_train, y_train, RidgeRegression, folds, ridge_lams, True)

    plot_ridge_vs_lasso((lasso_lams, ridge_lams), (lasso_t_errs, lasso_v_errs), (ridge_t_errs, ridge_v_errs))

    # Question 3 - Compare best Ridge model, best Lasso model and Least Squares model
    best_ridge, best_lasso = np.argmin(ridge_v_errs), np.argmin(lasso_v_errs)
    best_ridge_lam, best_lasso_lam = ridge_lams[best_ridge], lasso_lams[best_lasso]
    best_plots(X_train, y_train, X_test, y_test, best_ridge_lam, best_lasso_lam)


if __name__ == '__main__':
    np.random.seed(SEED)
    select_regularization_parameter()

import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.datasets import make_moons, make_circles
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


TEST = 0.2

MEAN = [0, 0]
COVARIANCE_MATRIX = [[1, 0.5], [0.5, 1]]
true_w = np.array([0.6, 0.4])

legend_elements = [
    Line2D([0], [0], marker='o', color='blue', label='Correct +1', markersize=2),
    Line2D([0], [0], marker='o', color='red', label='Correct -1', markersize=2),
    Line2D([0], [0], marker='x', color='blue', label='Wrong +1', markersize=2),
    Line2D([0], [0], marker='x', color='red', label='Wrong -1', markersize=2),
    Line2D([0], [0], linestyle='--', color='k', label='True boundary', markersize=2),
    Line2D([0], [0], linestyle='-', color='g', label='SVM boundary', markersize=2),
    Line2D([0], [0], linestyle='--', color='g', label='Margins')
]

def generate_dataset(m, mean=MEAN, cov=COVARIANCE_MATRIX):
    while True:
        x = np.random.multivariate_normal(mean, cov, (m,))
        y = np.sign(x @ true_w)
        y[y == 0] = 1
        if np.sum(y == 1) > 0 and np.sum(y == -1) > 0:
            break

    return x, y

def make_gaussians():
    # Generate samples
    X1 = np.random.multivariate_normal([-1, -1], [[0.5, 0.2], [0.2, 0.5]], 200)
    X2 = np.random.multivariate_normal([1, 1], [[0.5, 0.2], [0.2, 0.5]], 200)

    # Combine
    X = np.vstack((X1, X2))
    y = np.array([0] * 200 + [1] * 200)

    return X, y

def plot_dummy_svm(X, y, model, C, save_path=None, show_margins=True):
    m = X.shape[0]

    model.fit(X, y)

    y_pred = model.predict(X)
    acc = model.score(X, y)

    fig, ax = plt.subplots(figsize=(4, 4))

    c_mask = (y == y_pred)
    w_mask = ~c_mask

    # Color by true label
    colors = np.where(y == 1, 'blue', 'red')
    ax.scatter(X[c_mask, 0], X[c_mask, 1], c=colors[c_mask], marker='o', alpha=0.5, edgecolor='k', linewidth=0.3, s=20)
    ax.scatter(X[w_mask, 0], X[w_mask, 1], c=colors[w_mask], marker='x', alpha=0.5, s=20)

    # Plot the true decision boundary: <x, [0.6, 0.4]> = 0 ⇒ x2 = -(0.6/0.4)x1
    x_vals = np.linspace(X[:, 0].min() - 0.2, X[:, 0].max() + 0.2, 200)
    y_true_boundary = -(0.6 / 0.4) * x_vals
    ax.plot(x_vals, y_true_boundary, 'k--', linewidth=0.8, label='True boundary')

    # Plot SVM decision boundary and margins (only valid for linear kernel)
    w = model.coef_[0]
    b = model.intercept_[0]

    # Decision boundary: w1*x + w2*y + b = 0 ⇒ y = -(w1*x + b)/w2
    y_center = -(w[0] * x_vals + b) / w[1]
    ax.plot(x_vals, y_center, 'g-', linewidth=0.8, label='SVM boundary')

    if show_margins:
        y_margin_up = -(w[0] * x_vals + b - 1) / w[1]
        y_margin_down = -(w[0] * x_vals + b + 1) / w[1]
        ax.plot(x_vals, y_margin_up, 'g--', linewidth=0.5)
        ax.plot(x_vals, y_margin_down, 'g--', linewidth=0.5)
        ax.fill_between(x_vals, y_margin_down, y_margin_up, color='green', alpha=0.1)

    ax.set_title(f"True vs Predicted (m={m}, C={C}, Score: {acc:.2f})", fontsize=10)
    ax.legend(handles=legend_elements, loc='best', fontsize=4)
    plt.tight_layout()

    if save_path:
        plt.savefig(os.path.join(save_path, f"svm_m{m}_C{C}.png"), dpi=300)
        return

    plt.show()

class ModelContainer:
    def __init__(self, model, X, y, data_name, model_name, plot_callback):
        self.model = model
        self._data_name = data_name
        self._model_name = model_name
        self._plot_callback = plot_callback

        self.X = X
        self.y = y

        self._X_train = None
        self._X_test = None
        self._y_train = None
        self._y_test = None

        self._split = False
        self._fitted = False
        self._predicted = False

    def split(self):
        self._X_train, self._X_test, self._y_train, self._y_test = (
            train_test_split(self.X, self.y, test_size=TEST, random_state=42))

        self._split = True

    def fit(self):
        if not self._split:
            self.split()

        self.model.fit(self.X_train, self.y_train)
        self._fitted = True

    def predict(self, X):
        if not self._fitted:
            self.fit()

        return self.model.predict(X)

    @property
    def X_train(self):
        if not self._split:
            self.split()

        return self._X_train

    @property
    def X_test(self):
        if not self._split:
            self.split()

        return self._X_test

    @property
    def y_train(self):
        if not self._split:
            self.split()

        return self._y_train

    @property
    def y_test(self):
        if not self._split:
            self.split()

        return self._y_test

    @property
    def score(self):
        if not self._fitted:
            self.fit()

        return accuracy_score(self.y_test, self.predict(self.X_test))

    @property
    def data_name(self):
        return self._data_name

    @property
    def model_name(self):
        return self._model_name

    @property
    def plot_callback(self):
        return self._plot_callback

def svm(c=0.2):   # lambda = 5 -> C = 1/lambda = 0.2
    return SVC(kernel='linear', C=c)

def decision_tree(depth=7):
    return DecisionTreeClassifier(max_depth=depth)

def knn(k=5):
    return KNeighborsClassifier(n_neighbors=k)

def plot_decision_regions(c: ModelContainer, ax):
    # Define a dense grid around the data
    x_min, x_max = c.X[:, 0].min() - 0.2, c.X[:, 0].max() + 0.2
    y_min, y_max = c.X[:, 1].min() - 0.2, c.X[:, 1].max() + 0.2

    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 300),
                         np.linspace(y_min, y_max, 300))

    grid = np.c_[xx.ravel(), yy.ravel()]
    Z = c.model.predict(grid).reshape(xx.shape)

    # Fill background according to class
    ax.contourf(xx, yy, Z, levels=[-1, 0, 1], colors=['red', 'blue'], alpha=0.1, antialiased=True)

def plot_model(c: ModelContainer, save_path=None, dpi=300):
    c.split()
    c.fit()

    fig, ax = plt.subplots(figsize=(5, 5))

    # Train Data
    ax.scatter(c.X_train[:, 0], c.X_train[:, 1],
               c=np.where(c.y_train == 1, 'blue', 'red'),
               marker='o',
               s=10,
               linewidth=0.5,
               label=None)

    # Test data
    ax.scatter(c.X_test[:, 0], c.X_test[:, 1],
               c=np.where(c.y_test == 1, 'blue', 'red'),
               marker='*',
               s=10,
               linewidth=0.5,
               label=None)

    c.plot_callback(c, ax)

    ax.set_title(f"{c.model_name} Over {c.data_name} Dataset (Accuracy: {c.score:.2f})")

    legend_elements = [
        Line2D([0], [0], marker='o', color='w', label='Train point',
               markerfacecolor='gray', markeredgecolor='k', markersize=4),
        Line2D([0], [0], marker='*', color='w', label='Test point',
               markeredgecolor='k', markersize=4, linewidth=1.5),
        Line2D([0], [0], marker='o', color='blue', label='Label: +1',
               markerfacecolor='blue', markeredgecolor='k', markersize=4),
        Line2D([0], [0], marker='o', color='red', label='Label: -1',
               markerfacecolor='red', markeredgecolor='k', markersize=4),
    ]
    ax.legend(handles=legend_elements, loc='best', fontsize=8)

    plt.tight_layout()
    if save_path is None:
        plt.show()
        return

    if not os.path.exists(save_path):
        os.makedirs(save_path)

    plt.savefig(os.path.join(save_path, f"{c.data_name}_{c.model_name.replace(' ', '_')}.png"), dpi=dpi)

def plot_models(X, y, data_name, save_path):
    models = {
        "SVM": (svm, plot_decision_regions),
        "Decision Tree": (decision_tree, plot_decision_regions),
        "KNN": (knn, plot_decision_regions)
    }

    for name, (generator, plot_callback) in models.items():
        model_container = ModelContainer(generator(), X, y, data_name, name, plot_callback)
        plot_model(model_container, save_path)



def practical_1_runner(save_path=None):
    samples_count = [5, 10, 20, 100]
    regs = [0.1, 1, 5, 10, 100]

    for m in samples_count:
        X, y = generate_dataset(m)
        for reg in regs:
            model = SVC(kernel='linear', C=reg)
            plot_dummy_svm(X, y, model, reg, save_path)

    return

def practical_2_runner(save_path=None):
    X_moons, y_moons = make_moons(n_samples=200, noise=0.2, random_state=42)
    X_circles, y_circles = make_circles(n_samples=200, noise=0.1, random_state=42)
    X_gaussians, y_gaussians = make_gaussians()

    plot_models(X_moons, y_moons, "Moons", save_path)
    plot_models(X_circles, y_circles, "Circles", save_path)
    plot_models(X_gaussians, y_gaussians, "Gaussians", save_path)


if __name__ == "__main__":
    path = None
    practical_1_runner(save_path=path)
    practical_2_runner(save_path=path)

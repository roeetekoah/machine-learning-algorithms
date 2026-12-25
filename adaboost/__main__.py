"""Reproduce the two circular decision-boundary experiments."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import AdaBoost


def circle(n, noise):
    points = np.random.uniform(-1, 1, size=(n, 2))
    labels = np.where(np.sum(points ** 2, axis=1) < 0.25, -1, 1)
    # Match the original experiment. Each index drawn is flipped only once.
    flips = np.random.choice(n, int(noise * n), replace=True)
    labels[np.unique(flips)] *= -1
    return points, labels


def error_curve(model, X, y):
    votes = np.zeros(len(y))
    errors = []
    for stump, weight in zip(model.models_, model.weights_):
        votes += weight * stump.predict(X)
        errors.append(float(np.mean(np.sign(votes) != y)))
    return errors


def experiment(noise):
    X, y = circle(5000, noise)
    test_X, test_y = circle(500, noise)
    model = AdaBoost(iterations=250).fit(X, y)
    return {
        "train": np.column_stack((X, y)).tolist(),
        "test": np.column_stack((test_X, test_y)).tolist(),
        "stumps": [
            [stump.j_, stump.threshold_, stump.sign_, float(weight)]
            for stump, weight in zip(model.models_, model.weights_)
        ],
        "trainError": error_curve(model, X, y),
        "testError": error_curve(model, test_X, test_y),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Optional JSON file of data, stumps and error curves")
    args = parser.parse_args()
    np.random.seed(123)
    runs = {}
    print("Run       Round    Train error    Test error")
    for name, noise in (("clean", 0), ("noisy", 0.4)):
        runs[name] = data = experiment(noise)
        for t in (5, 50, 100, 250):
            train_error = data["trainError"][t - 1]
            test_error = data["testError"][t - 1]
            print(f"{name:<8} {t:>6}    {train_error:>11.2%}    {test_error:>10.2%}")
    if args.output:
        args.output.write_text(json.dumps(runs), encoding="utf-8")


if __name__ == "__main__":
    main()

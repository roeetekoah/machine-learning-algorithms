# Machine learning algorithms

How well can a collection of straight cuts approximate a circle? When does a gradient step take you straight past the minimum? I implemented these experiments in NumPy as part of my machine learning coursework at the Hebrew University of Jerusalem.

[Model selection](model_selection/) adds polynomial fits, classifier boundaries and regularization paths.

## Run the experiments

Use Python 3.10 or newer. Boosting and descent generate their own inputs.

```sh
python -m pip install -r requirements.txt
python -m adaboost
python -m gradient_descent
python -m model_selection examples.json
python -m unittest discover -s tests -v
```

## Boosting with decision stumps

A [decision stump](adaboost/decision_stump.py) sorts each feature and scans cumulative error counts for both split directions. [AdaBoost](adaboost/adaboost.py) draws a weighted bootstrap sample each round, fits a stump and computes its vote from the error on that sample. It updates the sampling weights on the full training set. The ensemble keeps every distribution and supports predictions after any number of rounds.

The [experiment](adaboost/__main__.py) labels points by whether they fall inside a circle of radius 0.5. Each run uses 5,000 training points and 500 test points.

| Test error | 5 stumps | 50 stumps | 100 stumps | 250 stumps |
| --- | ---: | ---: | ---: | ---: |
| Clean | 24.6% | 3.2% | 2.4% | 1.4% |
| Noisy | 39.6% | 33.8% | 36.6% | 35.8% |

The noisy run draws a new sample and perturbs both training and test labels. It draws 40 indices per 100 points with replacement and flips each selected label once, so about a third of labels change. The original stump search also considers cuts between tied values. Such a cut can score differently when evaluated as a numeric threshold.

Run `python -m adaboost --output training-runs.json` to export the points, fitted stumps and error curves. The runs share a single random stream seeded with 123. The output matches the portfolio data with NumPy 2.4.4.

## Gradient descent

The [solver](gradient_descent/gradient_descent.py) records each iterate and loss, accepts [fixed or exponentially decaying steps](gradient_descent/learning_rate.py), and can return the final, best or average iterate. A callback exposes the gradient and step length after each update.

For the [squared Euclidean norm](gradient_descent/modules.py), each update multiplies the current vector by $1-2\eta$. At $\eta=0.1$, the step length falls below $10^{-5}$ after 48 updates. At $\eta=1$, the vector flips sign indefinitely and the loss stays constant. The [same experiment](gradient_descent/__main__.py) on the absolute-value sum uses the sign of each coordinate as a subgradient. A fixed step can keep crossing zero.

## Source

I kept the numerical methods from my submitted implementations. This standalone version replaces the course framework with small interfaces and adds command-line experiments and regression tests. The original course templates, plotting utilities and assignment material are excluded.

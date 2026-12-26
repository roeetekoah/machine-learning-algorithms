# Model selection

How much freedom should a model have? Three experiments make that question visible in different ways.

* **Regression.** I built a least-squares solver with the Moore–Penrose inverse. Feeding it powers of the same input fits a polynomial. The website uses a new noisy sine sample to show what happens between observations.
* **Classification.** On two interleaving moons, the linear SVM can only draw one straight boundary. The tree makes axis-aligned cuts, while nearest neighbors follow the local votes. I used scikit-learn for the classifiers and wrote the comparisons. The plotting script also includes rings and Gaussian clusters.
* **Regularization.** I implemented Ridge with the intercept excluded from the penalty, then compared it with scikit-learn’s Lasso. Five-fold validation selects the penalty separately for each model on the same 50 training examples from the bundled diabetes regression dataset. Ridge and Lasso use different loss normalizations, so their penalty scales differ.

Run from the repository root with Python 3.10 or later.

    python -m pip install -r requirements.txt
    python -m model_selection examples.json
    python -m model_selection.classifiers
    python -m model_selection.perform_model_selection

The first command after installation exports the fitted curves, classifier boundaries and coefficient paths used by the interactive gallery. The exporter fixes tree tie-breaking and retains the minimum validation error from each full sweep. The next two commands open the coursework figures.

Adapted from my three Intro to Machine Learning submissions at Hebrew University. The estimator interface and exercise scaffolding came from the course. The public edition uses package-relative imports, supports uneven fold sizes and fixes coefficient handling when the intercept is disabled. The original medical feature rows stay out of the export.

"""Classical machine-learning baselines, reproducing the published reference points.

Xiao, Rasul and Vollgraf released Fashion-MNIST together with a benchmark table
of 129 scikit-learn configurations. Re-running the strongest families here does
two things: it verifies that our data pipeline reproduces known numbers (if our
logistic regression landed far from their 0.842, something in the pipeline would
be wrong), and it sets the bar that the deep models must clear to justify
themselves.

    python scripts/02_run_baselines.py

Runtime is dominated by the SVM, which is why it is fitted on a stratified
subsample - documented in the results file rather than hidden.
"""

from __future__ import annotations

import time

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from fashionsense import config, data, metrics, utils

#: Accuracies published in Table 1 of Xiao et al. (2017) for the nearest
#: equivalent configuration, used as the external reference point.
PUBLISHED_ACCURACY = {
    "LogisticRegression": 0.842,
    "KNeighbors(k=5)": 0.860,
    "RandomForest(200)": 0.873,
    "SVC(rbf)": 0.897,
}

#: The SVM is O(n^2) in the number of training samples; 15 000 keeps it minutes
#: rather than hours, at a small and clearly stated cost in accuracy.
SVM_TRAIN_SUBSAMPLE = 15_000


def build_matrices() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Flatten images to [0, 1] vectors, using the same split as the deep models."""
    train_images, train_labels, test_images, test_labels = data.load_raw_arrays()
    train_positions, _ = data.stratified_split(train_labels)

    x_train = train_images[train_positions].reshape(len(train_positions), -1) / 255.0
    y_train = train_labels[train_positions]
    x_test = test_images.reshape(len(test_images), -1) / 255.0
    return x_train.astype(np.float32), y_train, x_test.astype(np.float32), test_labels


def main() -> None:
    config.ensure_directories()
    utils.set_seed(config.SEED)

    x_train, y_train, x_test, y_test = build_matrices()
    print(f"Training matrix: {x_train.shape}, test matrix: {x_test.shape}")

    estimators = {
        "LogisticRegression": (
            LogisticRegression(max_iter=200, n_jobs=-1, C=0.1),
            None,
        ),
        "KNeighbors(k=5)": (
            KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
            None,
        ),
        "RandomForest(200)": (
            RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=config.SEED),
            None,
        ),
        "SVC(rbf)": (
            SVC(kernel="rbf", C=10.0, gamma="scale"),
            SVM_TRAIN_SUBSAMPLE,
        ),
    }

    results = {}
    for name, (estimator, subsample) in estimators.items():
        if subsample is not None:
            positions = data.stratified_subsample(y_train, subsample // config.N_FINE, seed=config.SEED)
            fit_x, fit_y = x_train[positions], y_train[positions]
        else:
            fit_x, fit_y = x_train, y_train

        print(f"\nFitting {name} on {len(fit_y)} samples...")
        start = time.perf_counter()
        estimator.fit(fit_x, fit_y)
        fit_seconds = time.perf_counter() - start

        predictions = estimator.predict(x_test)
        results[name] = {
            "accuracy": metrics.accuracy(y_test, predictions),
            "macro_f1": metrics.macro_f1(y_test, predictions),
            "coarse_accuracy": metrics.coarse_accuracy(y_test, predictions),
            "cost_per_1000": metrics.mistagging_cost(y_test, predictions),
            "n_train": int(len(fit_y)),
            "fit_seconds": fit_seconds,
            "published_accuracy": PUBLISHED_ACCURACY.get(name),
        }
        # Cached so the notebook can run McNemar tests against the deep models.
        np.savez_compressed(
            config.PREDICTIONS_DIR / f"baseline_{name}.npz",
            predictions=predictions,
            targets=y_test,
        )

        published = results[name]["published_accuracy"]
        delta = f", published {published:.3f}" if published else ""
        print(
            f"  accuracy {results[name]['accuracy']:.4f}{delta}  "
            f"({utils.format_seconds(fit_seconds)})"
        )

    utils.save_json(
        {
            "note": (
                "Reference accuracies are the nearest equivalent configuration from "
                "Table 1 of Xiao et al. (2017), arXiv:1708.07747."
            ),
            "svm_subsample": SVM_TRAIN_SUBSAMPLE,
            "results": results,
        },
        config.RESULTS_DIR / "baselines.json",
    )
    print(f"\nWritten to {config.RESULTS_DIR / 'baselines.json'}")


if __name__ == "__main__":
    main()

"""Classification metrics, including the catalogue-specific cost metric.

The standard metrics are implemented directly rather than imported, and the unit
tests assert that each one agrees with the corresponding scikit-learn reference
implementation. That gives the report metrics that are both transparent (the
reader can see exactly what was computed) and verified.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import config


def _as_int_array(values: np.ndarray) -> np.ndarray:
    return np.asarray(values).astype(np.int64).ravel()


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Fraction of correctly classified items."""
    y_true, y_pred = _as_int_array(y_true), _as_int_array(y_pred)
    if y_true.size == 0:
        raise ValueError("cannot compute accuracy on an empty array")
    return float((y_true == y_pred).mean())


def confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = config.N_FINE
) -> np.ndarray:
    """Counts of ``(true, predicted)`` pairs as an ``(n_classes, n_classes)`` matrix."""
    y_true, y_pred = _as_int_array(y_true), _as_int_array(y_pred)
    flat = np.bincount(y_true * n_classes + y_pred, minlength=n_classes**2)
    return flat.reshape(n_classes, n_classes)


@dataclass
class PerClassScores:
    """Precision, recall, F1 and support for each class."""

    precision: np.ndarray
    recall: np.ndarray
    f1: np.ndarray
    support: np.ndarray

    def macro_f1(self) -> float:
        return float(self.f1.mean())

    def as_rows(self, class_names: tuple[str, ...] = config.FINE_CLASSES) -> list[dict]:
        """Rows ready to be turned into a results table."""
        return [
            {
                "class": class_names[index],
                "precision": float(self.precision[index]),
                "recall": float(self.recall[index]),
                "f1": float(self.f1[index]),
                "support": int(self.support[index]),
            }
            for index in range(len(class_names))
        ]


def per_class_scores(
    y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = config.N_FINE
) -> PerClassScores:
    """Per-class precision/recall/F1, with 0 substituted for undefined ratios."""
    matrix = confusion_matrix(y_true, y_pred, n_classes)
    true_positive = np.diag(matrix).astype(np.float64)
    predicted_positive = matrix.sum(axis=0).astype(np.float64)
    actual_positive = matrix.sum(axis=1).astype(np.float64)

    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(predicted_positive > 0, true_positive / predicted_positive, 0.0)
        recall = np.where(actual_positive > 0, true_positive / actual_positive, 0.0)
        denominator = precision + recall
        f1 = np.where(denominator > 0, 2 * precision * recall / denominator, 0.0)

    return PerClassScores(precision, recall, f1, actual_positive.astype(np.int64))


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = config.N_FINE) -> float:
    """Unweighted mean of the per-class F1 scores."""
    return per_class_scores(y_true, y_pred, n_classes).macro_f1()


def top_k_accuracy(logits: np.ndarray, y_true: np.ndarray, k: int = 3) -> float:
    """Fraction of items whose true class is among the ``k`` highest-scoring ones.

    Relevant operationally: a catalogue tool that proposes three candidate
    categories for a human to confirm only fails when the truth is absent from
    all three.
    """
    logits = np.asarray(logits)
    y_true = _as_int_array(y_true)
    if k < 1 or k > logits.shape[1]:
        raise ValueError(f"k must lie in [1, {logits.shape[1]}]")
    top_k = np.argpartition(-logits, kth=k - 1, axis=1)[:, :k]
    return float((top_k == y_true[:, None]).any(axis=1).mean())


def softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable row-wise softmax."""
    logits = np.asarray(logits, dtype=np.float64)
    shifted = logits - logits.max(axis=1, keepdims=True)
    exponentiated = np.exp(shifted)
    return exponentiated / exponentiated.sum(axis=1, keepdims=True)


def expected_calibration_error(
    probabilities: np.ndarray, y_true: np.ndarray, n_bins: int = 15
) -> float:
    """Expected Calibration Error of the top-1 confidence (Guo et al., 2017).

    Items are bucketed by predicted confidence; the ECE is the support-weighted
    mean gap between the confidence and the accuracy inside each bucket. A model
    that says "90 % sure" should be right 90 % of the time - otherwise a
    confidence threshold cannot be used to decide which items skip human review.
    """
    probabilities = np.asarray(probabilities, dtype=np.float64)
    y_true = _as_int_array(y_true)

    confidence = probabilities.max(axis=1)
    predictions = probabilities.argmax(axis=1)
    correct = (predictions == y_true).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    error = 0.0
    for lower, upper in zip(edges[:-1], edges[1:]):
        in_bin = (confidence > lower) & (confidence <= upper)
        if not in_bin.any():
            continue
        weight = in_bin.mean()
        error += weight * abs(correct[in_bin].mean() - confidence[in_bin].mean())
    return float(error)


def reliability_curve(
    probabilities: np.ndarray, y_true: np.ndarray, n_bins: int = 15
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(mean_confidence, accuracy, weight)`` per confidence bucket."""
    probabilities = np.asarray(probabilities, dtype=np.float64)
    y_true = _as_int_array(y_true)
    confidence = probabilities.max(axis=1)
    correct = (probabilities.argmax(axis=1) == y_true).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    confidences, accuracies, weights = [], [], []
    for lower, upper in zip(edges[:-1], edges[1:]):
        in_bin = (confidence > lower) & (confidence <= upper)
        if not in_bin.any():
            continue
        confidences.append(confidence[in_bin].mean())
        accuracies.append(correct[in_bin].mean())
        weights.append(in_bin.mean())
    return np.array(confidences), np.array(accuracies), np.array(weights)


# --------------------------------------------------------------------------
# Catalogue-specific metrics
# --------------------------------------------------------------------------


def coarse_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Accuracy after projecting both labels onto the department taxonomy.

    Answers the question the merchandising team actually cares about: did the
    item at least reach the right department?
    """
    lookup = np.asarray(config.FINE_TO_COARSE)
    return accuracy(lookup[_as_int_array(y_true)], lookup[_as_int_array(y_pred)])


def mistagging_cost(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    cost_matrix: np.ndarray | None = None,
    per_items: int = 1000,
) -> float:
    """Expected mis-tagging cost per ``per_items`` catalogue entries.

    Uses the cost model defined in :mod:`fashionsense.config`: cross-department
    errors are five times as expensive as errors that keep the item inside the
    right department.
    """
    cost_matrix = config.build_cost_matrix() if cost_matrix is None else np.asarray(cost_matrix)
    y_true, y_pred = _as_int_array(y_true), _as_int_array(y_pred)
    return float(cost_matrix[y_true, y_pred].mean() * per_items)


def cross_department_error_rate(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Share of items sent to the wrong department entirely."""
    lookup = np.asarray(config.FINE_TO_COARSE)
    y_true, y_pred = _as_int_array(y_true), _as_int_array(y_pred)
    return float((lookup[y_true] != lookup[y_pred]).mean())


def automation_rate(
    probabilities: np.ndarray, y_true: np.ndarray, target_precision: float = 0.99
) -> dict[str, float]:
    """Largest share of the catalogue that can be auto-tagged at a target precision.

    The deployment question is not "what is the accuracy" but "how many items can
    skip human review while keeping the auto-tagged slice at least
    ``target_precision`` correct". We sweep the confidence threshold and return
    the most permissive one that still satisfies the constraint.
    """
    probabilities = np.asarray(probabilities, dtype=np.float64)
    y_true = _as_int_array(y_true)
    confidence = probabilities.max(axis=1)
    correct = (probabilities.argmax(axis=1) == y_true).astype(np.float64)

    order = np.argsort(-confidence)
    sorted_correct = correct[order]
    running_precision = np.cumsum(sorted_correct) / np.arange(1, len(sorted_correct) + 1)

    feasible = np.flatnonzero(running_precision >= target_precision)
    if feasible.size == 0:
        return {"coverage": 0.0, "threshold": 1.0, "precision": float("nan")}

    cut = feasible[-1]
    return {
        "coverage": float((cut + 1) / len(sorted_correct)),
        "threshold": float(confidence[order][cut]),
        "precision": float(running_precision[cut]),
    }


def summarise(logits: np.ndarray, y_true: np.ndarray) -> dict[str, float]:
    """Compute the full metric panel reported for every trained model."""
    logits = np.asarray(logits)
    probabilities = softmax(logits)
    y_pred = logits.argmax(axis=1)
    return {
        "accuracy": accuracy(y_true, y_pred),
        "macro_f1": macro_f1(y_true, y_pred),
        "top3_accuracy": top_k_accuracy(logits, y_true, k=3),
        "coarse_accuracy": coarse_accuracy(y_true, y_pred),
        "cross_department_error_rate": cross_department_error_rate(y_true, y_pred),
        "cost_per_1000": mistagging_cost(y_true, y_pred),
        "ece": expected_calibration_error(probabilities, y_true),
        "automation_coverage_at_99": automation_rate(probabilities, y_true, 0.99)["coverage"],
    }

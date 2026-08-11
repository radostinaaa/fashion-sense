"""Tests for the metric implementations.

Every standard metric is cross-checked against scikit-learn. That is the point:
the report can show a transparent implementation *and* claim that it computes
what the name promises, because an independent implementation agrees with it.
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn import metrics as sklearn_metrics

from fashionsense import config, metrics


@pytest.fixture()
def predictions(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Logits, derived predictions and targets with a realistic error pattern."""
    n_samples = 600
    targets = rng.integers(0, config.N_FINE, size=n_samples)
    logits = rng.normal(0.0, 1.0, size=(n_samples, config.N_FINE))
    # Push the true class up most of the time, so accuracy lands in a realistic band.
    boost = rng.normal(2.5, 1.0, size=n_samples)
    logits[np.arange(n_samples), targets] += boost
    return logits, logits.argmax(axis=1), targets


class TestAgainstScikitLearn:
    def test_accuracy_matches(self, predictions) -> None:
        _, predicted, targets = predictions
        assert metrics.accuracy(targets, predicted) == pytest.approx(
            sklearn_metrics.accuracy_score(targets, predicted)
        )

    def test_confusion_matrix_matches(self, predictions) -> None:
        _, predicted, targets = predictions
        expected = sklearn_metrics.confusion_matrix(
            targets, predicted, labels=range(config.N_FINE)
        )
        assert np.array_equal(metrics.confusion_matrix(targets, predicted), expected)

    def test_macro_f1_matches(self, predictions) -> None:
        _, predicted, targets = predictions
        expected = sklearn_metrics.f1_score(
            targets, predicted, average="macro", labels=range(config.N_FINE), zero_division=0
        )
        assert metrics.macro_f1(targets, predicted) == pytest.approx(expected)

    def test_per_class_scores_match(self, predictions) -> None:
        _, predicted, targets = predictions
        scores = metrics.per_class_scores(targets, predicted)
        expected_precision, expected_recall, expected_f1, expected_support = (
            sklearn_metrics.precision_recall_fscore_support(
                targets, predicted, labels=range(config.N_FINE), zero_division=0
            )
        )
        assert scores.precision == pytest.approx(expected_precision)
        assert scores.recall == pytest.approx(expected_recall)
        assert scores.f1 == pytest.approx(expected_f1)
        assert np.array_equal(scores.support, expected_support)

    def test_top_k_accuracy_matches(self, predictions) -> None:
        logits, _, targets = predictions
        expected = sklearn_metrics.top_k_accuracy_score(
            targets, logits, k=3, labels=range(config.N_FINE)
        )
        assert metrics.top_k_accuracy(logits, targets, k=3) == pytest.approx(expected)

    def test_softmax_matches_scipy(self, predictions) -> None:
        from scipy.special import softmax as scipy_softmax

        logits, _, _ = predictions
        assert metrics.softmax(logits) == pytest.approx(scipy_softmax(logits, axis=1))


class TestMetricProperties:
    def test_perfect_predictions_score_one(self, predictions) -> None:
        _, _, targets = predictions
        assert metrics.accuracy(targets, targets) == 1.0
        assert metrics.macro_f1(targets, targets) == pytest.approx(1.0)
        assert metrics.mistagging_cost(targets, targets) == 0.0

    def test_top_k_accuracy_is_monotone_in_k(self, predictions) -> None:
        logits, _, targets = predictions
        scores = [metrics.top_k_accuracy(logits, targets, k=k) for k in (1, 2, 3, 5)]
        assert scores == sorted(scores)
        assert metrics.top_k_accuracy(logits, targets, k=config.N_FINE) == 1.0

    def test_top_k_rejects_out_of_range_k(self, predictions) -> None:
        logits, _, targets = predictions
        with pytest.raises(ValueError):
            metrics.top_k_accuracy(logits, targets, k=0)
        with pytest.raises(ValueError):
            metrics.top_k_accuracy(logits, targets, k=config.N_FINE + 1)

    def test_accuracy_rejects_empty_input(self) -> None:
        with pytest.raises(ValueError):
            metrics.accuracy(np.array([]), np.array([]))


class TestCatalogueMetrics:
    def test_coarse_accuracy_is_at_least_fine_accuracy(self, predictions) -> None:
        _, predicted, targets = predictions
        assert metrics.coarse_accuracy(targets, predicted) >= metrics.accuracy(targets, predicted)

    def test_within_department_confusion_costs_less_than_cross_department(self) -> None:
        truth = np.array([6, 6])  # two shirts
        within = np.array([2, 2])  # predicted as pullovers: same department
        across = np.array([8, 8])  # predicted as bags: different department

        assert metrics.mistagging_cost(truth, within) < metrics.mistagging_cost(truth, across)
        assert metrics.cross_department_error_rate(truth, within) == 0.0
        assert metrics.cross_department_error_rate(truth, across) == 1.0

    def test_cost_scales_linearly_with_the_reporting_unit(self, predictions) -> None:
        _, predicted, targets = predictions
        per_1000 = metrics.mistagging_cost(targets, predicted, per_items=1000)
        per_100 = metrics.mistagging_cost(targets, predicted, per_items=100)
        assert per_1000 == pytest.approx(per_100 * 10)

    def test_automation_rate_respects_its_precision_target(self, predictions) -> None:
        logits, _, targets = predictions
        result = metrics.automation_rate(metrics.softmax(logits), targets, target_precision=0.95)

        assert 0.0 <= result["coverage"] <= 1.0
        if result["coverage"] > 0:
            assert result["precision"] >= 0.95

    def test_automation_coverage_falls_as_the_target_rises(self, predictions) -> None:
        logits, _, targets = predictions
        probabilities = metrics.softmax(logits)
        lenient = metrics.automation_rate(probabilities, targets, 0.90)["coverage"]
        strict = metrics.automation_rate(probabilities, targets, 0.99)["coverage"]
        assert lenient >= strict


class TestCalibrationMetrics:
    def test_perfectly_calibrated_predictions_have_near_zero_ece(
        self, rng: np.random.Generator
    ) -> None:
        """Construct probabilities whose confidence equals the true success rate."""
        n_samples = 20000
        confidence = rng.uniform(0.5, 1.0, size=n_samples)
        correct = rng.random(n_samples) < confidence

        probabilities = np.zeros((n_samples, 2))
        probabilities[:, 0] = confidence
        probabilities[:, 1] = 1 - confidence
        targets = np.where(correct, 0, 1)

        assert metrics.expected_calibration_error(probabilities, targets) < 0.02

    def test_overconfident_predictions_have_large_ece(self) -> None:
        """Always claim 99 % certainty while being right only half the time."""
        n_samples = 1000
        probabilities = np.tile([0.99, 0.01], (n_samples, 1))
        targets = np.array([0, 1] * (n_samples // 2))

        assert metrics.expected_calibration_error(probabilities, targets) == pytest.approx(0.49, abs=0.02)

    def test_reliability_curve_bins_are_ordered_and_weighted(self, predictions) -> None:
        logits, _, targets = predictions
        confidence, accuracy, weight = metrics.reliability_curve(metrics.softmax(logits), targets)

        assert np.all(np.diff(confidence) > 0)
        assert weight.sum() == pytest.approx(1.0)
        assert np.all((accuracy >= 0) & (accuracy <= 1))


def test_summary_panel_contains_every_reported_metric(predictions) -> None:
    logits, _, targets = predictions
    summary = metrics.summarise(logits, targets)

    expected_keys = {
        "accuracy",
        "macro_f1",
        "top3_accuracy",
        "coarse_accuracy",
        "cross_department_error_rate",
        "cost_per_1000",
        "ece",
        "automation_coverage_at_99",
    }
    assert set(summary) == expected_keys
    assert all(isinstance(value, float) for value in summary.values())

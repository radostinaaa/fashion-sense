"""Tests for the statistical machinery behind every model comparison."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats as scipy_stats

from fashionsense import stats
from fashionsense.metrics import accuracy, macro_f1


@pytest.fixture()
def paired_predictions(rng: np.random.Generator):
    """Two classifiers on the same items, where B is genuinely a little better."""
    n_samples = 2000
    targets = rng.integers(0, 10, size=n_samples)

    predictions_a = targets.copy()
    predictions_b = targets.copy()
    wrong_a = rng.choice(n_samples, size=200, replace=False)
    wrong_b = rng.choice(n_samples, size=120, replace=False)
    predictions_a[wrong_a] = (predictions_a[wrong_a] + 1) % 10
    predictions_b[wrong_b] = (predictions_b[wrong_b] + 1) % 10
    return targets, predictions_a, predictions_b


class TestBootstrap:
    def test_interval_brackets_the_point_estimate(self, paired_predictions) -> None:
        targets, predictions_a, _ = paired_predictions
        interval = stats.bootstrap_metric(targets, predictions_a, n_resamples=400, seed=0)

        assert interval.lower <= interval.estimate <= interval.upper
        assert interval.estimate == pytest.approx(accuracy(targets, predictions_a))

    def test_wider_confidence_gives_a_wider_interval(self, paired_predictions) -> None:
        targets, predictions_a, _ = paired_predictions
        narrow = stats.bootstrap_metric(targets, predictions_a, n_resamples=400, confidence=0.80, seed=1)
        wide = stats.bootstrap_metric(targets, predictions_a, n_resamples=400, confidence=0.99, seed=1)

        assert (wide.upper - wide.lower) > (narrow.upper - narrow.lower)

    def test_larger_samples_shrink_the_interval(self, rng: np.random.Generator) -> None:
        def build(n_samples: int):
            targets = rng.integers(0, 10, size=n_samples)
            predicted = targets.copy()
            flip = rng.choice(n_samples, size=n_samples // 10, replace=False)
            predicted[flip] = (predicted[flip] + 1) % 10
            return stats.bootstrap_metric(targets, predicted, n_resamples=300, seed=2)

        small, large = build(500), build(8000)
        assert (large.upper - large.lower) < (small.upper - small.lower)

    def test_works_with_any_pointwise_metric(self, paired_predictions) -> None:
        targets, predictions_a, _ = paired_predictions
        interval = stats.bootstrap_metric(
            targets, predictions_a, metric=macro_f1, n_resamples=200, seed=3
        )
        assert 0.0 <= interval.lower <= interval.upper <= 1.0

    def test_mismatched_shapes_are_rejected(self) -> None:
        with pytest.raises(ValueError):
            stats.bootstrap_metric(np.zeros(10), np.zeros(9))

    def test_paired_difference_detects_a_real_improvement(self, paired_predictions) -> None:
        targets, predictions_a, predictions_b = paired_predictions
        difference = stats.paired_bootstrap_difference(
            targets, predictions_a, predictions_b, n_resamples=400, seed=4
        )

        assert difference.estimate > 0
        assert difference.lower > 0  # the whole interval excludes "no difference"

    def test_paired_difference_of_a_model_with_itself_is_zero(self, paired_predictions) -> None:
        targets, predictions_a, _ = paired_predictions
        difference = stats.paired_bootstrap_difference(
            targets, predictions_a, predictions_a, n_resamples=200, seed=5
        )

        assert difference.estimate == 0.0
        assert difference.lower == difference.upper == 0.0


class TestMcNemar:
    def test_counts_only_the_discordant_pairs(self) -> None:
        targets = np.array([0, 0, 0, 0])
        predictions_a = np.array([0, 0, 1, 1])  # right, right, wrong, wrong
        predictions_b = np.array([0, 1, 0, 1])  # right, wrong, right, wrong

        result = stats.mcnemar_test(targets, predictions_a, predictions_b)
        assert result.only_a_correct == 1
        assert result.only_b_correct == 1
        assert result.n_discordant == 2

    def test_identical_models_yield_no_evidence(self, paired_predictions) -> None:
        targets, predictions_a, _ = paired_predictions
        result = stats.mcnemar_test(targets, predictions_a, predictions_a)

        assert result.n_discordant == 0
        assert result.p_value == 1.0
        assert "degenerate" in result.method

    def test_clear_improvement_is_significant(self, paired_predictions) -> None:
        targets, predictions_a, predictions_b = paired_predictions
        result = stats.mcnemar_test(targets, predictions_a, predictions_b)

        assert result.p_value < 0.01
        assert result.only_b_correct > result.only_a_correct

    def test_statistic_matches_the_textbook_formula(self, paired_predictions) -> None:
        targets, predictions_a, predictions_b = paired_predictions
        result = stats.mcnemar_test(targets, predictions_a, predictions_b)

        expected = (abs(result.only_a_correct - result.only_b_correct) - 1) ** 2 / result.n_discordant
        assert result.statistic == pytest.approx(expected)
        assert result.p_value == pytest.approx(scipy_stats.chi2.sf(expected, df=1))

    def test_small_disagreement_uses_the_exact_binomial_test(self) -> None:
        targets = np.zeros(100, dtype=int)
        predictions_a = targets.copy()
        predictions_b = targets.copy()
        predictions_a[:3] = 1  # only three discordant pairs
        predictions_b[3:6] = 1

        result = stats.mcnemar_test(targets, predictions_a, predictions_b)
        assert result.method == "exact binomial"
        assert result.p_value == pytest.approx(
            scipy_stats.binomtest(3, 6, 0.5).pvalue
        )

    def test_result_is_symmetric_under_swapping_the_models(self, paired_predictions) -> None:
        targets, predictions_a, predictions_b = paired_predictions
        forward = stats.mcnemar_test(targets, predictions_a, predictions_b)
        backward = stats.mcnemar_test(targets, predictions_b, predictions_a)

        assert forward.p_value == pytest.approx(backward.p_value)
        assert forward.only_a_correct == backward.only_b_correct


class TestMultipleComparisonCorrection:
    def test_all_significant_p_values_are_rejected(self) -> None:
        assert stats.holm_bonferroni([0.001, 0.002, 0.003]) == [True, True, True]

    def test_no_rejection_when_nothing_is_significant(self) -> None:
        assert stats.holm_bonferroni([0.4, 0.6, 0.9]) == [False, False, False]

    def test_correction_is_stricter_than_the_uncorrected_threshold(self) -> None:
        """0.04 passes on its own but not as one of five simultaneous tests."""
        decisions = stats.holm_bonferroni([0.04, 0.5, 0.6, 0.7, 0.8], alpha=0.05)
        assert decisions[0] is False

    def test_decisions_are_returned_in_input_order(self) -> None:
        decisions = stats.holm_bonferroni([0.9, 0.0001, 0.5])
        assert decisions == [False, True, False]


def test_seed_variation_summary() -> None:
    summary = stats.summarise_seed_variation([0.90, 0.92, 0.91])

    assert summary["n_runs"] == 3
    assert summary["mean"] == pytest.approx(0.91)
    assert summary["min"] == 0.90 and summary["max"] == 0.92
    assert summary["std"] == pytest.approx(np.std([0.90, 0.92, 0.91], ddof=1))


def test_seed_variation_of_a_single_run_has_zero_spread() -> None:
    assert stats.summarise_seed_variation([0.9])["std"] == 0.0

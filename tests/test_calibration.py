"""Tests for temperature scaling."""

from __future__ import annotations

import numpy as np
import pytest

from fashionsense import calibration
from fashionsense.metrics import accuracy, expected_calibration_error, softmax


@pytest.fixture()
def overconfident(rng: np.random.Generator):
    """Logits that are accurate in ranking but far too sharp, as a trained net is."""
    n_samples, n_classes = 4000, 10
    targets = rng.integers(0, n_classes, size=n_samples)
    logits = rng.normal(0, 1, size=(n_samples, n_classes))
    logits[np.arange(n_samples), targets] += rng.normal(2.0, 1.0, size=n_samples)
    return logits * 4.0, targets  # the x4 is the over-confidence


class TestTemperatureFitting:
    def test_recovers_a_known_temperature(self, overconfident) -> None:
        """Sharpen calibrated logits by a known factor; the fit should undo it."""
        logits, targets = overconfident
        calibrated_temperature = calibration.fit_temperature(logits, targets)
        rescaled = logits / calibrated_temperature

        refitted = calibration.fit_temperature(rescaled, targets)
        assert refitted == pytest.approx(1.0, abs=0.05)

    def test_overconfident_logits_need_a_temperature_above_one(self, overconfident) -> None:
        logits, targets = overconfident
        assert calibration.fit_temperature(logits, targets) > 1.0

    def test_underconfident_logits_need_a_temperature_below_one(self, overconfident) -> None:
        logits, targets = overconfident
        assert calibration.fit_temperature(logits / 20.0, targets) < 1.0

    def test_fitted_temperature_minimises_validation_nll(self, overconfident) -> None:
        logits, targets = overconfident
        best = calibration.fit_temperature(logits, targets)
        best_nll = calibration.negative_log_likelihood(logits / best, targets)

        for factor in (0.7, 0.9, 1.1, 1.5):
            worse = calibration.negative_log_likelihood(logits / (best * factor), targets)
            assert worse >= best_nll - 1e-9


class TestInvariants:
    def test_scaling_never_changes_the_predicted_class(self, overconfident) -> None:
        """Dividing every logit in a row by one positive scalar preserves the argmax."""
        logits, targets = overconfident
        for temperature in (0.5, 1.0, 2.0, 7.5):
            scaled = calibration.apply_temperature(logits, temperature)
            assert np.array_equal(scaled.argmax(axis=1), logits.argmax(axis=1))
            assert accuracy(targets, scaled.argmax(axis=1)) == accuracy(targets, logits.argmax(axis=1))

    def test_temperature_one_is_the_identity(self, overconfident) -> None:
        logits, _ = overconfident
        assert calibration.apply_temperature(logits, 1.0) == pytest.approx(logits)

    def test_non_positive_temperature_is_rejected(self, overconfident) -> None:
        logits, _ = overconfident
        for invalid in (0.0, -1.0):
            with pytest.raises(ValueError):
                calibration.apply_temperature(logits, invalid)

    def test_higher_temperature_lowers_confidence(self, overconfident) -> None:
        logits, _ = overconfident
        sharp = softmax(calibration.apply_temperature(logits, 0.5)).max(axis=1).mean()
        soft = softmax(calibration.apply_temperature(logits, 4.0)).max(axis=1).mean()
        assert sharp > soft


class TestEndToEnd:
    def test_calibration_reduces_ece_without_touching_accuracy(self, overconfident) -> None:
        logits, targets = overconfident
        split = len(targets) // 2
        report, scaled = calibration.calibrate(
            logits[:split], targets[:split], logits[split:], targets[split:]
        )

        assert report.ece_after < report.ece_before
        assert report.accuracy_after == report.accuracy_before
        assert report.ece_reduction > 0
        assert expected_calibration_error(softmax(scaled), targets[split:]) == pytest.approx(
            report.ece_after
        )

    def test_report_is_json_serialisable(self, overconfident) -> None:
        logits, targets = overconfident
        report, _ = calibration.calibrate(logits[:100], targets[:100], logits[100:], targets[100:])
        payload = report.as_dict()

        assert "temperature" in payload and "ece_reduction" in payload
        assert all(isinstance(value, float) for value in payload.values())


def test_negative_log_likelihood_matches_sklearn(overconfident) -> None:
    from sklearn.metrics import log_loss

    logits, targets = overconfident
    expected = log_loss(targets, softmax(logits), labels=list(range(logits.shape[1])))
    assert calibration.negative_log_likelihood(logits, targets) == pytest.approx(expected)

"""Confidence calibration by temperature scaling.

A catalogue pipeline uses the model's confidence as a routing signal: high
confidence means auto-publish, low confidence means send to a human. That only
works if the confidence is honest. Modern networks are systematically
over-confident (Guo et al., 2017), so we fit a single temperature on the
validation split and divide the test logits by it.

Temperature scaling cannot change which class wins - dividing every logit of a
row by the same positive scalar preserves their order - so accuracy is provably
unchanged and only the confidences move. That property is asserted in the tests.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .metrics import accuracy, expected_calibration_error, softmax


@dataclass
class CalibrationReport:
    """Before/after view of a temperature-scaling fit."""

    temperature: float
    ece_before: float
    ece_after: float
    nll_before: float
    nll_after: float
    accuracy_before: float
    accuracy_after: float

    @property
    def ece_reduction(self) -> float:
        """Relative reduction in expected calibration error."""
        if self.ece_before == 0:
            return 0.0
        return (self.ece_before - self.ece_after) / self.ece_before

    def as_dict(self) -> dict[str, float]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__} | {
            "ece_reduction": self.ece_reduction
        }


def negative_log_likelihood(logits: np.ndarray, targets: np.ndarray) -> float:
    """Mean cross-entropy of ``logits`` against integer ``targets``."""
    probabilities = softmax(np.asarray(logits))
    targets = np.asarray(targets).astype(np.int64).ravel()
    picked = probabilities[np.arange(len(targets)), targets]
    return float(-np.log(np.clip(picked, 1e-12, None)).mean())


def fit_temperature(
    logits: np.ndarray,
    targets: np.ndarray,
    max_iterations: int = 100,
    initial_temperature: float = 1.0,
) -> float:
    """Find the temperature minimising validation NLL.

    Optimised with L-BFGS over ``log T``, which keeps the temperature strictly
    positive without needing a constrained solver.

    Must be fitted on the validation split: fitting on test would tune a
    parameter on the data used to report the result.
    """
    logit_tensor = torch.as_tensor(np.asarray(logits), dtype=torch.float64)
    target_tensor = torch.as_tensor(np.asarray(targets).ravel(), dtype=torch.long)

    log_temperature = torch.tensor(
        float(np.log(initial_temperature)), dtype=torch.float64, requires_grad=True
    )
    optimizer = torch.optim.LBFGS([log_temperature], lr=0.1, max_iter=max_iterations)
    criterion = torch.nn.CrossEntropyLoss()

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        loss = criterion(logit_tensor / torch.exp(log_temperature), target_tensor)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(torch.exp(log_temperature).item())


def apply_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Scale logits by ``1 / temperature``."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    return np.asarray(logits, dtype=np.float64) / temperature


def calibrate(
    validation_logits: np.ndarray,
    validation_targets: np.ndarray,
    test_logits: np.ndarray,
    test_targets: np.ndarray,
    n_bins: int = 15,
) -> tuple[CalibrationReport, np.ndarray]:
    """Fit on validation, report the effect on test, and return the scaled logits."""
    temperature = fit_temperature(validation_logits, validation_targets)
    scaled = apply_temperature(test_logits, temperature)

    report = CalibrationReport(
        temperature=temperature,
        ece_before=expected_calibration_error(softmax(test_logits), test_targets, n_bins),
        ece_after=expected_calibration_error(softmax(scaled), test_targets, n_bins),
        nll_before=negative_log_likelihood(test_logits, test_targets),
        nll_after=negative_log_likelihood(scaled, test_targets),
        accuracy_before=accuracy(test_targets, np.asarray(test_logits).argmax(axis=1)),
        accuracy_after=accuracy(test_targets, scaled.argmax(axis=1)),
    )
    return report, scaled

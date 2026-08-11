"""Statistical testing for model comparisons.

A 0.4 pp accuracy gap on a 10 000-image test set is well inside sampling noise,
yet leaderboards routinely report such gaps as improvements. Every claim of the
form "model B beats model A" in this project is therefore backed by either a
paired significance test or a confidence interval.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
from scipy import stats

from .metrics import accuracy


@dataclass
class Interval:
    """A point estimate with a bootstrap confidence interval."""

    estimate: float
    lower: float
    upper: float
    confidence: float = 0.95

    def as_text(self, scale: float = 100.0, unit: str = "%") -> str:
        """Format as ``estimate [lower, upper]`` for a results table."""
        return (
            f"{self.estimate * scale:.2f}{unit} "
            f"[{self.lower * scale:.2f}, {self.upper * scale:.2f}]"
        )

    def as_dict(self) -> dict[str, float]:
        return {
            "estimate": self.estimate,
            "lower": self.lower,
            "upper": self.upper,
            "confidence": self.confidence,
        }


def bootstrap_metric(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric: Callable[[np.ndarray, np.ndarray], float] = accuracy,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> Interval:
    """Percentile bootstrap confidence interval for any pointwise metric.

    Resamples test items with replacement, which propagates the uncertainty that
    comes from evaluating on a finite test set.
    """
    y_true, y_pred = np.asarray(y_true).ravel(), np.asarray(y_pred).ravel()
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")

    generator = np.random.default_rng(seed)
    n_samples = len(y_true)
    draws = np.empty(n_resamples, dtype=np.float64)
    for index in range(n_resamples):
        positions = generator.integers(0, n_samples, size=n_samples)
        draws[index] = metric(y_true[positions], y_pred[positions])

    alpha = (1.0 - confidence) / 2.0
    return Interval(
        estimate=float(metric(y_true, y_pred)),
        lower=float(np.quantile(draws, alpha)),
        upper=float(np.quantile(draws, 1.0 - alpha)),
        confidence=confidence,
    )


def paired_bootstrap_difference(
    y_true: np.ndarray,
    y_pred_a: np.ndarray,
    y_pred_b: np.ndarray,
    metric: Callable[[np.ndarray, np.ndarray], float] = accuracy,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> Interval:
    """Confidence interval for ``metric(B) - metric(A)`` on the *same* resamples.

    Pairing removes the shared test-set difficulty from the comparison, so the
    interval reflects only the disagreement between the two models.
    """
    y_true = np.asarray(y_true).ravel()
    y_pred_a = np.asarray(y_pred_a).ravel()
    y_pred_b = np.asarray(y_pred_b).ravel()

    generator = np.random.default_rng(seed)
    n_samples = len(y_true)
    differences = np.empty(n_resamples, dtype=np.float64)
    for index in range(n_resamples):
        positions = generator.integers(0, n_samples, size=n_samples)
        truth = y_true[positions]
        differences[index] = metric(truth, y_pred_b[positions]) - metric(truth, y_pred_a[positions])

    alpha = (1.0 - confidence) / 2.0
    return Interval(
        estimate=float(metric(y_true, y_pred_b) - metric(y_true, y_pred_a)),
        lower=float(np.quantile(differences, alpha)),
        upper=float(np.quantile(differences, 1.0 - alpha)),
        confidence=confidence,
    )


@dataclass
class McNemarResult:
    """Outcome of a paired McNemar test between two classifiers."""

    only_a_correct: int
    only_b_correct: int
    statistic: float
    p_value: float
    method: str

    @property
    def n_discordant(self) -> int:
        return self.only_a_correct + self.only_b_correct

    def as_dict(self) -> dict[str, float | int | str]:
        return {
            "only_a_correct": self.only_a_correct,
            "only_b_correct": self.only_b_correct,
            "n_discordant": self.n_discordant,
            "statistic": self.statistic,
            "p_value": self.p_value,
            "method": self.method,
        }


def mcnemar_test(
    y_true: np.ndarray,
    y_pred_a: np.ndarray,
    y_pred_b: np.ndarray,
    exact_threshold: int = 25,
) -> McNemarResult:
    """McNemar's test for two classifiers evaluated on the same items.

    Follows Dietterich (1998), who recommends it over a naive comparison of
    accuracies because it conditions on the items the two models disagree about.
    Only the discordant pairs carry information: items both models get right, or
    both get wrong, say nothing about which is better.

    Uses the exact binomial test when there are few discordant pairs and the
    chi-square approximation with continuity correction otherwise.
    """
    y_true = np.asarray(y_true).ravel()
    correct_a = np.asarray(y_pred_a).ravel() == y_true
    correct_b = np.asarray(y_pred_b).ravel() == y_true

    only_a = int(np.sum(correct_a & ~correct_b))
    only_b = int(np.sum(~correct_a & correct_b))
    n_discordant = only_a + only_b

    if n_discordant == 0:
        return McNemarResult(only_a, only_b, 0.0, 1.0, "degenerate (no disagreement)")

    if n_discordant < exact_threshold:
        p_value = float(stats.binomtest(only_b, n_discordant, 0.5).pvalue)
        return McNemarResult(only_a, only_b, float(min(only_a, only_b)), p_value, "exact binomial")

    statistic = (abs(only_a - only_b) - 1.0) ** 2 / n_discordant
    p_value = float(stats.chi2.sf(statistic, df=1))
    return McNemarResult(only_a, only_b, float(statistic), p_value, "chi-square with correction")


def holm_bonferroni(p_values: Sequence[float], alpha: float = 0.05) -> list[bool]:
    """Holm-Bonferroni correction for a family of tests.

    We compare several models against each other, so the probability of at least
    one false positive grows with the number of comparisons. Holm controls the
    family-wise error rate while being uniformly more powerful than plain
    Bonferroni.

    Returns a list of rejection decisions in the order of the input p-values.
    """
    p_values = np.asarray(p_values, dtype=np.float64)
    n_tests = len(p_values)
    order = np.argsort(p_values)

    rejected = np.zeros(n_tests, dtype=bool)
    for rank, index in enumerate(order):
        if p_values[index] <= alpha / (n_tests - rank):
            rejected[index] = True
        else:
            break  # Holm stops at the first failure to reject.
    return rejected.tolist()


def summarise_seed_variation(scores: Sequence[float]) -> dict[str, float]:
    """Mean, standard deviation and range across repeated training seeds.

    Reported so that a reader can judge whether a between-model gap is larger
    than the run-to-run noise of a single model.
    """
    values = np.asarray(list(scores), dtype=np.float64)
    return {
        "n_runs": int(values.size),
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)) if values.size > 1 else 0.0,
        "min": float(values.min()),
        "max": float(values.max()),
    }

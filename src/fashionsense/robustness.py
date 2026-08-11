"""Synthetic corruptions for stress-testing a trained model.

Test-set accuracy is measured on photographs produced by the same studio
pipeline as the training images. A live catalogue is not that tidy: supplier
feeds arrive under-exposed, slightly rotated on the hanger, partly covered by a
price tag, or compressed into noise. Following the corruption-benchmark protocol
of Hendrycks & Dietterich (2019), we hold the model fixed and degrade the
*inputs*, reporting how accuracy decays with severity.

Corruptions operate on already-normalised tensors, so each one takes the
background value in order to keep "empty" pixels genuinely empty.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import torch

from . import data as data_module
from .metrics import accuracy
from .models import FashionModel

#: Signature shared by every corruption: (images, severity, background) -> images.
Corruption = Callable[[torch.Tensor, float, float], torch.Tensor]


def gaussian_noise(images: torch.Tensor, severity: float, background: float = 0.0) -> torch.Tensor:
    """Additive sensor noise; ``severity`` is the standard deviation."""
    return images + torch.randn_like(images) * severity


def brightness_shift(images: torch.Tensor, severity: float, background: float = 0.0) -> torch.Tensor:
    """Global exposure change, as when a supplier photographs under other lights."""
    return images + severity


def contrast_reduction(
    images: torch.Tensor, severity: float, background: float = 0.0
) -> torch.Tensor:
    """Pull pixels towards the image mean; ``severity`` is the fraction removed."""
    mean = images.mean(dim=(1, 2, 3), keepdim=True)
    return mean + (images - mean) * (1.0 - severity)


def rotation(images: torch.Tensor, severity: float, background: float = 0.0) -> torch.Tensor:
    """Rotate every image by ``severity`` degrees (hanger or mannequin tilt)."""
    angle = torch.full((images.shape[0],), np.radians(severity), device=images.device)
    cos, sin = torch.cos(angle), torch.sin(angle)
    theta = torch.zeros(images.shape[0], 2, 3, device=images.device, dtype=images.dtype)
    theta[:, 0, 0], theta[:, 0, 1] = cos, -sin
    theta[:, 1, 0], theta[:, 1, 1] = sin, cos

    grid = torch.nn.functional.affine_grid(theta, list(images.shape), align_corners=False)
    centred = images - background
    rotated = torch.nn.functional.grid_sample(
        centred, grid, mode="bilinear", padding_mode="zeros", align_corners=False
    )
    return rotated + background


def occlusion(images: torch.Tensor, severity: float, background: float = 0.0) -> torch.Tensor:
    """Cover a centred square of side ``severity`` pixels, as a price tag would."""
    size = int(severity)
    if size <= 0:
        return images
    corrupted = images.clone()
    height, width = images.shape[2], images.shape[3]
    top = max(0, height // 2 - size // 2)
    left = max(0, width // 2 - size // 2)
    corrupted[:, :, top : top + size, left : left + size] = background
    return corrupted


def blur(images: torch.Tensor, severity: float, background: float = 0.0) -> torch.Tensor:
    """Gaussian blur with standard deviation ``severity``, i.e. an out-of-focus shot."""
    if severity <= 0:
        return images
    radius = max(1, int(3 * severity))
    offsets = torch.arange(-radius, radius + 1, device=images.device, dtype=images.dtype)
    kernel = torch.exp(-0.5 * (offsets / severity) ** 2)
    kernel = kernel / kernel.sum()

    centred = images - background
    horizontal = torch.nn.functional.conv2d(
        centred, kernel.view(1, 1, 1, -1), padding=(0, radius)
    )
    vertical = torch.nn.functional.conv2d(
        horizontal, kernel.view(1, 1, -1, 1), padding=(radius, 0)
    )
    return vertical + background


#: Corruption name -> (function, severity levels), ordered from mild to severe.
CORRUPTION_SUITE: dict[str, tuple[Corruption, tuple[float, ...]]] = {
    "gaussian_noise": (gaussian_noise, (0.1, 0.25, 0.5, 0.75, 1.0)),
    "brightness": (brightness_shift, (0.25, 0.5, 0.75, 1.0, 1.5)),
    "contrast": (contrast_reduction, (0.2, 0.4, 0.6, 0.8, 0.9)),
    "rotation": (rotation, (5.0, 10.0, 20.0, 30.0, 45.0)),
    "occlusion": (occlusion, (4.0, 8.0, 12.0, 16.0, 20.0)),
    "blur": (blur, (0.5, 0.8, 1.2, 1.6, 2.0)),
}


@torch.no_grad()
def evaluate_under_corruption(
    model: FashionModel,
    split: data_module.Split,
    corruption: Corruption,
    severity: float,
    background: float,
    batch_size: int = 512,
) -> float:
    """Accuracy of ``model`` on ``split`` after applying one corruption."""
    model.eval()
    predictions: list[torch.Tensor] = []
    for images, _, _ in data_module.iterate_batches(split, batch_size, shuffle=False):
        corrupted = corruption(images, severity, background)
        predictions.append(model(corrupted).fine_logits.argmax(dim=1).cpu())
    return accuracy(split.fine.cpu().numpy(), torch.cat(predictions).numpy())


def run_robustness_suite(
    model: FashionModel,
    split: data_module.Split,
    background: float,
    suite: dict[str, tuple[Corruption, tuple[float, ...]]] | None = None,
    seed: int = 0,
) -> dict[str, dict[str, list[float]]]:
    """Evaluate a model across every corruption and severity in the suite.

    Returns ``{corruption: {"severities": [...], "accuracies": [...]}}``.
    The seed is fixed so that the stochastic corruptions (noise) are identical
    across the models being compared.
    """
    suite = suite or CORRUPTION_SUITE
    results: dict[str, dict[str, list[float]]] = {}
    for name, (function, severities) in suite.items():
        torch.manual_seed(seed)
        results[name] = {
            "severities": list(severities),
            "accuracies": [
                evaluate_under_corruption(model, split, function, severity, background)
                for severity in severities
            ],
        }
    return results


def robustness_summary(results: dict[str, dict[str, list[float]]], clean_accuracy: float) -> dict:
    """Aggregate a corruption sweep into headline numbers.

    ``mean_corrupted_accuracy`` averages over every corruption and severity;
    ``relative_degradation`` expresses the drop as a fraction of clean accuracy,
    which is the number to quote when comparing two models of different strength.
    """
    all_accuracies = [
        value for entry in results.values() for value in entry["accuracies"]
    ]
    mean_accuracy = float(np.mean(all_accuracies))
    per_corruption = {
        name: float(np.mean(entry["accuracies"])) for name, entry in results.items()
    }
    return {
        "clean_accuracy": clean_accuracy,
        "mean_corrupted_accuracy": mean_accuracy,
        "relative_degradation": float((clean_accuracy - mean_accuracy) / clean_accuracy),
        "per_corruption_mean": per_corruption,
        "worst_corruption": min(per_corruption, key=per_corruption.get),
    }

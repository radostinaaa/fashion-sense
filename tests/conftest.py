"""Shared fixtures.

Fixtures are deliberately tiny and CPU-only: the suite has to run in seconds on
any machine, including one without a GPU, so that it is actually run.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from fashionsense import config, data


@pytest.fixture(scope="session")
def rng() -> np.random.Generator:
    """A seeded generator, so a failing test fails identically on a rerun."""
    return np.random.default_rng(20240811)


@pytest.fixture(scope="session")
def synthetic_labels(rng: np.random.Generator) -> np.ndarray:
    """Balanced label array covering all ten classes."""
    return np.repeat(np.arange(config.N_FINE), 40)


@pytest.fixture(scope="session")
def synthetic_images(rng: np.random.Generator, synthetic_labels: np.ndarray) -> np.ndarray:
    """Class-dependent images: separable enough that a model can learn them."""
    n_samples = len(synthetic_labels)
    images = rng.normal(0.2, 0.05, size=(n_samples, 28, 28))
    for index, label in enumerate(synthetic_labels):
        row = (label * 2) % 24
        images[index, row : row + 4, :] += 0.6
    return np.clip(images * 255, 0, 255).astype(np.uint8)


@pytest.fixture(scope="session")
def tiny_batch() -> torch.Tensor:
    """A deterministic batch of normalised images for shape-level assertions."""
    generator = torch.Generator().manual_seed(0)
    return torch.randn(16, 1, 28, 28, generator=generator)


@pytest.fixture(scope="session")
def real_dataset() -> data.FashionDataset:
    """A small slice of the real dataset, skipped when it has not been downloaded."""
    if not (config.DATA_DIR / "FashionMNIST").exists():
        pytest.skip("Fashion-MNIST not downloaded; run scripts/01_prepare_data.py first")
    return data.build_dataset(device="cpu", limit=3000)

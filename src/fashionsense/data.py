"""Dataset acquisition, integrity checking, splitting and batching.

Design decisions worth stating up front:

* **The whole dataset lives on the GPU.** Fashion-MNIST is 70 000 images of
  28x28 pixels, i.e. ~220 MB as float32. Keeping it resident removes the
  host-to-device copy from the training loop and side-steps the multiprocessing
  ``DataLoader`` overhead that Windows pays on every epoch. Augmentation is
  therefore implemented as tensor operations (see :mod:`fashionsense.augment`).
* **Normalisation statistics come from the training split only.** Computing
  them over all 60 000 training images *including* the validation slice would
  leak information from the model-selection set into the inputs.
* **The split is deterministic and stratified**, so that every experiment in the
  report sees exactly the same 54 000 / 6 000 / 10 000 partition.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import torch

from . import config

# --------------------------------------------------------------------------
# Acquisition
# --------------------------------------------------------------------------


def download_fashion_mnist(root: Path | str = config.DATA_DIR) -> Path:
    """Download the official Fashion-MNIST archives if they are not present.

    Returns the dataset root. Uses torchvision's downloader, which verifies the
    published MD5 checksum of every archive before unpacking it.
    """
    from torchvision.datasets import FashionMNIST  # imported lazily: heavy module

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    FashionMNIST(str(root), train=True, download=True)
    FashionMNIST(str(root), train=False, download=True)
    return root


def load_raw_arrays(
    root: Path | str = config.DATA_DIR,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(train_images, train_labels, test_images, test_labels)``.

    Images are ``uint8`` arrays shaped ``(n, 28, 28)`` with values in [0, 255];
    labels are ``int64`` arrays of fine-grained class indices.
    """
    from torchvision.datasets import FashionMNIST

    root = Path(root)
    train = FashionMNIST(str(root), train=True, download=False)
    test = FashionMNIST(str(root), train=False, download=False)
    return (
        train.data.numpy().astype(np.uint8),
        train.targets.numpy().astype(np.int64),
        test.data.numpy().astype(np.uint8),
        test.targets.numpy().astype(np.int64),
    )


def array_fingerprint(array: np.ndarray) -> str:
    """Short SHA-256 fingerprint of an array, used to prove data integrity.

    Quoting these digests in the report lets a reader confirm they are looking
    at the same bytes we trained on.
    """
    digest = hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()
    return digest[:16]


# --------------------------------------------------------------------------
# Exploratory checks
# --------------------------------------------------------------------------


def class_distribution(labels: np.ndarray, n_classes: int = config.N_FINE) -> np.ndarray:
    """Count occurrences of each class label."""
    counts = np.bincount(np.asarray(labels), minlength=n_classes)
    return counts.astype(np.int64)


def to_coarse_labels(fine_labels: np.ndarray) -> np.ndarray:
    """Project fine labels onto the coarse department taxonomy."""
    lookup = np.asarray(config.FINE_TO_COARSE, dtype=np.int64)
    return lookup[np.asarray(fine_labels)]


def find_duplicate_images(images: np.ndarray) -> dict[str, list[int]]:
    """Group pixel-identical images by content hash.

    Exact duplicates matter for two reasons: a duplicate spanning the train and
    test split inflates the reported accuracy, and duplicates inside the training
    set silently re-weight those examples.

    Returns a mapping from image hash to the indices sharing it, restricted to
    hashes seen more than once.
    """
    buckets: dict[str, list[int]] = {}
    for index, image in enumerate(np.asarray(images)):
        key = hashlib.md5(np.ascontiguousarray(image).tobytes()).hexdigest()
        buckets.setdefault(key, []).append(index)
    return {key: indices for key, indices in buckets.items() if len(indices) > 1}


def count_cross_split_leakage(train_images: np.ndarray, test_images: np.ndarray) -> int:
    """Number of test images that appear pixel-identically in the training set."""
    train_hashes = {
        hashlib.md5(np.ascontiguousarray(image).tobytes()).hexdigest() for image in train_images
    }
    return sum(
        hashlib.md5(np.ascontiguousarray(image).tobytes()).hexdigest() in train_hashes
        for image in test_images
    )


def intensity_summary(images: np.ndarray) -> dict[str, float]:
    """Basic pixel statistics quoted in the data-understanding section."""
    values = np.asarray(images, dtype=np.float64) / 255.0
    return {
        "mean": float(values.mean()),
        "std": float(values.std()),
        "fraction_zero_pixels": float((values == 0).mean()),
        "min": float(values.min()),
        "max": float(values.max()),
    }


# --------------------------------------------------------------------------
# Splitting and normalisation
# --------------------------------------------------------------------------


def stratified_split(
    labels: np.ndarray,
    validation_fraction: float = config.VALIDATION_FRACTION,
    seed: int = config.SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Split indices into train/validation, preserving the class proportions.

    A stratified split matters even for a balanced dataset: it removes sampling
    noise between experiments, so an accuracy difference between two models
    cannot be an artefact of one of them having seen more shirts.
    """
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must lie strictly between 0 and 1")

    labels = np.asarray(labels)
    generator = np.random.default_rng(seed)
    train_indices: list[np.ndarray] = []
    validation_indices: list[np.ndarray] = []

    for class_index in np.unique(labels):
        class_positions = np.flatnonzero(labels == class_index)
        shuffled = generator.permutation(class_positions)
        n_validation = int(round(validation_fraction * len(shuffled)))
        validation_indices.append(shuffled[:n_validation])
        train_indices.append(shuffled[n_validation:])

    train = np.sort(np.concatenate(train_indices))
    validation = np.sort(np.concatenate(validation_indices))
    return train, validation


def compute_normalisation(images: np.ndarray) -> tuple[float, float]:
    """Return the ``(mean, std)`` of ``images`` scaled to [0, 1].

    Must be called on the *training* slice only.
    """
    values = np.asarray(images, dtype=np.float32) / 255.0
    return float(values.mean()), float(values.std())


# --------------------------------------------------------------------------
# Device-resident tensors
# --------------------------------------------------------------------------


@dataclass
class Split:
    """One partition of the dataset, already normalised and on the target device."""

    images: torch.Tensor  # (n, 1, 28, 28) float32, normalised
    fine: torch.Tensor  # (n,) int64
    coarse: torch.Tensor  # (n,) int64

    def __len__(self) -> int:
        return int(self.images.shape[0])

    def subset(self, indices: torch.Tensor | np.ndarray) -> "Split":
        """Return a new :class:`Split` restricted to ``indices``."""
        if not isinstance(indices, torch.Tensor):
            indices = torch.as_tensor(np.asarray(indices), dtype=torch.long)
        indices = indices.to(self.images.device)
        return Split(self.images[indices], self.fine[indices], self.coarse[indices])


@dataclass
class FashionDataset:
    """The three partitions plus the normalisation constants used to build them."""

    train: Split
    validation: Split
    test: Split
    mean: float
    std: float

    @property
    def background_value(self) -> float:
        """Normalised value of a raw black (0) pixel.

        Occlusion-style augmentation fills with this value so that a cut-out
        patch is indistinguishable from genuine background.
        """
        return (0.0 - self.mean) / self.std

    def summary(self) -> dict[str, object]:
        """Sizes and constants, for the reproducibility table in the report."""
        return {
            "n_train": len(self.train),
            "n_validation": len(self.validation),
            "n_test": len(self.test),
            "mean": self.mean,
            "std": self.std,
            "image_shape": list(self.train.images.shape[1:]),
        }


def build_dataset(
    root: Path | str = config.DATA_DIR,
    device: torch.device | str = "cpu",
    validation_fraction: float = config.VALIDATION_FRACTION,
    seed: int = config.SEED,
    limit: int | None = None,
) -> FashionDataset:
    """Load Fashion-MNIST and return normalised, device-resident splits.

    ``limit`` truncates the training pool, which the unit tests use to keep
    fixtures small.
    """
    train_images, train_labels, test_images, test_labels = load_raw_arrays(root)

    if limit is not None:
        train_images, train_labels = train_images[:limit], train_labels[:limit]
        test_images, test_labels = test_images[: max(1, limit // 6)], test_labels[: max(1, limit // 6)]

    train_positions, validation_positions = stratified_split(
        train_labels, validation_fraction=validation_fraction, seed=seed
    )

    # Statistics from the training slice only - never from validation or test.
    mean, std = compute_normalisation(train_images[train_positions])

    def to_split(images: np.ndarray, labels: np.ndarray) -> Split:
        tensor = torch.from_numpy(np.ascontiguousarray(images)).to(device=device, dtype=torch.float32)
        tensor = tensor.div_(255.0).sub_(mean).div_(std).unsqueeze(1)
        fine = torch.from_numpy(np.ascontiguousarray(labels)).to(device=device, dtype=torch.long)
        coarse = torch.from_numpy(to_coarse_labels(labels)).to(device=device, dtype=torch.long)
        return Split(tensor, fine, coarse)

    return FashionDataset(
        train=to_split(train_images[train_positions], train_labels[train_positions]),
        validation=to_split(train_images[validation_positions], train_labels[validation_positions]),
        test=to_split(test_images, test_labels),
        mean=mean,
        std=std,
    )


def iterate_batches(
    split: Split,
    batch_size: int,
    shuffle: bool = False,
    generator: torch.Generator | None = None,
    drop_last: bool = False,
) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Yield ``(images, fine_labels, coarse_labels)`` batches from a split.

    Replaces ``torch.utils.data.DataLoader``: because the data already sits on
    the compute device, batching is a slice and shuffling is a permutation.
    """
    n_samples = len(split)
    if shuffle:
        order = torch.randperm(n_samples, device=split.images.device, generator=generator)
    else:
        order = torch.arange(n_samples, device=split.images.device)

    last = n_samples - (n_samples % batch_size) if drop_last else n_samples
    for start in range(0, last, batch_size):
        indices = order[start : start + batch_size]
        yield split.images[indices], split.fine[indices], split.coarse[indices]


def stratified_subsample(
    labels: np.ndarray, samples_per_class: int, seed: int = config.SEED
) -> np.ndarray:
    """Draw ``samples_per_class`` indices for every class present in ``labels``.

    Used by the low-data study, where the question is how a classifier behaves
    when a newly launched category has only a handful of photographed items.
    """
    labels = np.asarray(labels)
    generator = np.random.default_rng(seed)
    selected: list[np.ndarray] = []
    for class_index in np.unique(labels):
        positions = np.flatnonzero(labels == class_index)
        if len(positions) < samples_per_class:
            raise ValueError(
                f"class {class_index} has {len(positions)} samples, "
                f"fewer than the requested {samples_per_class}"
            )
        selected.append(generator.choice(positions, size=samples_per_class, replace=False))
    return np.sort(np.concatenate(selected))


def describe_split_balance(labels: np.ndarray) -> dict[str, float]:
    """Report how balanced a label array is (1.0 means perfectly uniform)."""
    counts = Counter(np.asarray(labels).tolist())
    values = np.array(list(counts.values()), dtype=np.float64)
    return {
        "n_classes": int(len(values)),
        "min_count": float(values.min()),
        "max_count": float(values.max()),
        "balance_ratio": float(values.min() / values.max()),
    }

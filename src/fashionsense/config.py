"""Project-wide constants: paths, label taxonomy and experiment defaults.

Everything that another module might otherwise hard-code lives here, so that a
single edit changes the whole pipeline consistently.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
FIGURES_DIR = ARTIFACTS_DIR / "figures"
RESULTS_DIR = ARTIFACTS_DIR / "results"
PREDICTIONS_DIR = ARTIFACTS_DIR / "preds"
CHECKPOINTS_DIR = ARTIFACTS_DIR / "checkpoints"


def ensure_directories() -> None:
    """Create every output directory the pipeline writes to."""
    for directory in (DATA_DIR, FIGURES_DIR, RESULTS_DIR, PREDICTIONS_DIR, CHECKPOINTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------
# Label taxonomy
# --------------------------------------------------------------------------
# Fashion-MNIST ships ten flat labels. A production catalogue is hierarchical:
# an item first has to reach the right *department* (which warehouse, which
# landing page, which size chart), and only then the right article type.
# We therefore attach a coarse level on top of the ten original labels, mirroring
# the master categories used by real catalogues such as Zalando's or the
# Fashion Product Images taxonomy (Topwear / Bottomwear / Dress / Footwear /
# Accessories).

FINE_CLASSES: tuple[str, ...] = (
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
)

COARSE_CLASSES: tuple[str, ...] = (
    "Topwear",
    "Bottomwear",
    "Dress",
    "Footwear",
    "Accessories",
)

#: Maps each of the ten fine labels onto its coarse department index.
FINE_TO_COARSE: tuple[int, ...] = (
    0,  # T-shirt/top  -> Topwear
    1,  # Trouser      -> Bottomwear
    0,  # Pullover     -> Topwear
    2,  # Dress        -> Dress
    0,  # Coat         -> Topwear
    3,  # Sandal       -> Footwear
    0,  # Shirt        -> Topwear
    3,  # Sneaker      -> Footwear
    4,  # Bag          -> Accessories
    3,  # Ankle boot   -> Footwear
)

N_FINE = len(FINE_CLASSES)
N_COARSE = len(COARSE_CLASSES)

#: Class pairs that dominate the confusion matrix in published Fashion-MNIST
#: results; used for targeted error analysis.
CONFUSABLE_PAIRS: tuple[tuple[int, int], ...] = (
    (6, 0),  # Shirt    vs T-shirt/top
    (6, 2),  # Shirt    vs Pullover
    (6, 4),  # Shirt    vs Coat
    (2, 4),  # Pullover vs Coat
    (5, 7),  # Sandal   vs Sneaker
)

# --------------------------------------------------------------------------
# Business cost model
# --------------------------------------------------------------------------
# Not every mistake costs the same. Tagging a shirt as a pullover keeps the item
# in the right department: the customer still finds it while browsing Topwear,
# so the cost is a mild relevance loss. Tagging a bag as an ankle boot sends the
# item to the wrong department entirely: wrong size chart, wrong filters, wrong
# returns policy. We price a within-department error at 1 unit and a
# cross-department error at 5 units, and report expected cost per 1 000 items
# alongside accuracy.

WITHIN_DEPARTMENT_COST = 1.0
CROSS_DEPARTMENT_COST = 5.0


def build_cost_matrix() -> np.ndarray:
    """Return the (N_FINE, N_FINE) mis-tagging cost matrix.

    ``cost[true, predicted]`` is 0 on the diagonal, ``WITHIN_DEPARTMENT_COST``
    when both labels share a coarse department and ``CROSS_DEPARTMENT_COST``
    otherwise.
    """
    coarse = np.asarray(FINE_TO_COARSE)
    same_department = coarse[:, None] == coarse[None, :]
    cost = np.where(same_department, WITHIN_DEPARTMENT_COST, CROSS_DEPARTMENT_COST)
    np.fill_diagonal(cost, 0.0)
    return cost.astype(np.float64)


# --------------------------------------------------------------------------
# Experiment defaults
# --------------------------------------------------------------------------

SEED = 42
#: Seeds used for the multi-seed stability study of the final model.
REPEAT_SEEDS: tuple[int, ...] = (42, 1337, 2024)

#: Fraction of the official training split held out for model selection.
VALIDATION_FRACTION = 0.10

IMAGE_SIZE = 28
IMAGE_CHANNELS = 1


@dataclass(frozen=True)
class TrainConfig:
    """Hyper-parameters for one supervised training run.

    Frozen so that a configuration can be safely stored next to the results it
    produced without any risk of later mutation.
    """

    epochs: int = 30
    batch_size: int = 256
    learning_rate: float = 3e-3
    weight_decay: float = 5e-4
    label_smoothing: float = 0.0
    use_augmentation: bool = False
    #: Weight of the coarse-department loss in the multi-task objective.
    coarse_loss_weight: float = 0.0
    #: Cosine schedule with a short linear warm-up; set to 0 to disable warm-up.
    warmup_epochs: int = 2
    grad_clip: float = 5.0
    seed: int = SEED

    def as_dict(self) -> dict:
        """Return a JSON-serialisable view, for storing next to the results."""
        return {field_name: getattr(self, field_name) for field_name in self.__dataclass_fields__}


@dataclass(frozen=True)
class AugmentConfig:
    """Strength of each GPU-side augmentation operator."""

    random_crop_padding: int = 4
    horizontal_flip_probability: float = 0.5
    max_rotation_degrees: float = 10.0
    cutout_size: int = 8
    cutout_probability: float = 0.5
    #: Classes that must never be mirrored would be listed here; Fashion-MNIST
    #: garments aren't symmetric enough that a global flip is not safe.
    flip_excluded_classes: tuple[int, ...] = field(default_factory=tuple)

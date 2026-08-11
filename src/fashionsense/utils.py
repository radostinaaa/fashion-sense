"""Reproducibility, device handling, timing and result persistence."""

from __future__ import annotations

import json
import os
import platform
import random
import time
from contextlib import contextmanager
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch

from . import config


def set_seed(seed: int = config.SEED, deterministic: bool = True) -> None:
    """Seed every random number generator the pipeline touches.

    ``deterministic`` additionally forbids cuDNN from picking non-deterministic
    kernels. It costs a little throughput but makes a reported number
    reproducible on the same machine, which is what a reader of the report needs
    in order to trust an ablation table.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = True


def get_device(prefer_cuda: bool = True) -> torch.device:
    """Return the best available device, preferring CUDA when present."""
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def describe_environment() -> dict[str, Any]:
    """Collect the hardware/software facts a reproducibility section should state."""
    description: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        description["gpu"] = torch.cuda.get_device_name(0)
        description["cuda"] = torch.version.cuda
    return description


def count_parameters(model: torch.nn.Module, trainable_only: bool = True) -> int:
    """Count model parameters; the headline number quoted per architecture."""
    parameters = model.parameters()
    if trainable_only:
        parameters = (p for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in parameters)


@contextmanager
def timer(label: str = "block", verbose: bool = True) -> Iterator[dict[str, float]]:
    """Time a block of code and expose the elapsed seconds to the caller.

    >>> with timer("training") as elapsed:
    ...     train()
    >>> elapsed["seconds"]
    """
    result: dict[str, float] = {"seconds": 0.0}
    start = time.perf_counter()
    try:
        yield result
    finally:
        result["seconds"] = time.perf_counter() - start
        if verbose:
            print(f"[{label}] {result['seconds']:.1f}s")


def _to_serialisable(value: Any) -> Any:
    """Recursively convert numpy/torch/dataclass values into JSON-safe types."""
    if is_dataclass(value) and not isinstance(value, type):
        return _to_serialisable(asdict(value))
    if isinstance(value, dict):
        return {str(key): _to_serialisable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_serialisable(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, Path):
        return str(value)
    return value


def save_json(payload: dict[str, Any], path: Path | str) -> Path:
    """Write ``payload`` as pretty-printed JSON, creating parent directories."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(_to_serialisable(payload), handle, indent=2, ensure_ascii=False)
    return path


def load_json(path: Path | str) -> dict[str, Any]:
    """Read a JSON file written by :func:`save_json`."""
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_predictions(
    name: str,
    logits: np.ndarray,
    targets: np.ndarray,
    directory: Path | str = config.PREDICTIONS_DIR,
) -> Path:
    """Persist raw test-set logits so that later analyses never retrain a model.

    Every downstream study (calibration, McNemar tests, error galleries) reads
    these arrays, which keeps the notebook fast and guarantees that all reported
    numbers describe exactly the same fitted model.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.npz"
    np.savez_compressed(path, logits=np.asarray(logits), targets=np.asarray(targets))
    return path


def load_predictions(
    name: str, directory: Path | str = config.PREDICTIONS_DIR
) -> tuple[np.ndarray, np.ndarray]:
    """Load logits and targets saved by :func:`save_predictions`."""
    with np.load(Path(directory) / f"{name}.npz") as archive:
        return archive["logits"], archive["targets"]


def available_predictions(directory: Path | str = config.PREDICTIONS_DIR) -> list[str]:
    """List the model names for which cached predictions exist."""
    directory = Path(directory)
    if not directory.exists():
        return []
    return sorted(path.stem for path in directory.glob("*.npz"))


def format_seconds(seconds: float) -> str:
    """Human-readable duration used in the results tables."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, remainder = divmod(seconds, 60)
    return f"{int(minutes)}m {remainder:.0f}s"

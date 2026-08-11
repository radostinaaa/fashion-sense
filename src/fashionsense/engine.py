"""The single training and evaluation loop shared by every supervised experiment.

Keeping one loop rather than one script per model is what makes the ablation
table trustworthy: when two rows differ, they differ only in the configuration
that the table says they differ in.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from . import config, data as data_module
from .augment import GPUAugmenter
from .config import TrainConfig
from .metrics import macro_f1
from .models import FashionModel


@dataclass
class History:
    """Per-epoch training curves, plus what the best epoch achieved."""

    train_loss: list[float] = field(default_factory=list)
    train_accuracy: list[float] = field(default_factory=list)
    validation_loss: list[float] = field(default_factory=list)
    validation_accuracy: list[float] = field(default_factory=list)
    validation_macro_f1: list[float] = field(default_factory=list)
    learning_rate: list[float] = field(default_factory=list)
    epoch_seconds: list[float] = field(default_factory=list)
    best_epoch: int = -1
    best_validation_macro_f1: float = 0.0

    def as_dict(self) -> dict:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


def cosine_schedule_with_warmup(
    epoch: int, total_epochs: int, warmup_epochs: int, minimum_factor: float = 0.01
) -> float:
    """Learning-rate multiplier: linear warm-up, then cosine decay.

    Warm-up keeps the first few updates small while batch-norm statistics are
    still meaningless; cosine decay then anneals to a near-zero rate so that the
    final epochs refine rather than perturb the solution.
    """
    if warmup_epochs > 0 and epoch < warmup_epochs:
        return (epoch + 1) / warmup_epochs
    progress = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
    progress = min(max(progress, 0.0), 1.0)
    return minimum_factor + (1.0 - minimum_factor) * 0.5 * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate(
    model: FashionModel,
    split: data_module.Split,
    batch_size: int = 512,
    return_embeddings: bool = False,
) -> dict[str, np.ndarray]:
    """Run the model over a split and return logits, targets and optional embeddings."""
    model.eval()
    logit_chunks: list[torch.Tensor] = []
    embedding_chunks: list[torch.Tensor] = []

    for images, _, _ in data_module.iterate_batches(split, batch_size, shuffle=False):
        output = model(images)
        logit_chunks.append(output.fine_logits.float().cpu())
        if return_embeddings:
            embedding_chunks.append(output.embedding.float().cpu())

    result = {
        "logits": torch.cat(logit_chunks).numpy(),
        "targets": split.fine.cpu().numpy(),
    }
    if return_embeddings:
        result["embeddings"] = torch.cat(embedding_chunks).numpy()
    return result


@torch.no_grad()
def _validation_pass(
    model: FashionModel, split: data_module.Split, criterion: nn.Module, batch_size: int
) -> tuple[float, float, float]:
    """Return ``(loss, accuracy, macro_f1)`` on a split."""
    model.eval()
    total_loss, n_seen = 0.0, 0
    predictions: list[torch.Tensor] = []

    for images, fine, _ in data_module.iterate_batches(split, batch_size, shuffle=False):
        output = model(images)
        loss = criterion(output.fine_logits, fine)
        total_loss += float(loss.item()) * images.shape[0]
        n_seen += images.shape[0]
        predictions.append(output.fine_logits.argmax(dim=1).cpu())

    predicted = torch.cat(predictions).numpy()
    targets = split.fine.cpu().numpy()
    return (
        total_loss / n_seen,
        float((predicted == targets).mean()),
        macro_f1(targets, predicted),
    )


def train(
    model: FashionModel,
    dataset: data_module.FashionDataset,
    settings: TrainConfig,
    augmenter: GPUAugmenter | None = None,
    device: torch.device | str = "cuda",
    verbose: bool = True,
) -> History:
    """Train ``model`` in place and return its training history.

    Model selection is done on validation macro-F1 rather than accuracy: the
    catalogue cares about every article type, including the rare and difficult
    ones, and macro-F1 refuses to hide a collapsed class behind the majority.
    The weights of the best epoch are restored before returning, so the caller
    always evaluates the selected model rather than the last one.
    """
    device = torch.device(device)
    model.to(device)

    if settings.coarse_loss_weight > 0 and not model.is_multitask:
        raise ValueError("coarse_loss_weight > 0 requires a model with a coarse head")

    fine_criterion = nn.CrossEntropyLoss(label_smoothing=settings.label_smoothing)
    coarse_criterion = nn.CrossEntropyLoss(label_smoothing=settings.label_smoothing)
    evaluation_criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings.learning_rate, weight_decay=settings.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda epoch: cosine_schedule_with_warmup(
            epoch, settings.epochs, settings.warmup_epochs
        ),
    )

    generator = torch.Generator(device=device)
    generator.manual_seed(settings.seed)

    history = History()
    best_state: dict[str, torch.Tensor] | None = None

    for epoch in range(settings.epochs):
        model.train()
        start = torch.cuda.Event(enable_timing=True) if device.type == "cuda" else None
        end = torch.cuda.Event(enable_timing=True) if device.type == "cuda" else None
        if start is not None:
            start.record()

        running_loss, running_correct, n_seen = 0.0, 0, 0

        for images, fine, coarse in data_module.iterate_batches(
            dataset.train, settings.batch_size, shuffle=True, generator=generator
        ):
            if settings.use_augmentation and augmenter is not None:
                images = augmenter(images)

            output = model(images)
            loss = fine_criterion(output.fine_logits, fine)
            if settings.coarse_loss_weight > 0 and output.coarse_logits is not None:
                loss = loss + settings.coarse_loss_weight * coarse_criterion(
                    output.coarse_logits, coarse
                )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if settings.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), settings.grad_clip)
            optimizer.step()

            running_loss += float(loss.item()) * images.shape[0]
            running_correct += int((output.fine_logits.argmax(dim=1) == fine).sum().item())
            n_seen += images.shape[0]

        validation_loss, validation_accuracy, validation_f1 = _validation_pass(
            model, dataset.validation, evaluation_criterion, batch_size=512
        )

        history.train_loss.append(running_loss / n_seen)
        history.train_accuracy.append(running_correct / n_seen)
        history.validation_loss.append(validation_loss)
        history.validation_accuracy.append(validation_accuracy)
        history.validation_macro_f1.append(validation_f1)
        history.learning_rate.append(float(optimizer.param_groups[0]["lr"]))

        if end is not None:
            end.record()
            torch.cuda.synchronize()
            history.epoch_seconds.append(start.elapsed_time(end) / 1000.0)
        else:
            history.epoch_seconds.append(float("nan"))

        # Early version compared accuracy here; F1 switched after a near-collapsed class hid behind the majority.
        if validation_f1 > history.best_validation_macro_f1:
            history.best_validation_macro_f1 = validation_f1
            history.best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

        scheduler.step()

        if verbose:
            marker = " *" if history.best_epoch == epoch else ""
            print(
                f"  epoch {epoch + 1:3d}/{settings.epochs}  "
                f"train_loss {history.train_loss[-1]:.4f}  "
                f"val_acc {validation_accuracy:.4f}  "
                f"val_macroF1 {validation_f1:.4f}{marker}"
            )

    if best_state is not None:
        model.load_state_dict(best_state)
    return history


def train_and_evaluate(
    model: FashionModel,
    dataset: data_module.FashionDataset,
    settings: TrainConfig,
    augmenter: GPUAugmenter | None = None,
    device: torch.device | str = "cuda",
    verbose: bool = True,
) -> tuple[History, dict[str, np.ndarray]]:
    """Convenience wrapper: train, then score the held-out test split once.

    The test split is touched exactly here, after model selection has finished on
    the validation split.
    """
    history = train(model, dataset, settings, augmenter=augmenter, device=device, verbose=verbose)
    predictions = evaluate(model, dataset.test, return_embeddings=True)
    return history, predictions


def save_checkpoint(model: FashionModel, name: str, settings: TrainConfig) -> str:
    """Persist weights plus the configuration that produced them."""
    config.CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    path = config.CHECKPOINTS_DIR / f"{name}.pt"
    torch.save({"state_dict": model.state_dict(), "config": settings.as_dict()}, path)
    return str(path)


def load_checkpoint(model: FashionModel, name: str, device: torch.device | str = "cpu") -> FashionModel:
    """Restore weights saved by :func:`save_checkpoint` into ``model``."""
    path = config.CHECKPOINTS_DIR / f"{name}.pt"
    payload = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(payload["state_dict"])
    model.to(device)
    return model

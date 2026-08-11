"""Component ablation: which ingredients of the final recipe actually matter?

The ladder in ``03_train_deep.py`` adds ideas cumulatively, which shows that the
final model is good but not which parts carry it. This script starts from the
full configuration and removes one component at a time, so every row answers
"what happens without this?".

All ablations share a shorter 25-epoch budget. That is stated rather than hidden:
the absolute numbers are therefore below the headline model, and only the
differences between rows are meant to be read.

    python scripts/04_ablations.py
"""

from __future__ import annotations

from dataclasses import replace

import torch

from fashionsense import config, data, engine, metrics, models, utils
from fashionsense.augment import GPUAugmenter
from fashionsense.config import AugmentConfig, TrainConfig

EPOCHS = 25

#: The complete recipe every ablation is measured against.
FULL_TRAIN = TrainConfig(
    epochs=EPOCHS, use_augmentation=True, label_smoothing=0.05, coarse_loss_weight=0.3
)
FULL_AUGMENT = AugmentConfig()
MODEL_KWARGS = {"name": "resnet", "width": 32, "blocks_per_stage": (2, 2, 2), "multitask": True}

#: label -> (training overrides, augmentation overrides, question the row answers)
ABLATIONS: dict[str, tuple[dict, dict, str]] = {
    "full recipe": ({}, {}, "reference configuration"),
    "no augmentation": (
        {"use_augmentation": False},
        {},
        "how much does the whole augmentation pipeline contribute?",
    ),
    "no label smoothing": (
        {"label_smoothing": 0.0},
        {},
        "does softening the targets help beyond regularising confidence?",
    ),
    "no multi-task head": (
        {"coarse_loss_weight": 0.0},
        {},
        "does supervising the department taxonomy help the fine task?",
    ),
    "no LR schedule": (
        {"warmup_epochs": 0},
        {},
        "how much of the gain is the warm-up rather than the model?",
    ),
    "no cut-out": (
        {},
        {"cutout_size": 0, "cutout_probability": 0.0},
        "is simulated occlusion worth its cost?",
    ),
    "no rotation": ({}, {"max_rotation_degrees": 0.0}, "does hanger tilt need to be simulated?"),
    "no crop or flip": (
        {},
        {"random_crop_padding": 0, "horizontal_flip_probability": 0.0},
        "are the cheap geometric operators the ones that matter?",
    ),
}


def run_ablation(
    label: str,
    train_overrides: dict,
    augment_overrides: dict,
    dataset: data.FashionDataset,
    device: torch.device,
) -> dict:
    """Train one ablated configuration and return its test metrics."""
    settings = replace(FULL_TRAIN, **train_overrides)
    augment_settings = replace(FULL_AUGMENT, **augment_overrides)

    utils.set_seed(settings.seed)
    model = models.build_model(**MODEL_KWARGS).to(device)
    augmenter = GPUAugmenter(augment_settings, background=dataset.background_value)

    print(f"\n=== {label} ===")
    history = engine.train(
        model, dataset, settings, augmenter=augmenter, device=device, verbose=False
    )
    predictions = engine.evaluate(model, dataset.test)
    summary = metrics.summarise(predictions["logits"], predictions["targets"])

    # Cached so the notebook can run paired significance tests between ablations.
    utils.save_predictions(f"ablation_{label.replace(' ', '_')}", predictions["logits"], predictions["targets"])

    print(
        f"  accuracy {summary['accuracy']:.4f}  macro-F1 {summary['macro_f1']:.4f}  "
        f"cost/1000 {summary['cost_per_1000']:.1f}"
    )
    return {
        "train_config": settings.as_dict(),
        "augment_config": augment_settings.__dict__,
        "best_validation_macro_f1": history.best_validation_macro_f1,
        "test": summary,
    }


def main() -> None:
    config.ensure_directories()
    device = utils.get_device()
    dataset = data.build_dataset(device=device)

    results = {}
    for label, (train_overrides, augment_overrides, question) in ABLATIONS.items():
        record = run_ablation(label, train_overrides, augment_overrides, dataset, device)
        record["question"] = question
        results[label] = record

    reference = results["full recipe"]["test"]["accuracy"]
    for label, record in results.items():
        record["delta_accuracy"] = record["test"]["accuracy"] - reference

    utils.save_json(
        {
            "epochs": EPOCHS,
            "note": (
                "All rows share a 25-epoch budget, shorter than the headline model, "
                "so only the differences between rows are meaningful."
            ),
            "results": results,
        },
        config.RESULTS_DIR / "ablations.json",
    )

    print("\n--- ablation summary (accuracy relative to the full recipe) ---")
    for label, record in sorted(results.items(), key=lambda item: item[1]["delta_accuracy"]):
        print(f"  {label:22s} {record['test']['accuracy']:.4f}  ({record['delta_accuracy']:+.4f})")
    print(f"\nWritten to {config.RESULTS_DIR / 'ablations.json'}")


if __name__ == "__main__":
    main()

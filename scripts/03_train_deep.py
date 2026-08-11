"""Train the architecture ladder and cache everything the report needs.

Each rung adds exactly one idea to the rung below it, so that the results table
reads as a sequence of answerable questions rather than a leaderboard:

    mlp               how far do we get ignoring spatial structure?
    cnn               what do weight sharing and locality buy?
    resnet            what does depth with residual connections buy?
    resnet_aug        what does augmentation plus label smoothing buy?
    resnet_multitask  does supervising the department taxonomy buy anything?

The final configuration is then retrained under three seeds, so that the report
can state run-to-run noise and the reader can judge whether the gaps above are
larger than it.

    python scripts/03_train_deep.py
"""

from __future__ import annotations

import numpy as np
import torch

from fashionsense import config, data, engine, metrics, models, utils
from fashionsense.augment import GPUAugmenter
from fashionsense.config import TrainConfig

EMBEDDINGS_DIR = config.ARTIFACTS_DIR / "embeddings"

#: name -> (model factory keyword arguments, training configuration)
LADDER: dict[str, tuple[dict, TrainConfig]] = {
    "mlp": (
        {"name": "mlp", "hidden_sizes": (512, 256), "dropout": 0.2},
        TrainConfig(epochs=40),
    ),
    "cnn": (
        {"name": "cnn", "channels": (32, 64), "embedding_dim": 128},
        TrainConfig(epochs=40),
    ),
    "resnet": (
        {"name": "resnet", "width": 32, "blocks_per_stage": (2, 2, 2)},
        TrainConfig(epochs=40),
    ),
    "resnet_aug": (
        {"name": "resnet", "width": 32, "blocks_per_stage": (2, 2, 2)},
        TrainConfig(epochs=50, use_augmentation=True, label_smoothing=0.05),
    ),
    "resnet_multitask": (
        {"name": "resnet", "width": 32, "blocks_per_stage": (2, 2, 2), "multitask": True},
        TrainConfig(
            epochs=50, use_augmentation=True, label_smoothing=0.05, coarse_loss_weight=0.3
        ),
    ),
}

#: The configuration repeated across seeds to quantify run-to-run variation.
FINAL_MODEL = "resnet_multitask"


def run_one(
    name: str,
    model_kwargs: dict,
    settings: TrainConfig,
    dataset: data.FashionDataset,
    device: torch.device,
    save_embeddings: bool = True,
) -> dict:
    """Train one configuration and persist weights, predictions and metrics."""
    utils.set_seed(settings.seed)
    model = models.build_model(**model_kwargs).to(device)
    augmenter = GPUAugmenter(background=dataset.background_value)

    print(f"\n=== {name} ({utils.count_parameters(model):,} parameters) ===")
    with utils.timer(name, verbose=False) as elapsed:
        history = engine.train(model, dataset, settings, augmenter=augmenter, device=device)

    test = engine.evaluate(model, dataset.test, return_embeddings=True)
    validation = engine.evaluate(model, dataset.validation)

    utils.save_predictions(name, test["logits"], test["targets"])
    np.savez_compressed(
        config.PREDICTIONS_DIR / f"{name}_validation.npz",
        logits=validation["logits"],
        targets=validation["targets"],
    )
    engine.save_checkpoint(model, name, settings)

    if save_embeddings:
        # The gallery for visual search is the existing catalogue: the train split.
        gallery = engine.evaluate(model, dataset.train, return_embeddings=True)
        EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            EMBEDDINGS_DIR / f"{name}.npz",
            query=test["embeddings"].astype(np.float16),
            query_labels=test["targets"],
            gallery=gallery["embeddings"].astype(np.float16),
            gallery_labels=gallery["targets"],
        )

    summary = metrics.summarise(test["logits"], test["targets"])
    record = {
        "config": settings.as_dict(),
        "model_kwargs": {key: value for key, value in model_kwargs.items()},
        "n_parameters": utils.count_parameters(model),
        "train_seconds": elapsed["seconds"],
        "history": history.as_dict(),
        "test": summary,
    }
    print(
        f"  -> test accuracy {summary['accuracy']:.4f}  "
        f"macro-F1 {summary['macro_f1']:.4f}  "
        f"cost/1000 {summary['cost_per_1000']:.1f}  "
        f"({utils.format_seconds(elapsed['seconds'])})"
    )
    return record


def main() -> None:
    config.ensure_directories()
    device = utils.get_device()
    print(f"Device: {device}")

    dataset = data.build_dataset(device=device)
    print(f"Dataset: {dataset.summary()}")

    print("\nBuilding the architecture ladder — each rung adds exactly one idea to the rung below:")
    results = {
        name: run_one(name, model_kwargs, settings, dataset, device)
        for name, (model_kwargs, settings) in LADDER.items()
    }

    print(f"\n=== repeating {FINAL_MODEL} across seeds ===")
    model_kwargs, settings = LADDER[FINAL_MODEL]
    seed_results = {}
    for seed in config.REPEAT_SEEDS:
        if seed == settings.seed:
            seed_results[seed] = results[FINAL_MODEL]["test"]
            continue
        variant = TrainConfig(**{**settings.as_dict(), "seed": seed})
        record = run_one(
            f"{FINAL_MODEL}_seed{seed}", model_kwargs, variant, dataset, device,
            save_embeddings=False,
        )
        seed_results[seed] = record["test"]
        results[f"{FINAL_MODEL}_seed{seed}"] = record

    utils.save_json(
        {
            "environment": utils.describe_environment(),
            "dataset": dataset.summary(),
            "models": results,
            "seed_study": {
                "model": FINAL_MODEL,
                "seeds": list(config.REPEAT_SEEDS),
                "accuracy": [seed_results[seed]["accuracy"] for seed in config.REPEAT_SEEDS],
                "macro_f1": [seed_results[seed]["macro_f1"] for seed in config.REPEAT_SEEDS],
            },
        },
        config.RESULTS_DIR / "deep_models.json",
    )
    print(f"\nWritten to {config.RESULTS_DIR / 'deep_models.json'}")


if __name__ == "__main__":
    main()

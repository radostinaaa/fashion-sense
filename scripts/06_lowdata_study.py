"""The cold-start study: is generative augmentation worth it for a new category?

Scenario. A retailer runs a modest catalogue - here 1 000 photographed items in
each of eight established categories - and launches two new article types with
only a handful of photographs each. The classifier has to recognise the new
types immediately, and the question is what to do about the shortage of data.

Six strategies are compared under an identical training budget:

    none                  train on what exists
    classical             crop, flip, rotate and occlude the real images
    classical-no-rotation the same, minus the operator the ablation flagged
    oversample            duplicate the few real new-class images up to parity
    generative            fill the gap with samples from a conditional VAE
    classical+generative  classical augmentation on top of the synthetic fill

Two of those exist as controls, and they are what make the result interpretable.

``oversample`` is the crucial one. Generative augmentation does two things at
once: it rebalances the class distribution, and it synthesises new pixels. Only
the second is interesting, so the comparison has to hold the first constant.
Oversampling replicates the handful of real images up to the same count the
generator produces, so it rebalances *without* synthesising. If the generative
strategy only matches oversampling, the gain was rebalancing all along.

``classical-no-rotation`` tests whether the rotation operator, which the ablation
study flagged as harmful at full data, is even more damaging when the target
classes have almost no examples.

The experiment is also designed so that the generative strategy cannot cheat. The
VAE is fitted on exactly the same restricted data the classifier sees - the eight
populated categories plus the handful of new-category images - so it has no
privileged access to anything. If it helps beyond rebalancing, the mechanism can
only be the inductive bias of a shared conditional decoder: shape and texture
regularities learned from the populated categories flowing into the sparse ones
through weights that every condition uses.

Validation is carved out of the same restricted pool, so model selection never
sees images the retailer would not have. Every configuration is repeated across
seeds, because with ten images per class the seed matters as much as the method.

    python scripts/06_lowdata_study.py
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import torch

from fashionsense import config, data, engine, generative, metrics, models, utils
from fashionsense.augment import GPUAugmenter, identity_augmenter
from fashionsense.config import AugmentConfig, TrainConfig

#: Article types treated as newly launched. Sandal and Shirt are chosen because
#: one is visually distinctive and the other is the hardest class in the dataset,
#: so the study covers both an easy and a hard cold start.
NEW_CLASSES = (5, 6)
POPULATED_PER_CLASS = 1000
NEW_CLASS_BUDGETS = (10, 25, 50, 100)
STRATEGIES = (
    "none",
    "classical",
    "classical-no-rotation",
    "oversample",
    "generative",
    "classical+generative",
)
SEEDS = (0, 1, 2)
VALIDATION_FRACTION = 0.2

CLASSIFIER_EPOCHS = 25
VAE_EPOCHS = 25
#: Synthetic images generated per new class, chosen to match a populated class.
SYNTHETIC_PER_CLASS = 800


def build_restricted_pool(
    dataset: data.FashionDataset, budget: int, seed: int
) -> tuple[data.Split, data.Split]:
    """Return ``(train, validation)`` splits for one cold-start scenario."""
    labels = dataset.train.fine.cpu().numpy()
    generator = np.random.default_rng(seed)

    selected: list[np.ndarray] = []
    for class_index in range(config.N_FINE):
        available = np.flatnonzero(labels == class_index)
        n_wanted = budget if class_index in NEW_CLASSES else POPULATED_PER_CLASS
        selected.append(generator.choice(available, size=n_wanted, replace=False))

    # Stratified train/validation carve-out from the restricted pool itself.
    train_positions, validation_positions = [], []
    for class_positions in selected:
        shuffled = generator.permutation(class_positions)
        n_validation = max(1, int(round(VALIDATION_FRACTION * len(shuffled))))
        validation_positions.append(shuffled[:n_validation])
        train_positions.append(shuffled[n_validation:])

    return (
        dataset.train.subset(np.concatenate(train_positions)),
        dataset.train.subset(np.concatenate(validation_positions)),
    )


def fit_generator(
    scenario: data.FashionDataset, device: torch.device, seed: int
) -> generative.ConditionalVAE:
    """Fit a conditional VAE on the restricted data only."""
    utils.set_seed(seed)
    model = generative.ConditionalVAE(latent_dim=32).to(device)
    generative.train_vae(model, scenario, epochs=VAE_EPOCHS, device=device, verbose=False)
    return model


def augment_with_synthetic(
    split: data.Split,
    vae: generative.ConditionalVAE,
    dataset: data.FashionDataset,
    device: torch.device,
) -> data.Split:
    """Append synthetic images of the new classes to a training split."""
    images, labels = generative.synthesise(
        vae, SYNTHETIC_PER_CLASS, classes=list(NEW_CLASSES), device=device
    )
    normalised = generative.to_normalised(images.to(device), dataset.mean, dataset.std)
    labels = labels.to(device)

    return data.Split(
        images=torch.cat([split.images, normalised]),
        fine=torch.cat([split.fine, labels]),
        coarse=torch.cat([split.coarse, torch.as_tensor(
            data.to_coarse_labels(labels.cpu().numpy()), device=device
        )]),
    )


def oversample_new_classes(split: data.Split, device: torch.device) -> data.Split:
    """Replicate the real new-class images up to the synthetic image count.

    The control for the generative strategy: it rebalances the class distribution
    by exactly the same amount, using only images that already exist. Any
    advantage the generator retains over this baseline is attributable to
    synthesis rather than to rebalancing.
    """
    labels = split.fine.cpu().numpy()
    extra_positions: list[np.ndarray] = []
    for class_index in NEW_CLASSES:
        available = np.flatnonzero(labels == class_index)
        needed = max(0, SYNTHETIC_PER_CLASS - len(available))
        if needed:
            extra_positions.append(np.resize(available, needed))
    if not extra_positions:
        return split

    positions = torch.as_tensor(np.concatenate(extra_positions), dtype=torch.long, device=device)
    return data.Split(
        images=torch.cat([split.images, split.images[positions]]),
        fine=torch.cat([split.fine, split.fine[positions]]),
        coarse=torch.cat([split.coarse, split.coarse[positions]]),
    )


def evaluate_scenario(
    train_split: data.Split,
    validation_split: data.Split,
    dataset: data.FashionDataset,
    use_classical_augmentation: bool,
    device: torch.device,
    seed: int,
    augment_settings: AugmentConfig | None = None,
) -> dict:
    """Train one classifier on a prepared scenario and score it on the real test set."""
    scenario = data.FashionDataset(
        train=train_split,
        validation=validation_split,
        test=dataset.test,
        mean=dataset.mean,
        std=dataset.std,
    )

    utils.set_seed(seed)
    model = models.build_model("resnet", width=16, blocks_per_stage=(2, 2)).to(device)
    settings = TrainConfig(
        epochs=CLASSIFIER_EPOCHS,
        batch_size=128,
        use_augmentation=use_classical_augmentation,
        seed=seed,
    )
    augmenter = (
        GPUAugmenter(augment_settings or AugmentConfig(), background=dataset.background_value)
        if use_classical_augmentation
        else identity_augmenter()
    )
    engine.train(model, scenario, settings, augmenter=augmenter, device=device, verbose=False)

    predictions = engine.evaluate(model, dataset.test)
    predicted = predictions["logits"].argmax(axis=1)
    targets = predictions["targets"]
    per_class = metrics.per_class_scores(targets, predicted)

    return {
        "accuracy": metrics.accuracy(targets, predicted),
        "macro_f1": metrics.macro_f1(targets, predicted),
        "new_class_f1": float(np.mean([per_class.f1[c] for c in NEW_CLASSES])),
        "new_class_recall": float(np.mean([per_class.recall[c] for c in NEW_CLASSES])),
        "n_train_images": int(len(train_split)),
    }


def main() -> None:
    config.ensure_directories()
    device = utils.get_device()
    dataset = data.build_dataset(device=device)

    results: dict[str, dict[int, list[dict]]] = {strategy: {} for strategy in STRATEGIES}

    for budget in NEW_CLASS_BUDGETS:
        for seed in SEEDS:
            print(f"\n=== {budget} images per new class, seed {seed} ===")
            train_split, validation_split = build_restricted_pool(dataset, budget, seed)
            scenario = data.FashionDataset(
                train=train_split,
                validation=validation_split,
                test=dataset.test,
                mean=dataset.mean,
                std=dataset.std,
            )

            print("  fitting the conditional VAE on the restricted data...")
            vae = fit_generator(scenario, device, seed)
            synthetic_split = augment_with_synthetic(train_split, vae, dataset, device)

            oversampled_split = oversample_new_classes(train_split, device)

            for strategy in STRATEGIES:
                if "generative" in strategy:
                    prepared = synthetic_split
                elif "oversample" in strategy:
                    prepared = oversampled_split
                else:
                    prepared = train_split

                record = evaluate_scenario(
                    prepared,
                    validation_split,
                    dataset,
                    use_classical_augmentation="classical" in strategy,
                    device=device,
                    seed=seed,
                    augment_settings=(
                        replace(AugmentConfig(), max_rotation_degrees=0.0)
                        if strategy == "classical-no-rotation"
                        else None
                    ),
                )
                results[strategy].setdefault(budget, []).append(record)
                print(
                    f"  {strategy:22s} accuracy {record['accuracy']:.4f}  "
                    f"new-class F1 {record['new_class_f1']:.4f}"
                )

    utils.save_json(
        {
            "new_classes": [config.FINE_CLASSES[c] for c in NEW_CLASSES],
            "new_class_indices": list(NEW_CLASSES),
            "populated_per_class": POPULATED_PER_CLASS,
            "budgets": list(NEW_CLASS_BUDGETS),
            "seeds": list(SEEDS),
            "synthetic_per_class": SYNTHETIC_PER_CLASS,
            "classifier_epochs": CLASSIFIER_EPOCHS,
            "vae_epochs": VAE_EPOCHS,
            "note": (
                "The conditional VAE is fitted on exactly the restricted data the "
                "classifier sees, so it has no privileged access to the held-out "
                "images. Validation is carved from the same restricted pool. The "
                "'oversample' strategy rebalances the classes by the same amount "
                "using only real images, and is therefore the control that separates "
                "the benefit of synthesis from the benefit of rebalancing."
            ),
            "results": results,
        },
        config.RESULTS_DIR / "lowdata_study.json",
    )
    print(f"\nWritten to {config.RESULTS_DIR / 'lowdata_study.json'}")


if __name__ == "__main__":
    main()

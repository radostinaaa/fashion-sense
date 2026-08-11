"""Downstream analyses on the already-trained models: search, calibration, robustness.

Nothing here trains a classifier. Every number is computed from the checkpoints
and cached predictions written by ``03_train_deep.py``, which is what guarantees
that the retrieval quality, the calibration curve and the robustness sweep all
describe exactly the same fitted models as the accuracy table.

    python scripts/07_downstream.py
"""

from __future__ import annotations

import numpy as np
import torch

from fashionsense import (
    calibration,
    config,
    data,
    engine,
    metrics,
    models,
    retrieval,
    robustness,
    utils,
)

EMBEDDINGS_DIR = config.ARTIFACTS_DIR / "embeddings"

#: Checkpoint name -> keyword arguments needed to rebuild the architecture.
TRAINED_MODELS = {
    "cnn": {"name": "cnn", "channels": (32, 64), "embedding_dim": 128},
    "resnet": {"name": "resnet", "width": 32, "blocks_per_stage": (2, 2, 2)},
    "resnet_aug": {"name": "resnet", "width": 32, "blocks_per_stage": (2, 2, 2)},
    "resnet_multitask": {
        "name": "resnet",
        "width": 32,
        "blocks_per_stage": (2, 2, 2),
        "multitask": True,
    },
}

#: Models whose embedding spaces are compared for visual search.
RETRIEVAL_MODELS = ("cnn", "resnet", "resnet_multitask")
#: Models compared under corruption; the pair isolates the effect of augmentation.
ROBUSTNESS_MODELS = ("resnet", "resnet_multitask")


def load_model(name: str, device: torch.device) -> models.FashionModel:
    """Rebuild an architecture and load its trained weights."""
    model = models.build_model(**TRAINED_MODELS[name])
    engine.load_checkpoint(model, name, device=device)
    return model.eval()


def run_retrieval(dataset: data.FashionDataset, device: torch.device) -> dict:
    """Score every embedding space, plus the raw-pixel control."""
    print("\n=== visual search ===")
    results: dict[str, dict] = {}

    # Control: cosine similarity on raw pixels, which is what a naive
    # implementation would ship. Any learned embedding has to beat it.
    query_pixels = retrieval.pixel_baseline_embeddings(dataset.test.images.cpu().numpy())
    gallery_pixels = retrieval.pixel_baseline_embeddings(dataset.train.images.cpu().numpy())
    report, _, _ = retrieval.evaluate_retrieval(
        query_pixels,
        dataset.test.fine.cpu().numpy(),
        gallery_pixels,
        dataset.train.fine.cpu().numpy(),
        k=10,
        device=device,
    )
    results["raw pixels"] = report.as_dict()
    print(f"  raw pixels        P@10 {report.precision_at_10:.4f}  mAP@10 {report.map_at_10:.4f}")

    for name in RETRIEVAL_MODELS:
        with np.load(EMBEDDINGS_DIR / f"{name}.npz") as archive:
            report, indices, _ = retrieval.evaluate_retrieval(
                archive["query"].astype(np.float32),
                archive["query_labels"],
                archive["gallery"].astype(np.float32),
                archive["gallery_labels"],
                k=10,
                device=device,
            )
        results[name] = report.as_dict()
        print(f"  {name:17s} P@10 {report.precision_at_10:.4f}  mAP@10 {report.map_at_10:.4f}")

        if name == RETRIEVAL_MODELS[-1]:
            np.savez_compressed(
                config.PREDICTIONS_DIR / "retrieval_neighbours.npz",
                indices=indices,
                model=np.array([name]),
            )
    return results


def run_calibration() -> dict:
    """Fit temperature on validation logits and report the effect on test."""
    print("\n=== calibration ===")
    results = {}
    for name in TRAINED_MODELS:
        test_logits, test_targets = utils.load_predictions(name)
        with np.load(config.PREDICTIONS_DIR / f"{name}_validation.npz") as archive:
            validation_logits, validation_targets = archive["logits"], archive["targets"]

        report, scaled = calibration.calibrate(
            validation_logits, validation_targets, test_logits, test_targets
        )
        results[name] = report.as_dict()
        # The automation rate is what calibration is for, so report it both ways.
        results[name]["automation_before"] = metrics.automation_rate(
            metrics.softmax(test_logits), test_targets, 0.99
        )["coverage"]
        results[name]["automation_after"] = metrics.automation_rate(
            metrics.softmax(scaled), test_targets, 0.99
        )["coverage"]

        np.savez_compressed(
            config.PREDICTIONS_DIR / f"{name}_calibrated.npz",
            logits=scaled,
            targets=test_targets,
        )
        print(
            f"  {name:17s} T {report.temperature:.3f}  "
            f"ECE {report.ece_before * 100:.2f}% -> {report.ece_after * 100:.2f}%"
        )
    return results


def run_robustness(dataset: data.FashionDataset, device: torch.device) -> dict:
    """Sweep the corruption suite for the models that isolate augmentation."""
    print("\n=== robustness ===")
    results = {}
    for name in ROBUSTNESS_MODELS:
        model = load_model(name, device)
        logits, targets = utils.load_predictions(name)
        clean = metrics.accuracy(targets, logits.argmax(axis=1))

        sweep = robustness.run_robustness_suite(
            model, dataset.test, dataset.background_value, seed=config.SEED
        )
        summary = robustness.robustness_summary(sweep, clean)
        results[name] = {"sweep": sweep, "summary": summary}
        print(
            f"  {name:17s} clean {clean:.4f}  "
            f"mean corrupted {summary['mean_corrupted_accuracy']:.4f}  "
            f"worst: {summary['worst_corruption']}"
        )
    return results


def run_embedding_projection(device: torch.device, n_samples: int = 3000) -> None:
    """Project test embeddings to 2-D with t-SNE and cache them for the figure."""
    print("\n=== embedding projection ===")
    from sklearn.manifold import TSNE

    with np.load(EMBEDDINGS_DIR / "resnet_multitask.npz") as archive:
        embeddings = archive["query"].astype(np.float32)[:n_samples]
        labels = archive["query_labels"][:n_samples]

    projection = TSNE(
        n_components=2, perplexity=30, init="pca", random_state=config.SEED
    ).fit_transform(embeddings)

    np.savez_compressed(
        config.PREDICTIONS_DIR / "tsne_projection.npz", coordinates=projection, labels=labels
    )
    print(f"  projected {len(projection)} test embeddings")


def main() -> None:
    config.ensure_directories()
    device = utils.get_device()
    dataset = data.build_dataset(device=device)

    results = {
        "retrieval": run_retrieval(dataset, device),
        "calibration": run_calibration(),
        "robustness": run_robustness(dataset, device),
    }
    run_embedding_projection(device)

    utils.save_json(results, config.RESULTS_DIR / "downstream.json")
    print(f"\nWritten to {config.RESULTS_DIR / 'downstream.json'}")


if __name__ == "__main__":
    main()

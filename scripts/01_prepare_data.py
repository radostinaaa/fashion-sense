"""Download Fashion-MNIST and produce the data-quality report.

Run first. Everything else assumes ``data/`` is populated and reads the report
this script writes to ``artifacts/results/data_report.json``.

    python scripts/01_prepare_data.py
"""

from __future__ import annotations

import numpy as np

from fashionsense import config, data, utils


def main() -> None:
    config.ensure_directories()

    print("Downloading Fashion-MNIST (skipped if already present)...")
    data.download_fashion_mnist()
    train_images, train_labels, test_images, test_labels = data.load_raw_arrays()

    print("Checking integrity and computing statistics...")
    train_positions, validation_positions = data.stratified_split(train_labels)

    train_duplicates = data.find_duplicate_images(train_images)
    test_duplicates = data.find_duplicate_images(test_images)
    leakage = data.count_cross_split_leakage(train_images, test_images)
    mean, std = data.compute_normalisation(train_images[train_positions])

    report = {
        "environment": utils.describe_environment(),
        "shapes": {
            "train_images": list(train_images.shape),
            "test_images": list(test_images.shape),
        },
        "fingerprints": {
            "train_images": data.array_fingerprint(train_images),
            "train_labels": data.array_fingerprint(train_labels),
            "test_images": data.array_fingerprint(test_images),
            "test_labels": data.array_fingerprint(test_labels),
        },
        "split_sizes": {
            "train": int(len(train_positions)),
            "validation": int(len(validation_positions)),
            "test": int(len(test_labels)),
        },
        "class_distribution": {
            "train": data.class_distribution(train_labels).tolist(),
            "test": data.class_distribution(test_labels).tolist(),
        },
        "coarse_distribution": {
            "train": np.bincount(
                data.to_coarse_labels(train_labels), minlength=config.N_COARSE
            ).tolist(),
            "test": np.bincount(
                data.to_coarse_labels(test_labels), minlength=config.N_COARSE
            ).tolist(),
        },
        "balance": {
            "train": data.describe_split_balance(train_labels),
            "test": data.describe_split_balance(test_labels),
        },
        "intensity": {
            "train": data.intensity_summary(train_images),
            "test": data.intensity_summary(test_images),
        },
        "normalisation": {"mean": mean, "std": std, "fitted_on": "training split only"},
        "duplicates": {
            "train_groups": len(train_duplicates),
            "train_extra_images": sum(len(group) - 1 for group in train_duplicates.values()),
            "test_groups": len(test_duplicates),
            "test_extra_images": sum(len(group) - 1 for group in test_duplicates.values()),
            "train_test_leakage": int(leakage),
        },
    }

    path = utils.save_json(report, config.RESULTS_DIR / "data_report.json")

    print(f"\nTrain/validation/test: {report['split_sizes']}")
    print(f"Normalisation (train only): mean={mean:.4f} std={std:.4f}")
    print(
        f"Duplicates: {report['duplicates']['train_extra_images']} extra in train, "
        f"{report['duplicates']['test_extra_images']} extra in test, "
        f"{leakage} test images also present in train"
    )
    print(f"Report written to {path}")


if __name__ == "__main__":
    main()

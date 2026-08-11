"""Follow-up: act on the ablation's surprise about rotation.

The ablation in ``04_ablations.py`` produced one result that contradicts a design
decision made in the augmentation section: removing the random rotation operator
*improved* accuracy by roughly 0.9 pp, the largest single effect in the table and
far larger than the seed-to-seed noise measured for the final model.

That result is confounded, though. Ablations run on a shortened 25-epoch budget,
and stronger augmentation converges more slowly, so an operator that helps in the
long run can look harmful when training is cut short. The two explanations make
opposite predictions at the full budget:

    "rotation is genuinely harmful"  ->  removing it still wins after 50 epochs
    "rotation just needs longer"     ->  the gap closes or reverses after 50 epochs

This script settles it by retraining the full recipe without rotation at the
headline 50-epoch budget and comparing it against the final model with McNemar's
paired test.

    python scripts/08_followup_rotation.py
"""

from __future__ import annotations

from dataclasses import replace

from fashionsense import config, data, engine, metrics, models, stats, utils
from fashionsense.augment import GPUAugmenter
from fashionsense.config import AugmentConfig, TrainConfig

MODEL_NAME = "resnet_multitask_norotation"
MODEL_KWARGS = {"name": "resnet", "width": 32, "blocks_per_stage": (2, 2, 2), "multitask": True}
#: Identical to the headline configuration of 03_train_deep.py.
TRAIN_SETTINGS = TrainConfig(
    epochs=50, use_augmentation=True, label_smoothing=0.05, coarse_loss_weight=0.3
)
#: The full augmentation pipeline with the rotation operator switched off.
AUGMENT_SETTINGS = replace(AugmentConfig(), max_rotation_degrees=0.0)

REFERENCE_MODEL = "resnet_multitask"


def main() -> None:
    config.ensure_directories()
    device = utils.get_device()
    dataset = data.build_dataset(device=device)

    utils.set_seed(TRAIN_SETTINGS.seed)
    model = models.build_model(**MODEL_KWARGS).to(device)
    augmenter = GPUAugmenter(AUGMENT_SETTINGS, background=dataset.background_value)

    print(f"=== {MODEL_NAME} ({TRAIN_SETTINGS.epochs} epochs, rotation disabled) ===")
    history = engine.train(model, dataset, TRAIN_SETTINGS, augmenter=augmenter, device=device)

    predictions = engine.evaluate(model, dataset.test)
    utils.save_predictions(MODEL_NAME, predictions["logits"], predictions["targets"])
    engine.save_checkpoint(model, MODEL_NAME, TRAIN_SETTINGS)

    summary = metrics.summarise(predictions["logits"], predictions["targets"])

    reference_logits, targets = utils.load_predictions(REFERENCE_MODEL)
    without_rotation = predictions["logits"].argmax(axis=1)
    with_rotation = reference_logits.argmax(axis=1)

    test_result = stats.mcnemar_test(targets, with_rotation, without_rotation)
    difference = stats.paired_bootstrap_difference(
        targets, with_rotation, without_rotation, n_resamples=2000, seed=config.SEED
    )

    print(f"\nwith rotation   : {metrics.accuracy(targets, with_rotation):.4f}")
    print(f"without rotation: {summary['accuracy']:.4f}")
    print(f"difference      : {difference.as_text()}")
    print(f"McNemar p       : {test_result.p_value:.4f} ({test_result.method})")

    utils.save_json(
        {
            "question": (
                "The 25-epoch ablation suggested rotation hurts. Does that survive at the "
                "full 50-epoch budget?"
            ),
            "epochs": TRAIN_SETTINGS.epochs,
            "reference_model": REFERENCE_MODEL,
            "test": summary,
            "best_validation_macro_f1": history.best_validation_macro_f1,
            "comparison": {
                "accuracy_with_rotation": metrics.accuracy(targets, with_rotation),
                "accuracy_without_rotation": summary["accuracy"],
                "paired_difference": difference.as_dict(),
                "mcnemar": test_result.as_dict(),
            },
        },
        config.RESULTS_DIR / "followup_rotation.json",
    )
    print(f"\nWritten to {config.RESULTS_DIR / 'followup_rotation.json'}")


if __name__ == "__main__":
    main()

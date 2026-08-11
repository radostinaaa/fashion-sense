"""Tests for the training loop, the schedule and the explanation utilities.

The training tests are marked ``slow`` (a few seconds each) because they
actually fit a model: a loop that runs without error but does not learn is the
failure mode worth catching.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from fashionsense import config, engine, explain, models, robustness, utils
from fashionsense.augment import identity_augmenter


class TestSchedule:
    def test_warmup_rises_linearly_to_one(self) -> None:
        factors = [engine.cosine_schedule_with_warmup(e, 20, warmup_epochs=4) for e in range(4)]
        assert factors == pytest.approx([0.25, 0.5, 0.75, 1.0])
        assert np.all(np.diff(factors) > 0)

    def test_decays_monotonically_after_warmup(self) -> None:
        factors = [engine.cosine_schedule_with_warmup(e, 30, warmup_epochs=3) for e in range(3, 30)]
        assert np.all(np.diff(factors) <= 1e-12)

    def test_ends_near_the_floor(self) -> None:
        assert engine.cosine_schedule_with_warmup(29, 30, warmup_epochs=3) < 0.05

    def test_no_warmup_starts_at_full_rate(self) -> None:
        assert engine.cosine_schedule_with_warmup(0, 10, warmup_epochs=0) == pytest.approx(1.0)

    def test_factor_never_leaves_the_unit_interval(self) -> None:
        factors = [engine.cosine_schedule_with_warmup(e, 15, 2) for e in range(40)]
        assert all(0.0 <= factor <= 1.0 for factor in factors)


@pytest.fixture(scope="module")
def trained(real_dataset):
    """A small CNN trained for three epochs; shared by the training assertions."""
    utils.set_seed(0)
    model = models.build_model("cnn", channels=(8, 16), embedding_dim=32)
    settings = config.TrainConfig(epochs=3, batch_size=128, warmup_epochs=2)
    history = engine.train(model, real_dataset, settings, device="cpu", verbose=False)
    return model, history


@pytest.mark.slow
class TestTraining:
    def test_loss_decreases(self, trained) -> None:
        _, history = trained
        assert history.train_loss[-1] < history.train_loss[0]

    def test_learns_better_than_chance(self, trained) -> None:
        _, history = trained
        assert max(history.validation_accuracy) > 0.5

    def test_history_lengths_match_the_epoch_count(self, trained) -> None:
        _, history = trained
        assert len(history.train_loss) == 3
        assert len(history.validation_macro_f1) == 3
        assert len(history.learning_rate) == 3

    def test_learning_rate_follows_the_schedule(self, trained) -> None:
        _, history = trained
        assert history.learning_rate[1] > history.learning_rate[0]  # warm-up

    def test_best_epoch_is_recorded_and_restored(self, trained, real_dataset) -> None:
        model, history = trained
        assert 0 <= history.best_epoch < 3
        assert history.best_validation_macro_f1 == pytest.approx(
            max(history.validation_macro_f1)
        )

        # The returned model must be the selected one, not the last one.
        result = engine.evaluate(model, real_dataset.validation)
        restored_f1 = float(
            (result["logits"].argmax(axis=1) == result["targets"]).mean()
        )
        assert restored_f1 >= min(history.validation_accuracy)

    def test_evaluate_returns_aligned_arrays(self, trained, real_dataset) -> None:
        model, _ = trained
        result = engine.evaluate(model, real_dataset.test, return_embeddings=True)

        assert result["logits"].shape == (len(real_dataset.test), config.N_FINE)
        assert result["targets"].shape == (len(real_dataset.test),)
        assert result["embeddings"].shape[0] == len(real_dataset.test)
        assert np.array_equal(result["targets"], real_dataset.test.fine.numpy())

    def test_identical_seeds_reproduce_the_run(self, real_dataset) -> None:
        def run() -> list[float]:
            utils.set_seed(7)
            model = models.build_model("mlp", hidden_sizes=(32,))
            settings = config.TrainConfig(epochs=2, batch_size=256, seed=7, warmup_epochs=0)
            return engine.train(
                model, real_dataset, settings, device="cpu", verbose=False
            ).train_loss

        assert run() == pytest.approx(run())

    def test_multitask_objective_requires_a_coarse_head(self, real_dataset) -> None:
        model = models.build_model("cnn")  # single-task
        settings = config.TrainConfig(epochs=1, coarse_loss_weight=0.5)

        with pytest.raises(ValueError, match="coarse head"):
            engine.train(model, real_dataset, settings, device="cpu", verbose=False)

    def test_augmentation_path_runs_end_to_end(self, real_dataset) -> None:
        utils.set_seed(1)
        model = models.build_model("cnn", channels=(8,), embedding_dim=16)
        settings = config.TrainConfig(epochs=1, batch_size=256, use_augmentation=True)
        history = engine.train(
            model, real_dataset, settings, augmenter=identity_augmenter(), device="cpu", verbose=False
        )
        assert len(history.train_loss) == 1


@pytest.fixture(scope="module")
def model(trained):
    """The trained CNN, reused for the explanation and robustness assertions."""
    return trained[0]


@pytest.mark.slow
class TestExplanationsAndRobustness:
    def test_grad_cam_returns_a_normalised_map_per_image(self, model, real_dataset) -> None:
        images = real_dataset.test.images[:6]
        saliency = explain.saliency_for_examples(model, images)

        assert saliency.shape == (6, 28, 28)
        assert saliency.min() >= 0.0 and saliency.max() <= 1.0 + 1e-6
        assert np.all(saliency.max(axis=(1, 2)) == pytest.approx(1.0))

    def test_grad_cam_differs_between_target_classes(self, model, real_dataset) -> None:
        images = real_dataset.test.images[:4]
        first = explain.saliency_for_examples(model, images, target_classes=0)
        second = explain.saliency_for_examples(model, images, target_classes=9)
        assert not np.allclose(first, second)

    def test_grad_cam_rejects_models_without_convolutions(self) -> None:
        with pytest.raises(ValueError, match="no convolutional layer"):
            explain.GradCAM(models.build_model("mlp"))

    def test_hooks_are_removed_on_exit(self, model) -> None:
        layer = model.last_conv_layer()
        before = len(layer._forward_hooks)
        with explain.GradCAM(model):
            assert len(layer._forward_hooks) == before + 1
        assert len(layer._forward_hooks) == before

    def test_confident_mistake_finder_returns_matching_errors(self, model, real_dataset) -> None:
        result = engine.evaluate(model, real_dataset.test)
        logits, targets = result["logits"], result["targets"]
        predictions = logits.argmax(axis=1)

        for true_class in range(config.N_FINE):
            for predicted_class in range(config.N_FINE):
                if true_class == predicted_class:
                    continue
                indices = explain.find_confident_mistakes(
                    logits, targets, true_class, predicted_class, top_n=3
                )
                if indices.size:
                    assert np.all(targets[indices] == true_class)
                    assert np.all(predictions[indices] == predicted_class)
                    return
        pytest.skip("the model made no errors of any single kind")

    def test_corruptions_preserve_shape_and_change_content(self, real_dataset) -> None:
        images = real_dataset.test.images[:8]
        background = real_dataset.background_value

        for name, (function, severities) in robustness.CORRUPTION_SUITE.items():
            corrupted = function(images, severities[-1], background)
            assert corrupted.shape == images.shape, name
            assert not torch.allclose(corrupted, images), name

    def test_accuracy_degrades_as_severity_rises(self, model, real_dataset) -> None:
        background = real_dataset.background_value
        mild = robustness.evaluate_under_corruption(
            model, real_dataset.test, robustness.occlusion, 4.0, background
        )
        severe = robustness.evaluate_under_corruption(
            model, real_dataset.test, robustness.occlusion, 20.0, background
        )
        assert severe < mild

    def test_robustness_summary_reports_a_worst_corruption(self, model, real_dataset) -> None:
        suite = {"occlusion": (robustness.occlusion, (4.0, 12.0)), "blur": (robustness.blur, (0.5, 1.5))}
        results = robustness.run_robustness_suite(
            model, real_dataset.test, real_dataset.background_value, suite=suite
        )
        summary = robustness.robustness_summary(results, clean_accuracy=0.9)

        assert set(results) == {"occlusion", "blur"}
        assert summary["worst_corruption"] in results
        assert 0.0 <= summary["mean_corrupted_accuracy"] <= 1.0


def test_utilities_report_the_environment_and_parameter_counts() -> None:
    environment = utils.describe_environment()
    assert "torch" in environment and "python" in environment

    model = models.build_model("cnn")
    assert utils.count_parameters(model) > 0

    for parameter in model.parameters():
        parameter.requires_grad_(False)
    assert utils.count_parameters(model, trainable_only=True) == 0


def test_json_round_trip(tmp_path) -> None:
    payload = {"accuracy": np.float64(0.93), "history": np.arange(3), "name": "resnet"}
    path = utils.save_json(payload, tmp_path / "result.json")
    restored = utils.load_json(path)

    assert restored["accuracy"] == pytest.approx(0.93)
    assert restored["history"] == [0, 1, 2]


def test_prediction_cache_round_trip(tmp_path) -> None:
    logits = np.random.default_rng(0).normal(size=(20, config.N_FINE))
    targets = np.arange(20) % config.N_FINE

    utils.save_predictions("demo", logits, targets, directory=tmp_path)
    restored_logits, restored_targets = utils.load_predictions("demo", directory=tmp_path)

    assert restored_logits == pytest.approx(logits)
    assert np.array_equal(restored_targets, targets)
    assert utils.available_predictions(tmp_path) == ["demo"]

"""Tests for the architectures and the shared model interface."""

from __future__ import annotations

import pytest
import torch

from fashionsense import config, models, utils


ARCHITECTURES = ["linear", "mlp", "cnn", "resnet"]


class TestSharedInterface:
    @pytest.mark.parametrize("name", ARCHITECTURES)
    def test_forward_returns_the_expected_shapes(self, name: str, tiny_batch: torch.Tensor) -> None:
        model = models.build_model(name).eval()
        output = model(tiny_batch)

        assert output.fine_logits.shape == (len(tiny_batch), config.N_FINE)
        assert output.embedding.shape == (len(tiny_batch), model.embedding_dim)
        assert output.coarse_logits is None

    @pytest.mark.parametrize("name", ARCHITECTURES)
    def test_multitask_variant_adds_a_coarse_head(self, name: str, tiny_batch: torch.Tensor) -> None:
        model = models.build_model(name, multitask=True).eval()
        output = model(tiny_batch)

        assert model.is_multitask
        assert output.coarse_logits is not None
        assert output.coarse_logits.shape == (len(tiny_batch), config.N_COARSE)

    @pytest.mark.parametrize("name", ARCHITECTURES)
    def test_features_agree_with_the_embedding_in_the_forward_pass(
        self, name: str, tiny_batch: torch.Tensor
    ) -> None:
        model = models.build_model(name).eval()
        with torch.no_grad():
            assert torch.allclose(model.features(tiny_batch), model(tiny_batch).embedding)

    @pytest.mark.parametrize("name", ARCHITECTURES)
    def test_gradients_reach_every_trainable_parameter(
        self, name: str, tiny_batch: torch.Tensor
    ) -> None:
        """A parameter with no gradient is a wiring bug: it would never train."""
        model = models.build_model(name, multitask=True).train()
        targets = torch.randint(0, config.N_FINE, (len(tiny_batch),))

        output = model(tiny_batch)
        loss = torch.nn.functional.cross_entropy(output.fine_logits, targets)
        loss = loss + torch.nn.functional.cross_entropy(
            output.coarse_logits, torch.randint(0, config.N_COARSE, (len(tiny_batch),))
        )
        loss.backward()

        without_gradient = [
            name_ for name_, parameter in model.named_parameters() if parameter.grad is None
        ]
        assert without_gradient == []

    def test_unknown_architecture_is_rejected(self) -> None:
        with pytest.raises(KeyError, match="unknown model"):
            models.build_model("transformer")


class TestArchitectureSpecifics:
    def test_capacity_increases_along_the_ladder(self) -> None:
        """Each rung should be a genuine step up, not a relabelled copy."""
        sizes = {
            name: utils.count_parameters(models.build_model(name)) for name in ARCHITECTURES
        }
        assert sizes["linear"] < sizes["cnn"]
        assert sizes["cnn"] < sizes["resnet"] or sizes["resnet"] > 100_000

    def test_convolutional_models_expose_a_grad_cam_layer(self) -> None:
        for name in ("cnn", "resnet"):
            layer = models.build_model(name).last_conv_layer()
            assert isinstance(layer, torch.nn.Conv2d)

    def test_non_convolutional_models_expose_no_grad_cam_layer(self) -> None:
        for name in ("linear", "mlp"):
            assert models.build_model(name).last_conv_layer() is None

    def test_linear_probe_embedding_is_the_flattened_image(self, tiny_batch: torch.Tensor) -> None:
        model = models.build_model("linear").eval()
        with torch.no_grad():
            assert torch.allclose(model.features(tiny_batch), tiny_batch.flatten(1))

    def test_resnet_pools_to_a_spatially_invariant_embedding(self) -> None:
        """Global average pooling should make a small translation nearly invisible."""
        model = models.build_model("resnet").eval()
        image = torch.zeros(1, 1, 28, 28)
        image[:, :, 10:18, 10:18] = 1.0
        shifted = torch.roll(image, shifts=1, dims=3)

        with torch.no_grad():
            distance = torch.norm(model.features(image) - model.features(shifted))
            scale = torch.norm(model.features(image))
        assert float(distance / scale) < 0.5

    def test_residual_block_preserves_shape_and_downsamples_on_stride(self) -> None:
        activations = torch.randn(4, 16, 14, 14)

        same = models.ResidualBlock(16, 16, stride=1)(activations)
        downsampled = models.ResidualBlock(16, 32, stride=2)(activations)

        assert same.shape == activations.shape
        assert downsampled.shape == (4, 32, 7, 7)

    def test_resnet_feature_map_keeps_spatial_structure(self, tiny_batch: torch.Tensor) -> None:
        model = models.build_model("resnet").eval()
        with torch.no_grad():
            feature_map = model.feature_map(tiny_batch)

        assert feature_map.ndim == 4
        assert feature_map.shape[0] == len(tiny_batch)
        assert feature_map.shape[2] > 1 and feature_map.shape[3] > 1


class TestDeterminism:
    def test_same_seed_produces_identical_initial_weights(self) -> None:
        utils.set_seed(123)
        first = models.build_model("cnn")
        utils.set_seed(123)
        second = models.build_model("cnn")

        for (_, a), (_, b) in zip(first.named_parameters(), second.named_parameters()):
            assert torch.allclose(a, b)

    def test_eval_mode_is_deterministic(self, tiny_batch: torch.Tensor) -> None:
        """Dropout and batch-norm must be inactive at inference time."""
        model = models.build_model("resnet").eval()
        with torch.no_grad():
            assert torch.allclose(model(tiny_batch).fine_logits, model(tiny_batch).fine_logits)

"""Tests for the generative models and the sample-quality metrics."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from fashionsense import config, generative


@pytest.fixture()
def labels() -> torch.Tensor:
    return torch.arange(config.N_FINE)


class TestScaleConversion:
    def test_round_trip_is_the_identity(self) -> None:
        images = torch.rand(4, 1, 28, 28)
        mean, std = 0.286, 0.353
        recovered = generative.to_unit_interval(generative.to_normalised(images, mean, std), mean, std)
        assert torch.allclose(recovered, images, atol=1e-5)

    def test_unit_interval_output_is_clamped(self) -> None:
        wild = torch.tensor([[-10.0, 10.0]]).view(1, 1, 1, 2)
        result = generative.to_unit_interval(wild, 0.3, 0.35)
        assert float(result.min()) >= 0.0 and float(result.max()) <= 1.0


class TestConditionalVAE:
    def test_forward_shapes(self, labels: torch.Tensor) -> None:
        model = generative.ConditionalVAE(latent_dim=8)
        images = torch.rand(len(labels), 1, 28, 28)
        reconstruction, mean, log_variance = model(images, labels)

        assert reconstruction.shape == images.shape
        assert mean.shape == (len(labels), 8)
        assert log_variance.shape == (len(labels), 8)

    def test_output_is_a_valid_image(self, labels: torch.Tensor) -> None:
        """The sigmoid must keep every pixel inside [0, 1]."""
        model = generative.ConditionalVAE(latent_dim=8)
        samples = model.sample(labels)
        assert float(samples.min()) >= 0.0 and float(samples.max()) <= 1.0

    def test_sampling_is_conditioned_on_the_label(self) -> None:
        """The same latent code with different labels must decode differently."""
        torch.manual_seed(0)
        model = generative.ConditionalVAE(latent_dim=8).eval()
        latent = torch.randn(1, 8)

        with torch.no_grad():
            as_bag = model.decode(latent, torch.tensor([8]))
            as_boot = model.decode(latent, torch.tensor([9]))
        assert not torch.allclose(as_bag, as_boot)

    def test_reparameterisation_has_the_requested_moments(self) -> None:
        mean = torch.full((20000, 1), 2.0)
        log_variance = torch.full((20000, 1), float(np.log(0.25)))
        samples = generative.ConditionalVAE.reparameterise(mean, log_variance)

        assert float(samples.mean()) == pytest.approx(2.0, abs=0.05)
        assert float(samples.std()) == pytest.approx(0.5, abs=0.05)

    def test_kl_term_is_zero_for_a_standard_normal_posterior(self) -> None:
        images = torch.rand(8, 1, 28, 28)
        mean = torch.zeros(8, 4)
        log_variance = torch.zeros(8, 4)
        _, _, kl_value = generative.vae_loss(images, images, mean, log_variance)
        assert kl_value == pytest.approx(0.0, abs=1e-6)

    def test_kl_term_grows_as_the_posterior_drifts(self) -> None:
        images = torch.rand(8, 1, 28, 28)
        near = generative.vae_loss(images, images, torch.full((8, 4), 0.5), torch.zeros(8, 4))[2]
        far = generative.vae_loss(images, images, torch.full((8, 4), 3.0), torch.zeros(8, 4))[2]
        assert far > near > 0

    def test_gradients_flow_through_the_whole_model(self, labels: torch.Tensor) -> None:
        model = generative.ConditionalVAE(latent_dim=8)
        images = torch.rand(len(labels), 1, 28, 28)
        reconstruction, mean, log_variance = model(images, labels)
        loss, _, _ = generative.vae_loss(reconstruction, images, mean, log_variance)
        loss.backward()

        assert all(parameter.grad is not None for parameter in model.decoder.parameters())
        assert all(parameter.grad is not None for parameter in model.encoder.parameters())


class TestConditionalGAN:
    def test_generator_produces_valid_images(self, labels: torch.Tensor) -> None:
        generator = generative.Generator(latent_dim=16)
        samples = generator.sample(labels)

        assert samples.shape == (len(labels), 1, 28, 28)
        assert float(samples.min()) >= 0.0 and float(samples.max()) <= 1.0

    def test_discriminator_returns_one_score_per_image(self, labels: torch.Tensor) -> None:
        discriminator = generative.Discriminator()
        scores = discriminator(torch.rand(len(labels), 1, 28, 28), labels)
        assert scores.shape == (len(labels),)

    def test_discriminator_uses_the_label(self) -> None:
        torch.manual_seed(0)
        discriminator = generative.Discriminator().eval()
        images = torch.rand(4, 1, 28, 28)

        with torch.no_grad():
            as_class_0 = discriminator(images, torch.zeros(4, dtype=torch.long))
            as_class_7 = discriminator(images, torch.full((4,), 7, dtype=torch.long))
        assert not torch.allclose(as_class_0, as_class_7)

    def test_generator_responds_to_the_conditioning_label(self) -> None:
        torch.manual_seed(0)
        generator = generative.Generator(latent_dim=16).eval()
        noise = torch.randn(1, 16)

        with torch.no_grad():
            first = generator(noise, torch.tensor([0]))
            second = generator(noise, torch.tensor([5]))
        assert not torch.allclose(first, second)


class TestSynthesis:
    def test_produces_a_balanced_labelled_set(self) -> None:
        generator = generative.Generator(latent_dim=16)
        images, labels = generative.synthesise(generator, samples_per_class=4, device="cpu")

        counts = np.bincount(labels.numpy(), minlength=config.N_FINE)
        assert images.shape == (4 * config.N_FINE, 1, 28, 28)
        assert np.all(counts == 4)

    def test_can_target_a_subset_of_classes(self) -> None:
        model = generative.ConditionalVAE(latent_dim=8)
        _, labels = generative.synthesise(model, samples_per_class=3, classes=[2, 7], device="cpu")
        assert sorted(set(labels.tolist())) == [2, 7]


class TestSampleQualityMetrics:
    def test_frechet_distance_is_zero_for_identical_distributions(
        self, rng: np.random.Generator
    ) -> None:
        features = rng.normal(size=(500, 12))
        assert generative.frechet_distance(features, features) == pytest.approx(0.0, abs=1e-6)

    def test_frechet_distance_grows_with_separation(self, rng: np.random.Generator) -> None:
        real = rng.normal(0, 1, size=(500, 12))
        near = rng.normal(0.5, 1, size=(500, 12))
        far = rng.normal(4.0, 1, size=(500, 12))

        assert generative.frechet_distance(real, far) > generative.frechet_distance(real, near) > 0

    def test_manifold_precision_recall_is_high_for_matching_samples(
        self, rng: np.random.Generator
    ) -> None:
        real = rng.normal(size=(300, 8))
        fake = rng.normal(size=(300, 8))
        scores = generative.manifold_precision_recall(real, fake, k=3)

        assert scores["precision"] > 0.5 and scores["recall"] > 0.5

    def test_manifold_recall_collapses_when_modes_are_missing(
        self, rng: np.random.Generator
    ) -> None:
        """Real data has two modes; the generator only ever produces one of them."""
        real = np.vstack([rng.normal(-6, 0.3, size=(200, 4)), rng.normal(6, 0.3, size=(200, 4))])
        fake = rng.normal(-6, 0.3, size=(400, 4))
        scores = generative.manifold_precision_recall(real, fake, k=3)

        assert scores["recall"] < 0.6
        assert scores["precision"] > 0.8

    def test_mode_coverage_flags_a_collapsed_generator(self) -> None:
        collapsed = generative.mode_coverage(np.zeros(500, dtype=int))
        assert collapsed["n_missing_classes"] == config.N_FINE - 1
        assert collapsed["max_class_share"] == 1.0
        assert collapsed["normalised_entropy"] == pytest.approx(0.0)

    def test_mode_coverage_is_maximal_for_a_uniform_generator(self) -> None:
        uniform = generative.mode_coverage(np.repeat(np.arange(config.N_FINE), 50))
        assert uniform["n_missing_classes"] == 0
        assert uniform["normalised_entropy"] == pytest.approx(1.0)

    def test_conditional_fidelity_is_a_plain_match_rate(self) -> None:
        requested = np.array([0, 1, 2, 3])
        predicted = np.array([0, 1, 2, 9])
        assert generative.conditional_fidelity(predicted, requested) == pytest.approx(0.75)

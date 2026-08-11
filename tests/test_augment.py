"""Tests for the GPU-side augmentation operators.

Augmentation bugs are insidious: a broken operator still produces images, the
model still trains, and the only symptom is a few points of accuracy that never
materialise. Each operator is therefore tested for the property it is supposed
to have, not merely for not crashing.
"""

from __future__ import annotations

import pytest
import torch

from fashionsense.augment import GPUAugmenter, identity_augmenter
from fashionsense.config import AugmentConfig

BACKGROUND = -0.8


@pytest.fixture()
def batch() -> torch.Tensor:
    """A batch whose background is BACKGROUND and whose centre holds a bright square."""
    images = torch.full((8, 1, 28, 28), BACKGROUND)
    images[:, :, 8:20, 10:18] = 1.5
    return images


def make_augmenter(seed: int = 0, **overrides) -> GPUAugmenter:
    settings = AugmentConfig(**overrides)
    generator = torch.Generator().manual_seed(seed)
    return GPUAugmenter(settings, background=BACKGROUND, generator=generator)


class TestPipeline:
    def test_output_shape_and_dtype_are_preserved(self, batch: torch.Tensor) -> None:
        augmented = make_augmenter()(batch)
        assert augmented.shape == batch.shape
        assert augmented.dtype == batch.dtype

    def test_pipeline_actually_changes_the_batch(self, batch: torch.Tensor) -> None:
        assert not torch.allclose(make_augmenter()(batch), batch)

    def test_identity_augmenter_is_a_no_op(self, batch: torch.Tensor) -> None:
        assert torch.allclose(identity_augmenter()(batch), batch)

    def test_same_seed_gives_the_same_augmentation(self, batch: torch.Tensor) -> None:
        first = make_augmenter(seed=5)(batch)
        second = make_augmenter(seed=5)(batch)
        different = make_augmenter(seed=6)(batch)

        assert torch.allclose(first, second)
        assert not torch.allclose(first, different)

    def test_input_batch_is_not_modified_in_place(self, batch: torch.Tensor) -> None:
        original = batch.clone()
        make_augmenter()(batch)
        assert torch.allclose(batch, original)


class TestRandomCrop:
    def test_shape_is_restored_after_pad_and_crop(self, batch: torch.Tensor) -> None:
        cropped = make_augmenter(random_crop_padding=4).random_crop(batch)
        assert cropped.shape == batch.shape

    def test_zero_padding_disables_the_operator(self, batch: torch.Tensor) -> None:
        augmenter = make_augmenter(random_crop_padding=0)
        assert torch.allclose(augmenter.random_crop(batch), batch)

    def test_introduced_border_uses_the_background_value(self) -> None:
        """A fully bright image cropped with a large offset must show background."""
        bright = torch.ones(4, 1, 28, 28)
        augmenter = make_augmenter(seed=1, random_crop_padding=6)
        cropped = augmenter.random_crop(bright)

        assert float(cropped.min()) == pytest.approx(BACKGROUND)


class TestHorizontalFlip:
    def test_probability_one_flips_every_image(self, batch: torch.Tensor) -> None:
        augmenter = make_augmenter(horizontal_flip_probability=1.0)
        assert torch.allclose(augmenter.random_horizontal_flip(batch), batch.flip(dims=(3,)))

    def test_probability_zero_flips_nothing(self, batch: torch.Tensor) -> None:
        augmenter = make_augmenter(horizontal_flip_probability=0.0)
        assert torch.allclose(augmenter.random_horizontal_flip(batch), batch)

    def test_flipping_is_an_involution(self, batch: torch.Tensor) -> None:
        augmenter = make_augmenter(horizontal_flip_probability=1.0)
        twice = augmenter.random_horizontal_flip(augmenter.random_horizontal_flip(batch))
        assert torch.allclose(twice, batch)

    def test_roughly_half_the_batch_flips_at_probability_one_half(self) -> None:
        asymmetric = torch.zeros(2000, 1, 28, 28)
        asymmetric[:, :, :, :14] = 1.0  # bright on the left only

        augmenter = make_augmenter(seed=3, horizontal_flip_probability=0.5)
        flipped = augmenter.random_horizontal_flip(asymmetric)
        share_flipped = float((flipped[:, :, :, 20] > 0.5).float().mean())

        assert share_flipped == pytest.approx(0.5, abs=0.05)


class TestRotation:
    def test_zero_degrees_is_a_no_op(self, batch: torch.Tensor) -> None:
        augmenter = make_augmenter(max_rotation_degrees=0.0)
        assert torch.allclose(augmenter.random_rotation(batch), batch)

    def test_corners_stay_at_background_rather_than_zero(self) -> None:
        """Rotation must not paint the exposed corners with an arbitrary constant."""
        uniform = torch.full((4, 1, 28, 28), BACKGROUND)
        rotated = make_augmenter(seed=2, max_rotation_degrees=30.0).random_rotation(uniform)
        assert float(rotated.min()) == pytest.approx(BACKGROUND, abs=1e-4)

    def test_rotation_approximately_preserves_total_brightness(self, batch: torch.Tensor) -> None:
        rotated = make_augmenter(seed=4, max_rotation_degrees=10.0).random_rotation(batch)
        relative_change = abs(float(rotated.sum() - batch.sum()) / float(batch.sum()))
        assert relative_change < 0.1


class TestCutout:
    def test_probability_zero_disables_the_operator(self, batch: torch.Tensor) -> None:
        augmenter = make_augmenter(cutout_probability=0.0)
        assert torch.allclose(augmenter.cutout(batch), batch)

    def test_holes_are_filled_with_background(self, batch: torch.Tensor) -> None:
        augmenter = make_augmenter(seed=7, cutout_size=8, cutout_probability=1.0)
        result = augmenter.cutout(batch)

        changed = ~torch.isclose(result, batch)
        assert changed.any()
        assert torch.allclose(result[changed], torch.full_like(result[changed], BACKGROUND))

    def test_hole_area_never_exceeds_the_configured_size(self) -> None:
        bright = torch.ones(64, 1, 28, 28)
        augmenter = make_augmenter(seed=8, cutout_size=8, cutout_probability=1.0)
        erased_per_image = (augmenter.cutout(bright) != 1.0).sum(dim=(1, 2, 3))

        assert int(erased_per_image.max()) <= 8 * 8
        assert int(erased_per_image.min()) >= 1

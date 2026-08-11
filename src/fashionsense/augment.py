"""GPU-side data augmentation for normalised Fashion-MNIST batches.

Every operator is written as a batched tensor transform so that augmentation
runs on the same device as the model and costs no host-to-device traffic.

The operators are chosen for what actually varies in a product catalogue:

* **random crop after padding** - photographers do not centre garments identically;
* **horizontal flip** - a garment photographed from the other side;
* **small rotation** - hanger or mannequin tilt;
* **cut-out** - occlusion by a price tag, a hand or an overlapping item.

Large rotations and vertical flips are deliberately excluded: an upside-down
sneaker is not a photograph a catalogue would ever contain, so training on one
would spend capacity on an impossible input.
"""

from __future__ import annotations

import math

import torch

from .config import AugmentConfig


class GPUAugmenter:
    """Applies a randomised augmentation pipeline to a batch of images.

    Parameters
    ----------
    settings:
        Strength of each operator.
    background:
        Normalised value of a raw black pixel. Padding and cut-out fill with it
        so that augmented regions are indistinguishable from real background.
    generator:
        Optional seeded generator, which makes an augmented epoch reproducible.
    """

    def __init__(
        self,
        settings: AugmentConfig | None = None,
        background: float = 0.0,
        generator: torch.Generator | None = None,
    ) -> None:
        self.settings = settings or AugmentConfig()
        self.background = float(background)
        self.generator = generator

    # -- helpers ---------------------------------------------------------

    def _random(self, *shape: int, device: torch.device) -> torch.Tensor:
        """Uniform noise in [0, 1) drawn from the configured generator."""
        return torch.rand(*shape, device=device, generator=self.generator)

    def _randint(self, high: int, shape: tuple[int, ...], device: torch.device) -> torch.Tensor:
        """Integers in [0, high) drawn from the configured generator."""
        if high <= 0:
            return torch.zeros(shape, device=device, dtype=torch.long)
        return torch.randint(0, high, shape, device=device, generator=self.generator)

    # -- operators -------------------------------------------------------

    def random_crop(self, images: torch.Tensor) -> torch.Tensor:
        """Pad by ``random_crop_padding`` pixels, then crop back at a random offset."""
        padding = self.settings.random_crop_padding
        if padding <= 0:
            return images

        batch, channels, height, width = images.shape
        padded = torch.nn.functional.pad(
            images, (padding,) * 4, mode="constant", value=self.background
        )

        offsets_y = self._randint(2 * padding + 1, (batch,), images.device)
        offsets_x = self._randint(2 * padding + 1, (batch,), images.device)

        # Build per-sample gather indices instead of looping over the batch.
        rows = torch.arange(height, device=images.device).view(1, height, 1) + offsets_y.view(-1, 1, 1)
        cols = torch.arange(width, device=images.device).view(1, 1, width) + offsets_x.view(-1, 1, 1)
        batch_index = torch.arange(batch, device=images.device).view(-1, 1, 1)

        cropped = padded[batch_index, :, rows, cols]  # (batch, height, width, channels)
        return cropped.permute(0, 3, 1, 2).contiguous()

    def random_horizontal_flip(self, images: torch.Tensor) -> torch.Tensor:
        """Mirror a random subset of the batch along the width axis."""
        probability = self.settings.horizontal_flip_probability
        if probability <= 0:
            return images
        flip_mask = self._random(images.shape[0], device=images.device) < probability
        flipped = torch.where(
            flip_mask.view(-1, 1, 1, 1), images.flip(dims=(3,)), images
        )
        return flipped

    def random_rotation(self, images: torch.Tensor) -> torch.Tensor:
        """Rotate each image by an independent angle in +/- ``max_rotation_degrees``.

        Implemented with :func:`torch.nn.functional.grid_sample`. The batch is
        shifted so that background maps to exactly zero, which lets the sampler's
        zero padding fill the corners with background rather than with an
        arbitrary constant.
        """
        max_degrees = self.settings.max_rotation_degrees
        if max_degrees <= 0:
            return images

        batch = images.shape[0]
        angles = (self._random(batch, device=images.device) * 2.0 - 1.0) * math.radians(max_degrees)
        cos, sin = torch.cos(angles), torch.sin(angles)

        theta = torch.zeros(batch, 2, 3, device=images.device, dtype=images.dtype)
        theta[:, 0, 0], theta[:, 0, 1] = cos, -sin
        theta[:, 1, 0], theta[:, 1, 1] = sin, cos

        grid = torch.nn.functional.affine_grid(theta, list(images.shape), align_corners=False)
        # Without this shift, zero-padding left visible dark rings at the corners.
        centred = images - self.background
        rotated = torch.nn.functional.grid_sample(
            centred, grid, mode="bilinear", padding_mode="zeros", align_corners=False
        )
        return rotated + self.background

    def cutout(self, images: torch.Tensor) -> torch.Tensor:
        """Erase a random square from a random subset of the batch.

        Follows DeVries & Taylor (2017); the square is allowed to hang over the
        image border so that occlusions near the edge are represented too.
        """
        size = self.settings.cutout_size
        probability = self.settings.cutout_probability
        if size <= 0 or probability <= 0:
            return images

        batch, _, height, width = images.shape
        centres_y = self._randint(height, (batch,), images.device)
        centres_x = self._randint(width, (batch,), images.device)
        apply_mask = self._random(batch, device=images.device) < probability

        half = size // 2
        rows = torch.arange(height, device=images.device).view(1, height, 1)
        cols = torch.arange(width, device=images.device).view(1, 1, width)
        inside_rows = (rows >= (centres_y.view(-1, 1, 1) - half)) & (
            rows < (centres_y.view(-1, 1, 1) + size - half)
        )
        inside_cols = (cols >= (centres_x.view(-1, 1, 1) - half)) & (
            cols < (centres_x.view(-1, 1, 1) + size - half)
        )
        holes = (inside_rows & inside_cols & apply_mask.view(-1, 1, 1)).unsqueeze(1)
        return torch.where(holes, torch.full_like(images, self.background), images)

    # -- pipeline --------------------------------------------------------

    def __call__(self, images: torch.Tensor) -> torch.Tensor:
        """Run the full pipeline: crop -> flip -> rotate -> cut-out.

        Geometric operators run before the occlusion operator, so that a cut-out
        hole is never displaced or interpolated away.
        """
        augmented = self.random_crop(images)
        augmented = self.random_horizontal_flip(augmented)
        augmented = self.random_rotation(augmented)
        augmented = self.cutout(augmented)
        return augmented


def identity_augmenter() -> GPUAugmenter:
    """An augmenter that leaves batches untouched, for ablation baselines."""
    return GPUAugmenter(
        AugmentConfig(
            random_crop_padding=0,
            horizontal_flip_probability=0.0,
            max_rotation_degrees=0.0,
            cutout_size=0,
            cutout_probability=0.0,
        )
    )

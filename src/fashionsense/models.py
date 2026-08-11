"""Model architectures, from a linear probe to a multi-task residual network.

All models share one interface so that a single training loop, a single
evaluation routine and a single retrieval pipeline serve every experiment:

``forward`` returns a :class:`ModelOutput` carrying the fine-grained logits, the
optional coarse-department logits and the penultimate embedding. The embedding is
what the visual-search module indexes, so it is a first-class output rather than
something recovered later with a forward hook.
"""

from __future__ import annotations

from typing import NamedTuple, Sequence

import torch
from torch import nn

from . import config


class ModelOutput(NamedTuple):
    """What every FashionSense model returns."""

    fine_logits: torch.Tensor
    coarse_logits: torch.Tensor | None
    embedding: torch.Tensor


class FashionModel(nn.Module):
    """Base class holding the shared head logic and the common interface."""

    #: Dimensionality of the penultimate representation.
    embedding_dim: int

    def __init__(
        self,
        embedding_dim: int,
        n_fine: int = config.N_FINE,
        n_coarse: int | None = None,
    ) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self.fine_head = nn.Linear(embedding_dim, n_fine)
        self.coarse_head = nn.Linear(embedding_dim, n_coarse) if n_coarse else None

    @property
    def is_multitask(self) -> bool:
        """True when the model also predicts the coarse department."""
        return self.coarse_head is not None

    def features(self, images: torch.Tensor) -> torch.Tensor:
        """Return the penultimate embedding for a batch of images."""
        raise NotImplementedError

    def forward(self, images: torch.Tensor) -> ModelOutput:
        embedding = self.features(images)
        coarse = self.coarse_head(embedding) if self.coarse_head is not None else None
        return ModelOutput(self.fine_head(embedding), coarse, embedding)

    def last_conv_layer(self) -> nn.Module | None:
        """Layer that Grad-CAM attaches to; ``None`` for non-convolutional models."""
        return None


class LinearProbe(FashionModel):
    """Multinomial logistic regression on raw pixels.

    The weakest possible neural baseline, included because it sets the floor
    that every extra layer has to justify.
    """

    def __init__(self, n_fine: int = config.N_FINE, n_coarse: int | None = None) -> None:
        pixels = config.IMAGE_SIZE * config.IMAGE_SIZE * config.IMAGE_CHANNELS
        super().__init__(embedding_dim=pixels, n_fine=n_fine, n_coarse=n_coarse)

    def features(self, images: torch.Tensor) -> torch.Tensor:
        return images.flatten(1)


class MLPClassifier(FashionModel):
    """Fully connected network: the strongest model that ignores spatial structure.

    Comparing it with the CNN isolates exactly how much weight sharing and
    locality are worth on this task.
    """

    def __init__(
        self,
        hidden_sizes: Sequence[int] = (512, 256),
        dropout: float = 0.2,
        n_fine: int = config.N_FINE,
        n_coarse: int | None = None,
    ) -> None:
        pixels = config.IMAGE_SIZE * config.IMAGE_SIZE * config.IMAGE_CHANNELS
        super().__init__(embedding_dim=hidden_sizes[-1], n_fine=n_fine, n_coarse=n_coarse)

        layers: list[nn.Module] = [nn.Flatten()]
        input_size = pixels
        for hidden_size in hidden_sizes:
            layers += [
                nn.Linear(input_size, hidden_size),
                nn.BatchNorm1d(hidden_size),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            ]
            input_size = hidden_size
        self.body = nn.Sequential(*layers)

    def features(self, images: torch.Tensor) -> torch.Tensor:
        return self.body(images)


def conv_block(in_channels: int, out_channels: int, dropout: float) -> nn.Sequential:
    """Two 3x3 convolutions, batch-normalised, followed by pooling and dropout."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
        nn.Dropout2d(dropout),
    )


class SmallCNN(FashionModel):
    """A conventional two-stage convolutional network.

    This is the architecture most published Fashion-MNIST tutorials stop at, so
    it doubles as our reproduction of the community baseline.
    """

    def __init__(
        self,
        channels: Sequence[int] = (32, 64),
        dropout: float = 0.25,
        embedding_dim: int = 128,
        n_fine: int = config.N_FINE,
        n_coarse: int | None = None,
    ) -> None:
        super().__init__(embedding_dim=embedding_dim, n_fine=n_fine, n_coarse=n_coarse)

        blocks: list[nn.Module] = []
        in_channels = config.IMAGE_CHANNELS
        for out_channels in channels:
            blocks.append(conv_block(in_channels, out_channels, dropout))
            in_channels = out_channels
        self.body = nn.Sequential(*blocks)

        spatial = config.IMAGE_SIZE // (2 ** len(channels))
        self.projection = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_channels * spatial * spatial, embedding_dim),
            nn.BatchNorm1d(embedding_dim),
            nn.ReLU(inplace=True),
        )

    def features(self, images: torch.Tensor) -> torch.Tensor:
        return self.projection(self.body(images))

    def last_conv_layer(self) -> nn.Module:
        # Index 3 within conv_block: conv, norm, relu, *conv*, norm, relu, pool, dropout.
        return self.body[-1][3]


class ResidualBlock(nn.Module):
    """Pre-activation residual block (He et al., 2016).

    Pre-activation keeps the skip path a clean identity, which is what lets a
    deeper stack train stably at the learning rates used here.
    """

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.norm1 = nn.BatchNorm2d(in_channels)
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.norm2 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)

        needs_projection = stride != 1 or in_channels != out_channels
        self.shortcut = (
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False)
            if needs_projection
            else nn.Identity()
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        activated = torch.relu(self.norm1(inputs))
        residual = self.conv1(activated)
        residual = self.conv2(torch.relu(self.norm2(residual)))
        return residual + self.shortcut(activated)


class FashionResNet(FashionModel):
    """Compact residual network sized for 28x28 grayscale inputs.

    Standard ImageNet ResNets downsample aggressively in the stem, which throws
    away most of a 28x28 image before the first block. This variant keeps a
    stride-1 stem and downsamples only between stages, ending with global
    average pooling so that the embedding stays spatially invariant - a useful
    property for the retrieval task, where the same garment may sit slightly
    off-centre in two photographs.
    """

    def __init__(
        self,
        width: int = 32,
        blocks_per_stage: Sequence[int] = (2, 2, 2),
        dropout: float = 0.1,
        n_fine: int = config.N_FINE,
        n_coarse: int | None = None,
    ) -> None:
        widths = [width * (2**stage) for stage in range(len(blocks_per_stage))]
        super().__init__(embedding_dim=widths[-1], n_fine=n_fine, n_coarse=n_coarse)

        self.stem = nn.Conv2d(
            config.IMAGE_CHANNELS, widths[0], kernel_size=3, padding=1, bias=False
        )

        stages: list[nn.Module] = []
        in_channels = widths[0]
        for stage_index, (out_channels, n_blocks) in enumerate(zip(widths, blocks_per_stage)):
            for block_index in range(n_blocks):
                stride = 2 if (block_index == 0 and stage_index > 0) else 1
                stages.append(ResidualBlock(in_channels, out_channels, stride=stride))
                in_channels = out_channels
        self.stages = nn.Sequential(*stages)

        self.head_norm = nn.BatchNorm2d(in_channels)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)

    def features(self, images: torch.Tensor) -> torch.Tensor:
        activations = self.stages(self.stem(images))
        activations = torch.relu(self.head_norm(activations))
        pooled = self.pool(activations).flatten(1)
        return self.dropout(pooled)

    def feature_map(self, images: torch.Tensor) -> torch.Tensor:
        """Spatial activations feeding the pooling layer, used by Grad-CAM."""
        activations = self.stages(self.stem(images))
        return torch.relu(self.head_norm(activations))

    def last_conv_layer(self) -> nn.Module:
        return self.stages[-1].conv2


#: Registry consumed by :func:`build_model` and by the experiment scripts.
MODEL_REGISTRY = {
    "linear": LinearProbe,
    "mlp": MLPClassifier,
    "cnn": SmallCNN,
    "resnet": FashionResNet,
}


def build_model(name: str, multitask: bool = False, **kwargs) -> FashionModel:
    """Instantiate a registered architecture by name.

    ``multitask=True`` adds the coarse-department head; the training loop then
    optimises both objectives jointly.
    """
    if name not in MODEL_REGISTRY:
        raise KeyError(f"unknown model '{name}'; available: {sorted(MODEL_REGISTRY)}")
    if multitask:
        kwargs.setdefault("n_coarse", config.N_COARSE)
    return MODEL_REGISTRY[name](**kwargs)

"""Class-conditional generative models and their evaluation.

Why a catalogue needs them: when a retailer launches a new article type, it has
a handful of photographed items and a classifier that cannot yet recognise it.
Classical augmentation can only re-crop and re-light the images it already has.
A generative model fitted to the whole catalogue may instead transfer shape and
texture regularities from the well-populated categories into the sparse one.

Whether that actually helps is an empirical question, and the low-data study in
``scripts/06_lowdata_study.py`` answers it by measuring downstream accuracy
rather than by inspecting samples.

Both models operate on images in [0, 1] rather than in normalised space, so that
the decoder can end in a sigmoid and the pixel range is bounded by construction.
:func:`to_unit_interval` and :func:`to_normalised` convert between the two.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from . import config


def to_unit_interval(images: torch.Tensor, mean: float, std: float) -> torch.Tensor:
    """Undo dataset normalisation, mapping images back to [0, 1]."""
    return torch.clamp(images * std + mean, 0.0, 1.0)


def to_normalised(images: torch.Tensor, mean: float, std: float) -> torch.Tensor:
    """Apply dataset normalisation to images given in [0, 1]."""
    return (images - mean) / std


# --------------------------------------------------------------------------
# Conditional variational autoencoder
# --------------------------------------------------------------------------


class ConditionalVAE(nn.Module):
    """Convolutional conditional VAE over 28x28 grayscale garments.

    The class label is embedded and concatenated to the latent code, so a single
    decoder can be asked for "a sandal" or "a coat" at sampling time. A VAE was
    chosen alongside the GAN because its likelihood-style objective makes it
    stable to train and immune to mode collapse - it errs towards blurry samples
    rather than towards missing categories, and for augmentation, coverage
    matters more than sharpness.
    """

    def __init__(
        self, latent_dim: int = 32, n_classes: int = config.N_FINE, base_channels: int = 32
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.n_classes = n_classes
        self.label_embedding = nn.Embedding(n_classes, n_classes)

        self.encoder = nn.Sequential(
            nn.Conv2d(1 + n_classes, base_channels, 4, stride=2, padding=1),  # 28 -> 14
            nn.BatchNorm2d(base_channels),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_channels, base_channels * 2, 4, stride=2, padding=1),  # 14 -> 7
            nn.BatchNorm2d(base_channels * 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Flatten(),
        )
        encoded_size = base_channels * 2 * 7 * 7
        self.to_mean = nn.Linear(encoded_size, latent_dim)
        self.to_log_variance = nn.Linear(encoded_size, latent_dim)

        self.from_latent = nn.Linear(latent_dim + n_classes, encoded_size)
        self.decoder = nn.Sequential(
            nn.BatchNorm2d(base_channels * 2),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(base_channels * 2, base_channels, 4, stride=2, padding=1),  # 7 -> 14
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(base_channels, 1, 4, stride=2, padding=1),  # 14 -> 28
            nn.Sigmoid(),
        )
        self.base_channels = base_channels

    def _label_maps(self, labels: torch.Tensor, height: int, width: int) -> torch.Tensor:
        """Broadcast one-hot labels into image-shaped conditioning channels."""
        one_hot = torch.nn.functional.one_hot(labels, self.n_classes).float()
        return one_hot.view(-1, self.n_classes, 1, 1).expand(-1, -1, height, width)

    def encode(self, images: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        conditioned = torch.cat([images, self._label_maps(labels, *images.shape[-2:])], dim=1)
        hidden = self.encoder(conditioned)
        return self.to_mean(hidden), self.to_log_variance(hidden)

    def decode(self, latent: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        one_hot = torch.nn.functional.one_hot(labels, self.n_classes).float()
        hidden = self.from_latent(torch.cat([latent, one_hot], dim=1))
        hidden = hidden.view(-1, self.base_channels * 2, 7, 7)
        return self.decoder(hidden)

    @staticmethod
    def reparameterise(mean: torch.Tensor, log_variance: torch.Tensor) -> torch.Tensor:
        """Sample from N(mean, exp(log_variance)) while keeping gradients flowing."""
        return mean + torch.randn_like(mean) * torch.exp(0.5 * log_variance)

    def forward(self, images: torch.Tensor, labels: torch.Tensor):
        mean, log_variance = self.encode(images, labels)
        latent = self.reparameterise(mean, log_variance)
        return self.decode(latent, labels), mean, log_variance

    @torch.no_grad()
    def sample(self, labels: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
        """Draw one image per entry of ``labels`` from the conditional prior."""
        self.eval()
        latent = torch.randn(len(labels), self.latent_dim, device=labels.device) * temperature
        return self.decode(latent, labels)


def vae_loss(
    reconstruction: torch.Tensor,
    target: torch.Tensor,
    mean: torch.Tensor,
    log_variance: torch.Tensor,
    beta: float = 1.0,
) -> tuple[torch.Tensor, float, float]:
    """Binary cross-entropy reconstruction plus beta-weighted KL divergence.

    BCE rather than MSE because Fashion-MNIST intensities behave like per-pixel
    Bernoulli means: most pixels are saturated at background or at fabric, and
    BCE penalises confident errors there far more sharply than MSE does.
    """
    reconstruction_loss = torch.nn.functional.binary_cross_entropy(
        reconstruction, target, reduction="sum"
    ) / target.shape[0]
    kl_divergence = -0.5 * torch.sum(
        1 + log_variance - mean.pow(2) - log_variance.exp()
    ) / target.shape[0]
    total = reconstruction_loss + beta * kl_divergence
    return total, float(reconstruction_loss.detach()), float(kl_divergence.detach())


# --------------------------------------------------------------------------
# Conditional GAN
# --------------------------------------------------------------------------


class Generator(nn.Module):
    """DCGAN-style conditional generator: (noise, label) -> 28x28 image."""

    def __init__(
        self, latent_dim: int = 64, n_classes: int = config.N_FINE, base_channels: int = 64
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.n_classes = n_classes
        self.base_channels = base_channels

        self.project = nn.Linear(latent_dim + n_classes, base_channels * 2 * 7 * 7)
        self.body = nn.Sequential(
            nn.BatchNorm2d(base_channels * 2),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(base_channels * 2, base_channels, 4, stride=2, padding=1),  # 7 -> 14
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(base_channels, base_channels // 2, 4, stride=2, padding=1),  # 14 -> 28
            nn.BatchNorm2d(base_channels // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels // 2, 1, 3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, noise: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        one_hot = torch.nn.functional.one_hot(labels, self.n_classes).float()
        hidden = self.project(torch.cat([noise, one_hot], dim=1))
        hidden = hidden.view(-1, self.base_channels * 2, 7, 7)
        return self.body(hidden)

    @torch.no_grad()
    def sample(self, labels: torch.Tensor) -> torch.Tensor:
        """Generate one image per entry of ``labels``."""
        self.eval()
        noise = torch.randn(len(labels), self.latent_dim, device=labels.device)
        return self(noise, labels)


class Discriminator(nn.Module):
    """Conditional discriminator; the label enters as extra input channels.

    Spectral normalisation on every convolution bounds the discriminator's
    Lipschitz constant (Miyato et al., 2018), which is the cheapest reliable
    remedy for the runaway discriminator that destabilises small-scale GANs.
    """

    def __init__(self, n_classes: int = config.N_FINE, base_channels: int = 64) -> None:
        super().__init__()
        self.n_classes = n_classes
        spectral_norm = nn.utils.parametrizations.spectral_norm

        self.body = nn.Sequential(
            spectral_norm(nn.Conv2d(1 + n_classes, base_channels, 4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(base_channels, base_channels * 2, 4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(base_channels * 2, base_channels * 4, 3, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Flatten(),
        )
        self.classifier = spectral_norm(nn.Linear(base_channels * 4 * 4 * 4, 1))

    def forward(self, images: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        one_hot = torch.nn.functional.one_hot(labels, self.n_classes).float()
        label_maps = one_hot.view(-1, self.n_classes, 1, 1).expand(-1, -1, *images.shape[-2:])
        return self.classifier(self.body(torch.cat([images, label_maps], dim=1))).squeeze(1)


@dataclass
class GenerativeHistory:
    """Per-epoch losses for a generative training run."""

    generator_loss: list[float] = field(default_factory=list)
    discriminator_loss: list[float] = field(default_factory=list)
    reconstruction_loss: list[float] = field(default_factory=list)
    kl_divergence: list[float] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


# --------------------------------------------------------------------------
# Training loops
# --------------------------------------------------------------------------


def train_vae(
    model: ConditionalVAE,
    dataset,
    epochs: int = 30,
    batch_size: int = 256,
    learning_rate: float = 2e-3,
    beta: float = 1.0,
    device: torch.device | str = "cuda",
    verbose: bool = True,
) -> GenerativeHistory:
    """Fit a conditional VAE on the training split."""
    from . import data as data_module

    device = torch.device(device)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    history = GenerativeHistory()

    for epoch in range(epochs):
        model.train()
        totals = {"loss": 0.0, "reconstruction": 0.0, "kl": 0.0}
        n_seen = 0

        for images, labels, _ in data_module.iterate_batches(
            dataset.train, batch_size, shuffle=True
        ):
            targets = to_unit_interval(images, dataset.mean, dataset.std)
            reconstruction, mean, log_variance = model(targets, labels)
            loss, reconstruction_value, kl_value = vae_loss(
                reconstruction, targets, mean, log_variance, beta=beta
            )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            batch = images.shape[0]
            totals["loss"] += float(loss.item()) * batch
            totals["reconstruction"] += reconstruction_value * batch
            totals["kl"] += kl_value * batch
            n_seen += batch

        history.generator_loss.append(totals["loss"] / n_seen)
        history.reconstruction_loss.append(totals["reconstruction"] / n_seen)
        history.kl_divergence.append(totals["kl"] / n_seen)

        if verbose and (epoch % 5 == 0 or epoch == epochs - 1):
            print(
                f"  vae epoch {epoch + 1:3d}/{epochs}  "
                f"loss {history.generator_loss[-1]:.2f}  "
                f"recon {history.reconstruction_loss[-1]:.2f}  "
                f"kl {history.kl_divergence[-1]:.2f}"
            )
    return history


def train_gan(
    generator: Generator,
    discriminator: Discriminator,
    dataset,
    epochs: int = 40,
    batch_size: int = 256,
    learning_rate: float = 2e-4,
    real_label_smoothing: float = 0.9,
    device: torch.device | str = "cuda",
    verbose: bool = True,
) -> GenerativeHistory:
    """Fit a conditional GAN with the non-saturating loss.

    Two stabilisers are used, both standard for small-scale conditional GANs:
    one-sided label smoothing on the real targets, which stops the discriminator
    from driving its logits to infinity, and the non-saturating generator loss,
    which keeps gradients alive early on when the discriminator wins easily.
    """
    from . import data as data_module

    device = torch.device(device)
    generator.to(device)
    discriminator.to(device)

    # beta1 = 0.5 is the DCGAN setting: it damps the momentum term that otherwise
    # lets the two players overshoot each other.
    generator_optimizer = torch.optim.Adam(
        generator.parameters(), lr=learning_rate, betas=(0.5, 0.999)
    )
    discriminator_optimizer = torch.optim.Adam(
        discriminator.parameters(), lr=learning_rate, betas=(0.5, 0.999)
    )
    criterion = nn.BCEWithLogitsLoss()
    history = GenerativeHistory()

    for epoch in range(epochs):
        generator.train()
        discriminator.train()
        totals = {"generator": 0.0, "discriminator": 0.0}
        n_batches = 0

        for images, labels, _ in data_module.iterate_batches(
            dataset.train, batch_size, shuffle=True, drop_last=True
        ):
            real_images = to_unit_interval(images, dataset.mean, dataset.std)
            batch = real_images.shape[0]

            # -- discriminator: real should score high, fake should score low --
            noise = torch.randn(batch, generator.latent_dim, device=device)
            fake_images = generator(noise, labels).detach()

            real_scores = discriminator(real_images, labels)
            fake_scores = discriminator(fake_images, labels)
            discriminator_loss = criterion(
                real_scores, torch.full_like(real_scores, real_label_smoothing)
            ) + criterion(fake_scores, torch.zeros_like(fake_scores))

            discriminator_optimizer.zero_grad(set_to_none=True)
            discriminator_loss.backward()
            discriminator_optimizer.step()

            # -- generator: make the discriminator score fakes as real --
            noise = torch.randn(batch, generator.latent_dim, device=device)
            generated = generator(noise, labels)
            generated_scores = discriminator(generated, labels)
            generator_loss = criterion(generated_scores, torch.ones_like(generated_scores))

            generator_optimizer.zero_grad(set_to_none=True)
            generator_loss.backward()
            generator_optimizer.step()

            totals["generator"] += float(generator_loss.item())
            totals["discriminator"] += float(discriminator_loss.item())
            n_batches += 1

        history.generator_loss.append(totals["generator"] / n_batches)
        history.discriminator_loss.append(totals["discriminator"] / n_batches)

        if verbose and (epoch % 5 == 0 or epoch == epochs - 1):
            print(
                f"  gan epoch {epoch + 1:3d}/{epochs}  "
                f"G {history.generator_loss[-1]:.3f}  "
                f"D {history.discriminator_loss[-1]:.3f}"
            )
    return history


@torch.no_grad()
def synthesise(
    model: ConditionalVAE | Generator,
    samples_per_class: int,
    classes: tuple[int, ...] | list[int] | None = None,
    device: torch.device | str = "cuda",
    batch_size: int = 512,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate a balanced synthetic set, returning ``(images_in_[0,1], labels)``."""
    device = torch.device(device)
    model.to(device).eval()
    classes = list(range(config.N_FINE)) if classes is None else list(classes)

    labels = torch.tensor(
        [class_index for class_index in classes for _ in range(samples_per_class)],
        device=device,
        dtype=torch.long,
    )
    chunks = [
        model.sample(labels[start : start + batch_size]).cpu()
        for start in range(0, len(labels), batch_size)
    ]
    return torch.cat(chunks), labels.cpu()


# --------------------------------------------------------------------------
# Evaluation of generated samples
# --------------------------------------------------------------------------


def frechet_distance(real_features: np.ndarray, fake_features: np.ndarray) -> float:
    """Frechet distance between two Gaussian-approximated feature distributions.

    This is the FID computation, but over the embeddings of *our own* trained
    classifier rather than over ImageNet Inception features. For 28x28 grayscale
    garments an ImageNet encoder is out of domain, and a domain-specific encoder
    is the accepted substitute; the absolute values are therefore only comparable
    within this report, not against published FID numbers.
    """
    from scipy import linalg

    real_features = np.asarray(real_features, dtype=np.float64)
    fake_features = np.asarray(fake_features, dtype=np.float64)

    mean_real, mean_fake = real_features.mean(axis=0), fake_features.mean(axis=0)
    covariance_real = np.cov(real_features, rowvar=False)
    covariance_fake = np.cov(fake_features, rowvar=False)

    # SciPy changed sqrtm's signature: older versions return (matrix, error estimate).
    covariance_product = linalg.sqrtm(covariance_real @ covariance_fake)
    if isinstance(covariance_product, tuple):
        covariance_product = covariance_product[0]
    if np.iscomplexobj(covariance_product):
        covariance_product = covariance_product.real

    difference = mean_real - mean_fake
    return float(
        difference @ difference
        + np.trace(covariance_real)
        + np.trace(covariance_fake)
        - 2 * np.trace(covariance_product)
    )


def manifold_precision_recall(
    real_features: np.ndarray, fake_features: np.ndarray, k: int = 3
) -> dict[str, float]:
    """Improved precision and recall for generative models (Kynkaanniemi et al., 2019).

    Precision is the fraction of generated samples that fall inside the manifold
    of real data (are they plausible?); recall is the fraction of real samples
    inside the manifold of generated data (did we cover every mode?). A single
    FID number confounds the two, and for augmentation recall is the property
    that matters.
    """
    from scipy.spatial import cKDTree

    real_features = np.asarray(real_features, dtype=np.float64)
    fake_features = np.asarray(fake_features, dtype=np.float64)

    def radii(features: np.ndarray) -> np.ndarray:
        """Distance from each point to its k-th nearest neighbour within its own set."""
        tree = cKDTree(features)
        distances, _ = tree.query(features, k=k + 1)  # first hit is the point itself
        return distances[:, -1]

    real_radii, fake_radii = radii(real_features), radii(fake_features)
    real_tree, fake_tree = cKDTree(real_features), cKDTree(fake_features)

    # A fake point counts as precise if it lies within some real point's radius.
    distance_to_real, nearest_real = real_tree.query(fake_features, k=1)
    precision = float((distance_to_real <= real_radii[nearest_real]).mean())

    distance_to_fake, nearest_fake = fake_tree.query(real_features, k=1)
    recall = float((distance_to_fake <= fake_radii[nearest_fake]).mean())

    return {"precision": precision, "recall": recall, "k": k}


def mode_coverage(predicted_labels: np.ndarray, n_classes: int = config.N_FINE) -> dict[str, float]:
    """Detect mode collapse by classifying generated samples.

    A healthy class-conditional generator produces, for each requested class, an
    image that a strong classifier assigns back to that class. We report the
    normalised entropy of the predicted-class distribution (1.0 means every mode
    is represented equally) and the number of classes that never appear.
    """
    counts = np.bincount(np.asarray(predicted_labels).ravel(), minlength=n_classes).astype(np.float64)
    proportions = counts / counts.sum()
    non_zero = proportions[proportions > 0]
    entropy = float(-(non_zero * np.log(non_zero)).sum())
    return {
        "normalised_entropy": entropy / np.log(n_classes),
        "n_missing_classes": int((counts == 0).sum()),
        "max_class_share": float(proportions.max()),
    }


def conditional_fidelity(predicted_labels: np.ndarray, requested_labels: np.ndarray) -> float:
    """Share of samples that a trained classifier assigns to the requested class.

    Measures whether conditioning actually works: asking for a sandal should not
    produce something the classifier reads as a handbag.
    """
    return float(
        (np.asarray(predicted_labels).ravel() == np.asarray(requested_labels).ravel()).mean()
    )

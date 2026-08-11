"""Train the conditional VAE and conditional GAN, then measure sample quality.

Sample quality is reported four ways, because each one hides a different failure:

    Frechet distance      overall distributional match, but blind to which side
                          of the trade-off went wrong
    manifold precision    are the samples plausible?
    manifold recall       is every mode covered?
    conditional fidelity  does asking for a sandal actually produce a sandal?

Features come from the trained classifier of ``03_train_deep.py``, not from an
ImageNet encoder: for 28x28 grayscale garments an ImageNet feature space is out
of domain. Values are therefore comparable within this report only.

    python scripts/05_generative.py
"""

from __future__ import annotations

import numpy as np
import torch

from fashionsense import config, data, engine, generative, models, utils

VAE_EPOCHS = 30
GAN_EPOCHS = 40
SAMPLES_PER_CLASS = 500
#: Which trained classifier provides the feature space and the label judgements.
CRITIC_CHECKPOINT = "resnet_multitask"


def load_critic(device: torch.device) -> models.FashionModel:
    """Load the trained classifier used to judge the generated samples."""
    critic = models.build_model(
        "resnet", width=32, blocks_per_stage=(2, 2, 2), multitask=True
    )
    engine.load_checkpoint(critic, CRITIC_CHECKPOINT, device=device)
    return critic.eval()


@torch.no_grad()
def embed_and_classify(
    critic: models.FashionModel,
    images_unit_interval: torch.Tensor,
    dataset: data.FashionDataset,
    device: torch.device,
    batch_size: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(embeddings, predicted_labels)`` for images given in [0, 1]."""
    embeddings, predictions = [], []
    for start in range(0, len(images_unit_interval), batch_size):
        batch = images_unit_interval[start : start + batch_size].to(device)
        normalised = generative.to_normalised(batch, dataset.mean, dataset.std)
        output = critic(normalised)
        embeddings.append(output.embedding.float().cpu().numpy())
        predictions.append(output.fine_logits.argmax(dim=1).cpu().numpy())
    return np.concatenate(embeddings), np.concatenate(predictions)


def evaluate_samples(
    name: str,
    images: torch.Tensor,
    requested_labels: torch.Tensor,
    real_features: np.ndarray,
    critic: models.FashionModel,
    dataset: data.FashionDataset,
    device: torch.device,
) -> dict:
    """Score one generator's samples on all four axes."""
    features, predicted = embed_and_classify(critic, images, dataset, device)

    report = {
        "frechet_distance": generative.frechet_distance(real_features, features),
        "manifold": generative.manifold_precision_recall(real_features, features, k=3),
        "mode_coverage": generative.mode_coverage(predicted),
        "conditional_fidelity": generative.conditional_fidelity(
            predicted, requested_labels.numpy()
        ),
    }
    print(
        f"  {name}: FD {report['frechet_distance']:.2f}  "
        f"precision {report['manifold']['precision']:.3f}  "
        f"recall {report['manifold']['recall']:.3f}  "
        f"conditional fidelity {report['conditional_fidelity']:.3f}"
    )
    return report


def main() -> None:
    config.ensure_directories()
    device = utils.get_device()
    dataset = data.build_dataset(device=device)
    utils.set_seed(config.SEED)

    print("Loading the trained classifier used as the critic...")
    critic = load_critic(device)

    # Reference features: a real sample of the same size as each generated set.
    reference_positions = data.stratified_subsample(
        dataset.train.fine.cpu().numpy(), SAMPLES_PER_CLASS, seed=config.SEED
    )
    reference_images = generative.to_unit_interval(
        dataset.train.images[reference_positions], dataset.mean, dataset.std
    ).cpu()
    real_features, _ = embed_and_classify(critic, reference_images, dataset, device)

    print(f"\n=== conditional VAE ({VAE_EPOCHS} epochs) ===")
    utils.set_seed(config.SEED)
    vae = generative.ConditionalVAE(latent_dim=32).to(device)
    vae_history = generative.train_vae(vae, dataset, epochs=VAE_EPOCHS, device=device)
    vae_images, vae_labels = generative.synthesise(vae, SAMPLES_PER_CLASS, device=device)

    print(f"\n=== conditional GAN ({GAN_EPOCHS} epochs) ===")
    utils.set_seed(config.SEED)
    gan_generator = generative.Generator(latent_dim=64).to(device)
    discriminator = generative.Discriminator().to(device)
    gan_history = generative.train_gan(
        gan_generator, discriminator, dataset, epochs=GAN_EPOCHS, device=device
    )
    gan_images, gan_labels = generative.synthesise(gan_generator, SAMPLES_PER_CLASS, device=device)

    print("\n=== sample quality ===")
    results = {
        "cVAE": evaluate_samples(
            "cVAE", vae_images, vae_labels, real_features, critic, dataset, device
        ),
        "cGAN": evaluate_samples(
            "cGAN", gan_images, gan_labels, real_features, critic, dataset, device
        ),
    }

    torch.save(vae.state_dict(), config.CHECKPOINTS_DIR / "cvae.pt")
    torch.save(gan_generator.state_dict(), config.CHECKPOINTS_DIR / "cgan_generator.pt")

    # A small, balanced grid is cached for the figures in the report.
    grid_classes = list(range(config.N_FINE))
    np.savez_compressed(
        config.PREDICTIONS_DIR / "generative_samples.npz",
        vae=generative.synthesise(vae, 8, grid_classes, device=device)[0].numpy(),
        gan=generative.synthesise(gan_generator, 8, grid_classes, device=device)[0].numpy(),
        real=reference_images[:80].numpy(),
        labels=np.repeat(np.arange(config.N_FINE), 8),
    )

    utils.save_json(
        {
            "vae_epochs": VAE_EPOCHS,
            "gan_epochs": GAN_EPOCHS,
            "samples_per_class": SAMPLES_PER_CLASS,
            "critic": CRITIC_CHECKPOINT,
            "note": (
                "Frechet distance uses this project's classifier embeddings, not "
                "ImageNet Inception features, so values are comparable within this "
                "report only."
            ),
            "results": results,
            "vae_history": vae_history.as_dict(),
            "gan_history": gan_history.as_dict(),
        },
        config.RESULTS_DIR / "generative.json",
    )
    print(f"\nWritten to {config.RESULTS_DIR / 'generative.json'}")


if __name__ == "__main__":
    main()

"""Every figure in the report.

Two conventions are applied throughout:

* **The title states the finding, not the file name.** A reader skimming the
  figures should collect the argument, not a list of chart types.
* **Nothing is plotted without its scale.** Shared axes across panels, explicit
  limits on accuracy axes, and annotated values wherever a reader would
  otherwise have to measure a bar against a gridline.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from . import config

#: Colour-blind-safe qualitative palette (Okabe-Ito), reused for every categorical plot.
PALETTE = (
    "#0072B2",
    "#E69F00",
    "#009E73",
    "#D55E00",
    "#CC79A7",
    "#56B4E9",
    "#F0E442",
    "#8C564B",
    "#7F7F7F",
    "#000000",
)


def use_project_style() -> None:
    """Apply the shared matplotlib style. Call once per notebook session."""
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "image.cmap": "gray",
        }
    )


def save_figure(figure: Figure, name: str, directory: Path | str = config.FIGURES_DIR) -> Path:
    """Save a figure into the artefacts directory and return its path."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.png"
    figure.savefig(path)
    return path


def _as_image(array: np.ndarray) -> np.ndarray:
    """Squeeze a possibly channel-first image into 2-D for ``imshow``."""
    array = np.asarray(array)
    if array.ndim == 3 and array.shape[0] == 1:
        return array[0]
    if array.ndim == 3 and array.shape[-1] == 1:
        return array[..., 0]
    return array


# --------------------------------------------------------------------------
# Data understanding
# --------------------------------------------------------------------------


def plot_sample_grid(
    images: np.ndarray,
    labels: np.ndarray,
    n_per_class: int = 6,
    class_names: Sequence[str] = config.FINE_CLASSES,
    title: str = "Fashion-MNIST: what the model actually sees",
) -> Figure:
    """One row per class, showing the visual overlap the classifier must resolve."""
    labels = np.asarray(labels).ravel()
    n_classes = len(class_names)
    figure, axes = plt.subplots(
        n_classes, n_per_class, figsize=(n_per_class * 0.85, n_classes * 0.95)
    )

    for class_index in range(n_classes):
        positions = np.flatnonzero(labels == class_index)[:n_per_class]
        for column in range(n_per_class):
            axis = axes[class_index, column]
            axis.axis("off")
            if column < len(positions):
                axis.imshow(_as_image(images[positions[column]]), cmap="gray")
            if column == 0:
                axis.text(
                    -0.35,
                    0.5,
                    class_names[class_index],
                    transform=axis.transAxes,
                    ha="right",
                    va="center",
                    fontsize=9,
                )

    figure.suptitle(title, y=0.995)
    figure.tight_layout()
    return figure


def plot_class_distribution(
    train_counts: np.ndarray,
    test_counts: np.ndarray,
    class_names: Sequence[str] = config.FINE_CLASSES,
) -> Figure:
    """Confirm the perfectly balanced design of both official splits."""
    positions = np.arange(len(class_names))
    width = 0.4

    figure, axis = plt.subplots(figsize=(9, 3.4))
    axis.bar(positions - width / 2, train_counts, width, label="train", color=PALETTE[0])
    axis.bar(positions + width / 2, test_counts, width, label="test", color=PALETTE[1])
    axis.set_xticks(positions)
    axis.set_xticklabels(class_names, rotation=35, ha="right")
    axis.set_ylabel("images")
    axis.set_title("Both splits are exactly balanced: 6 000 train and 1 000 test images per class")
    axis.legend()
    figure.tight_layout()
    return figure


def plot_mean_images(
    images: np.ndarray,
    labels: np.ndarray,
    class_names: Sequence[str] = config.FINE_CLASSES,
) -> Figure:
    """Per-class mean image: the silhouette prior the model starts from."""
    labels = np.asarray(labels).ravel()
    figure, axes = plt.subplots(2, 5, figsize=(10, 4.4))

    for class_index, axis in enumerate(axes.ravel()):
        class_mean = np.asarray(images[labels == class_index], dtype=np.float64).mean(axis=0)
        axis.imshow(_as_image(class_mean), cmap="gray")
        axis.set_title(class_names[class_index], fontsize=9)
        axis.axis("off")

    figure.suptitle("Class means: shirts, pullovers and coats share almost the same silhouette")
    figure.tight_layout()
    return figure


def plot_augmentation_examples(
    original: np.ndarray, augmented: Sequence[np.ndarray], n_examples: int = 6
) -> Figure:
    """Top row original, following rows independent draws of the pipeline."""
    n_rows = 1 + len(augmented)
    figure, axes = plt.subplots(n_rows, n_examples, figsize=(n_examples * 1.1, n_rows * 1.2))

    for column in range(n_examples):
        axes[0, column].imshow(_as_image(original[column]), cmap="gray")
        axes[0, column].axis("off")
        for row, batch in enumerate(augmented, start=1):
            axes[row, column].imshow(_as_image(batch[column]), cmap="gray")
            axes[row, column].axis("off")

    axes[0, 0].set_title("original", loc="left", fontsize=9)
    figure.suptitle("Augmentation draws: crop, mirror, small rotation and occlusion")
    figure.tight_layout()
    return figure


# --------------------------------------------------------------------------
# Training and comparison
# --------------------------------------------------------------------------


def plot_training_curves(histories: Mapping[str, object]) -> Figure:
    """Loss and validation macro-F1 per epoch for every model, on shared axes."""
    figure, (loss_axis, score_axis) = plt.subplots(1, 2, figsize=(11, 3.8))

    for index, (name, history) in enumerate(histories.items()):
        colour = PALETTE[index % len(PALETTE)]
        epochs = np.arange(1, len(history.train_loss) + 1)
        loss_axis.plot(epochs, history.train_loss, color=colour, label=f"{name} (train)")
        loss_axis.plot(epochs, history.validation_loss, color=colour, linestyle="--", alpha=0.7)
        score_axis.plot(epochs, history.validation_macro_f1, color=colour, label=name)
        if history.best_epoch >= 0:
            score_axis.scatter(
                [history.best_epoch + 1],
                [history.validation_macro_f1[history.best_epoch]],
                color=colour,
                zorder=5,
                s=28,
            )

    loss_axis.set_xlabel("epoch")
    loss_axis.set_ylabel("cross-entropy")
    loss_axis.set_title("Training (solid) and validation (dashed) loss")
    loss_axis.legend(fontsize=8)

    score_axis.set_xlabel("epoch")
    score_axis.set_ylabel("validation macro-F1")
    score_axis.set_title("Model selection: dots mark the restored best epoch")
    score_axis.legend(fontsize=8)

    figure.tight_layout()
    return figure


def plot_model_comparison(
    intervals: Mapping[str, object],
    metric_name: str = "test accuracy",
    reference: float | None = None,
    reference_label: str = "published baseline",
) -> Figure:
    """Horizontal bars with bootstrap confidence intervals.

    Error bars are the point of this figure: they show which gaps between models
    survive test-set sampling noise and which do not.
    """
    names = list(intervals)
    estimates = np.array([intervals[name].estimate for name in names])
    lower = estimates - np.array([intervals[name].lower for name in names])
    upper = np.array([intervals[name].upper for name in names]) - estimates

    figure, axis = plt.subplots(figsize=(8.5, 0.5 * len(names) + 1.8))
    positions = np.arange(len(names))
    axis.barh(positions, estimates, xerr=[lower, upper], color=PALETTE[0], alpha=0.85, capsize=4)

    # Place the label clear of the upper error bar, not on top of it.
    upper_bounds = np.array([intervals[name].upper for name in names])
    for position, estimate, bound in zip(positions, estimates, upper_bounds):
        axis.text(bound + 0.006, position, f"{estimate * 100:.2f}%", va="center", fontsize=9)

    if reference is not None:
        axis.axvline(reference, color=PALETTE[3], linestyle="--", linewidth=1.4, label=reference_label)
        axis.legend(loc="lower right", fontsize=8)

    axis.set_yticks(positions)
    axis.set_yticklabels(names)
    axis.invert_yaxis()
    axis.set_xlabel(metric_name)
    axis.set_xlim(min(estimates.min() - 0.06, 0.80), 1.0)
    axis.set_title(f"{metric_name.capitalize()} with 95% bootstrap confidence intervals")
    figure.tight_layout()
    return figure


def plot_confusion_matrix(
    matrix: np.ndarray,
    class_names: Sequence[str] = config.FINE_CLASSES,
    normalise: bool = True,
    title: str = "Confusion matrix",
) -> Figure:
    """Row-normalised confusion matrix with the off-diagonal mass annotated."""
    matrix = np.asarray(matrix, dtype=np.float64)
    display = matrix / matrix.sum(axis=1, keepdims=True) if normalise else matrix

    figure, axis = plt.subplots(figsize=(7.2, 6.2))
    image = axis.imshow(display, cmap="Blues", vmin=0, vmax=display.max())

    for row in range(display.shape[0]):
        for column in range(display.shape[1]):
            value = display[row, column]
            if value < 0.005:
                continue
            axis.text(
                column,
                row,
                f"{value * 100:.0f}" if normalise else f"{int(value)}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if value > display.max() * 0.55 else "#333333",
            )

    axis.set_xticks(range(len(class_names)))
    axis.set_xticklabels(class_names, rotation=45, ha="right")
    axis.set_yticks(range(len(class_names)))
    axis.set_yticklabels(class_names)
    axis.set_xlabel("predicted")
    axis.set_ylabel("true")
    axis.set_title(title)
    axis.grid(False)
    figure.colorbar(image, ax=axis, fraction=0.046, label="row share" if normalise else "count")
    figure.tight_layout()
    return figure


def plot_per_class_f1(
    scores_by_model: Mapping[str, np.ndarray],
    class_names: Sequence[str] = config.FINE_CLASSES,
) -> Figure:
    """Per-class F1 for several models, sorted by the difficulty of the class."""
    names = list(scores_by_model)
    reference = np.asarray(scores_by_model[names[-1]])
    order = np.argsort(reference)

    figure, axis = plt.subplots(figsize=(9.5, 4.2))
    positions = np.arange(len(class_names))
    width = 0.8 / len(names)

    for index, name in enumerate(names):
        values = np.asarray(scores_by_model[name])[order]
        axis.bar(
            positions + index * width - 0.4 + width / 2,
            values,
            width,
            label=name,
            color=PALETTE[index % len(PALETTE)],
        )

    axis.set_xticks(positions)
    axis.set_xticklabels([class_names[i] for i in order], rotation=35, ha="right")
    axis.set_ylabel("F1")
    axis.set_ylim(0.6, 1.02)
    axis.set_title("Per-class F1: the difficulty is concentrated in Shirt, Coat and Pullover")
    axis.legend(ncol=len(names), fontsize=8)
    figure.tight_layout()
    return figure


def plot_error_gallery(
    images: np.ndarray,
    true_labels: np.ndarray,
    predicted_labels: np.ndarray,
    confidences: np.ndarray,
    indices: Sequence[int],
    class_names: Sequence[str] = config.FINE_CLASSES,
    n_columns: int = 8,
) -> Figure:
    """The model's most confident mistakes, captioned with truth and prediction."""
    indices = list(indices)
    n_rows = int(np.ceil(len(indices) / n_columns))
    # Two-line captions need vertical room, otherwise a caption overlaps the
    # image in the row above it.
    figure, axes = plt.subplots(n_rows, n_columns, figsize=(n_columns * 1.35, n_rows * 2.05))
    axes = np.atleast_2d(axes)

    for axis in axes.ravel():
        axis.axis("off")
    for plot_position, index in enumerate(indices):
        axis = axes.ravel()[plot_position]
        axis.imshow(_as_image(images[index]), cmap="gray")
        axis.set_title(
            f"{class_names[true_labels[index]]}\n"
            f"-> {class_names[predicted_labels[index]]} ({confidences[index] * 100:.0f}%)",
            fontsize=7.5,
        )

    figure.suptitle("Most confident errors: where the model is wrong and certain")
    figure.tight_layout()
    figure.subplots_adjust(hspace=0.6)
    return figure


# --------------------------------------------------------------------------
# Calibration, embeddings, retrieval, explanations
# --------------------------------------------------------------------------


def plot_reliability_diagram(
    curves: Mapping[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    ece_values: Mapping[str, float] | None = None,
) -> Figure:
    """Confidence against accuracy, before and after temperature scaling."""
    figure, axis = plt.subplots(figsize=(5.4, 5.0))
    axis.plot([0, 1], [0, 1], color="#999999", linestyle=":", label="perfect calibration")

    for index, (name, (confidence, accuracy, weight)) in enumerate(curves.items()):
        label = name
        if ece_values and name in ece_values:
            label = f"{name} (ECE {ece_values[name] * 100:.2f}%)"
        axis.plot(
            confidence,
            accuracy,
            marker="o",
            markersize=4,
            color=PALETTE[index % len(PALETTE)],
            label=label,
        )

    axis.set_xlabel("mean predicted confidence")
    axis.set_ylabel("observed accuracy")
    axis.set_xlim(0.4, 1.02)
    axis.set_ylim(0.4, 1.02)
    axis.set_title("Reliability diagram: above the diagonal is under-confident,\nbelow it is over-confident")
    axis.legend(loc="upper left", fontsize=8)
    figure.tight_layout()
    return figure


def plot_embedding_scatter(
    coordinates: np.ndarray,
    labels: np.ndarray,
    class_names: Sequence[str] = config.FINE_CLASSES,
    title: str = "Learned embedding space (t-SNE)",
) -> Figure:
    """2-D projection of the embedding space, coloured by true class."""
    coordinates = np.asarray(coordinates)
    labels = np.asarray(labels).ravel()

    figure, axis = plt.subplots(figsize=(7.2, 6.4))
    for class_index, name in enumerate(class_names):
        mask = labels == class_index
        axis.scatter(
            coordinates[mask, 0],
            coordinates[mask, 1],
            s=4,
            alpha=0.55,
            color=PALETTE[class_index % len(PALETTE)],
            label=name,
        )

    axis.set_xticks([])
    axis.set_yticks([])
    axis.set_title(title)
    axis.legend(markerscale=3, fontsize=8, loc="center left", bbox_to_anchor=(1.0, 0.5))
    figure.tight_layout()
    return figure


def plot_retrieval_examples(
    query_images: np.ndarray,
    query_labels: np.ndarray,
    gallery_images: np.ndarray,
    gallery_labels: np.ndarray,
    neighbour_indices: np.ndarray,
    query_positions: Sequence[int],
    n_neighbours: int = 6,
    class_names: Sequence[str] = config.FINE_CLASSES,
) -> Figure:
    """Query on the left, its nearest catalogue items to the right.

    Correct neighbours are framed in green, wrong ones in red, so the reader can
    judge the ranking without cross-referencing a table.
    """
    query_positions = list(query_positions)
    figure, axes = plt.subplots(
        len(query_positions),
        n_neighbours + 1,
        figsize=((n_neighbours + 1) * 1.15, len(query_positions) * 1.35),
    )
    axes = np.atleast_2d(axes)

    for row, position in enumerate(query_positions):
        query_axis = axes[row, 0]
        query_axis.imshow(_as_image(query_images[position]), cmap="gray")
        query_axis.set_title(f"query\n{class_names[query_labels[position]]}", fontsize=7.5)
        query_axis.set_xticks([])
        query_axis.set_yticks([])
        for spine in query_axis.spines.values():
            spine.set_edgecolor("#333333")
            spine.set_linewidth(1.6)

        for column in range(n_neighbours):
            axis = axes[row, column + 1]
            neighbour = neighbour_indices[position, column]
            axis.imshow(_as_image(gallery_images[neighbour]), cmap="gray")
            axis.set_xticks([])
            axis.set_yticks([])
            correct = gallery_labels[neighbour] == query_labels[position]
            for spine in axis.spines.values():
                spine.set_edgecolor(PALETTE[2] if correct else PALETTE[3])
                spine.set_linewidth(2.0)

    figure.suptitle("Visual search: query and its six nearest catalogue items")
    figure.tight_layout()
    # Each row carries a two-line caption over its query tile; without extra room
    # it collides with the bottom of the row above.
    figure.subplots_adjust(hspace=0.32)
    return figure


def plot_gradcam_panel(
    images: np.ndarray,
    saliency: np.ndarray,
    captions: Sequence[str],
    n_columns: int = 6,
) -> Figure:
    """Original above, Grad-CAM overlay below, for a set of examples."""
    n_examples = min(len(captions), n_columns)
    figure, axes = plt.subplots(2, n_examples, figsize=(n_examples * 1.5, 3.4))
    axes = np.atleast_2d(axes)

    for column in range(n_examples):
        image = _as_image(images[column])
        axes[0, column].imshow(image, cmap="gray")
        axes[0, column].set_title(captions[column], fontsize=7.5)
        axes[0, column].axis("off")

        axes[1, column].imshow(image, cmap="gray")
        axes[1, column].imshow(saliency[column], cmap="inferno", alpha=0.55)
        axes[1, column].axis("off")

    figure.suptitle("Grad-CAM: which pixels drove the prediction")
    figure.tight_layout()
    return figure


def plot_robustness_curves(
    results_by_model: Mapping[str, dict[str, dict[str, list[float]]]],
    clean_accuracies: Mapping[str, float] | None = None,
) -> Figure:
    """Accuracy against corruption severity, one panel per corruption type."""
    corruption_names = list(next(iter(results_by_model.values())))
    n_columns = 3
    n_rows = int(np.ceil(len(corruption_names) / n_columns))
    figure, axes = plt.subplots(n_rows, n_columns, figsize=(11, n_rows * 2.9), sharey=True)
    axes = np.atleast_2d(axes)

    for position, corruption in enumerate(corruption_names):
        axis = axes.ravel()[position]
        for index, (model_name, results) in enumerate(results_by_model.items()):
            entry = results[corruption]
            colour = PALETTE[index % len(PALETTE)]
            axis.plot(
                entry["severities"], entry["accuracies"], marker="o", markersize=4, color=colour,
                label=model_name,
            )
            if clean_accuracies and model_name in clean_accuracies:
                axis.axhline(clean_accuracies[model_name], color=colour, linestyle=":", alpha=0.5)
        axis.set_title(corruption.replace("_", " "))
        axis.set_xlabel("severity")

    for position in range(len(corruption_names), axes.size):
        axes.ravel()[position].axis("off")

    axes[0, 0].set_ylabel("accuracy")
    axes[0, 0].legend(fontsize=8)
    figure.suptitle("Robustness sweep: dotted lines are clean-test accuracy")
    figure.tight_layout()
    return figure


# --------------------------------------------------------------------------
# Generative study
# --------------------------------------------------------------------------


def plot_generated_grid(
    images: np.ndarray,
    labels: np.ndarray,
    class_names: Sequence[str] = config.FINE_CLASSES,
    n_per_class: int = 8,
    title: str = "Class-conditional samples",
) -> Figure:
    """One row per requested class, to expose mode collapse at a glance."""
    labels = np.asarray(labels).ravel()
    figure, axes = plt.subplots(
        len(class_names), n_per_class, figsize=(n_per_class * 0.85, len(class_names) * 0.95)
    )

    for class_index in range(len(class_names)):
        positions = np.flatnonzero(labels == class_index)[:n_per_class]
        for column in range(n_per_class):
            axis = axes[class_index, column]
            axis.axis("off")
            if column < len(positions):
                axis.imshow(_as_image(images[positions[column]]), cmap="gray")
            if column == 0:
                axis.text(
                    -0.35, 0.5, class_names[class_index], transform=axis.transAxes,
                    ha="right", va="center", fontsize=9,
                )

    figure.suptitle(title, y=0.995)
    figure.tight_layout()
    return figure


def plot_generative_comparison(
    real: np.ndarray, vae: np.ndarray, gan: np.ndarray, n_examples: int = 8
) -> Figure:
    """Real, VAE and GAN samples side by side at identical scale."""
    figure, axes = plt.subplots(3, n_examples, figsize=(n_examples * 1.1, 3.9))
    for row, (name, batch) in enumerate((("real", real), ("cVAE", vae), ("cGAN", gan))):
        for column in range(n_examples):
            axes[row, column].imshow(_as_image(batch[column]), cmap="gray")
            axes[row, column].axis("off")
        axes[row, 0].text(
            -0.4, 0.5, name, transform=axes[row, 0].transAxes, ha="right", va="center", fontsize=10
        )
    figure.suptitle("Real, cVAE and cGAN samples of the same ten article types")
    figure.tight_layout()
    return figure


def plot_lowdata_study(
    results: Mapping[str, Mapping[int, Sequence[float]]],
    x_label: str = "real images per class",
    title: str = "Cold-start study: strategies for a category with almost no data",
) -> Figure:
    """Downstream accuracy against training-set size for each augmentation strategy.

    Shaded bands are +/- one standard deviation across seeds; the question the
    figure answers is whether generative augmentation buys anything that
    classical augmentation does not.
    """
    figure, axis = plt.subplots(figsize=(7.4, 4.4))

    for index, (strategy, by_size) in enumerate(results.items()):
        sizes = sorted(int(size) for size in by_size)
        means = np.array([np.mean(by_size[size]) for size in sizes])
        deviations = np.array([np.std(by_size[size]) for size in sizes])
        colour = PALETTE[index % len(PALETTE)]
        axis.plot(sizes, means, marker="o", color=colour, label=strategy)
        axis.fill_between(sizes, means - deviations, means + deviations, color=colour, alpha=0.15)

    axis.set_xscale("log")
    axis.set_xlabel(x_label)
    axis.set_ylabel("test accuracy")
    axis.set_title(title)
    axis.legend(fontsize=9)
    figure.tight_layout()
    return figure


def plot_cost_comparison(
    costs: Mapping[str, float], title: str = "Expected mis-tagging cost per 1 000 catalogue items"
) -> Figure:
    """Business-facing view: the same models ranked by cost rather than accuracy."""
    names = list(costs)
    values = np.array([costs[name] for name in names])

    figure, axis = plt.subplots(figsize=(8.0, 0.45 * len(names) + 1.8))
    positions = np.arange(len(names))
    axis.barh(positions, values, color=PALETTE[3], alpha=0.85)
    for position, value in zip(positions, values):
        axis.text(value + values.max() * 0.01, position, f"{value:.0f}", va="center", fontsize=9)

    axis.set_yticks(positions)
    axis.set_yticklabels(names)
    axis.invert_yaxis()
    axis.set_xlabel("cost units per 1 000 items")
    axis.set_title(title)
    figure.tight_layout()
    return figure

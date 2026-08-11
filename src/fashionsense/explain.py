"""Grad-CAM saliency for the convolutional models.

Accuracy alone cannot tell us whether a model separates shirts from pullovers
by looking at the collar and the sleeve opening, or by exploiting some artefact
of how the dataset was rendered. Grad-CAM (Selvaraju et al., 2017) weights the
final convolutional feature maps by the gradient of the target logit with
respect to them, producing a coarse map of the evidence the network used.

We apply it to the confusable pairs identified in the error analysis, so the
qualitative evidence sits directly next to the quantitative failure it explains.
"""

from __future__ import annotations

import numpy as np
import torch

from .models import FashionModel


class GradCAM:
    """Grad-CAM extractor bound to one model and one target layer.

    Registers forward and backward hooks on the layer, so it must be released
    (or used as a context manager) to avoid leaving the hooks attached.
    """

    def __init__(self, model: FashionModel, target_layer: torch.nn.Module | None = None) -> None:
        self.model = model
        layer = target_layer if target_layer is not None else model.last_conv_layer()
        if layer is None:
            raise ValueError(f"{type(model).__name__} exposes no convolutional layer for Grad-CAM")
        self.target_layer = layer

        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None
        self._handles = [
            layer.register_forward_hook(self._store_activations),
            layer.register_full_backward_hook(self._store_gradients),
        ]

    def _store_activations(self, module, inputs, output) -> None:
        self._activations = output.detach()

    def _store_gradients(self, module, grad_input, grad_output) -> None:
        self._gradients = grad_output[0].detach()

    def release(self) -> None:
        """Remove the hooks."""
        for handle in self._handles:
            handle.remove()
        self._handles = []

    def __enter__(self) -> "GradCAM":
        return self

    def __exit__(self, *exception) -> None:
        self.release()

    def __call__(
        self, images: torch.Tensor, target_classes: torch.Tensor | int | None = None
    ) -> np.ndarray:
        """Return one saliency map per image, upsampled to the input resolution.

        ``target_classes`` defaults to each image's predicted class, i.e. the map
        explains the decision the model actually made.
        """
        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        images = images.clone().requires_grad_(True)
        logits = self.model(images).fine_logits

        if target_classes is None:
            targets = logits.argmax(dim=1)
        elif isinstance(target_classes, int):
            targets = torch.full((images.shape[0],), target_classes, device=images.device)
        else:
            targets = target_classes.to(images.device)

        selected = logits.gather(1, targets.view(-1, 1)).sum()
        selected.backward()

        if self._activations is None or self._gradients is None:
            raise RuntimeError("hooks captured nothing; is the target layer part of the forward pass?")

        # Channel importance = spatially averaged gradient (Selvaraju et al., eq. 1).
        weights = self._gradients.mean(dim=(2, 3), keepdim=True)
        saliency = torch.relu((weights * self._activations).sum(dim=1, keepdim=True))
        saliency = torch.nn.functional.interpolate(
            saliency, size=images.shape[-2:], mode="bilinear", align_corners=False
        )

        # Normalise each map to [0, 1] so that maps are comparable across images.
        flattened = saliency.flatten(1)
        minimum = flattened.min(dim=1, keepdim=True).values
        maximum = flattened.max(dim=1, keepdim=True).values
        normalised = (flattened - minimum) / torch.clamp(maximum - minimum, min=1e-8)
        return normalised.view_as(saliency).squeeze(1).cpu().numpy()


def saliency_for_examples(
    model: FashionModel,
    images: torch.Tensor,
    target_classes: torch.Tensor | int | None = None,
) -> np.ndarray:
    """Convenience wrapper that attaches, runs and releases a :class:`GradCAM`."""
    with GradCAM(model) as explainer:
        return explainer(images, target_classes)


def find_confident_mistakes(
    logits: np.ndarray, targets: np.ndarray, true_class: int, predicted_class: int, top_n: int = 8
) -> np.ndarray:
    """Indices of the most confident ``true_class -> predicted_class`` errors.

    The most confident mistakes are the informative ones: they show where the
    model is not merely uncertain but actively wrong, which is what a Grad-CAM
    panel should be asked to explain.
    """
    from .metrics import softmax

    logits = np.asarray(logits)
    targets = np.asarray(targets).ravel()
    probabilities = softmax(logits)
    predictions = logits.argmax(axis=1)

    mask = (targets == true_class) & (predictions == predicted_class)
    candidates = np.flatnonzero(mask)
    if candidates.size == 0:
        return candidates
    order = np.argsort(-probabilities[candidates, predicted_class])
    return candidates[order[:top_n]]

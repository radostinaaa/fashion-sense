"""Visual similarity search over learned embeddings.

The second half of the catalogue problem. Classification answers "what is this
item"; retrieval answers "what else do we already sell that looks like it",
which is what powers *more like this* modules, duplicate detection in supplier
feeds, and the "shop the look" surface.

We reuse the classifier's penultimate embedding rather than training a separate
metric-learning model, then measure how well that free representation ranks the
catalogue. The evaluation protocol mirrors deployment: the gallery is the
existing catalogue (the training split), the queries are newly arrived items
(the test split), so no item can ever retrieve itself.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from . import config


def l2_normalise(embeddings: np.ndarray, epsilon: float = 1e-12) -> np.ndarray:
    """Scale each row to unit length so that dot product equals cosine similarity."""
    embeddings = np.asarray(embeddings, dtype=np.float32)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    return embeddings / np.maximum(norms, epsilon)


def search(
    query_embeddings: np.ndarray,
    gallery_embeddings: np.ndarray,
    k: int = 10,
    chunk_size: int = 2048,
    device: torch.device | str = "cpu",
) -> tuple[np.ndarray, np.ndarray]:
    """Exact cosine k-nearest-neighbour search.

    Returns ``(neighbour_indices, similarities)``, both shaped ``(n_queries, k)``.
    The similarity matrix is computed in chunks so that a 10 000 x 54 000 search
    never has to be materialised in full.
    """
    queries = torch.as_tensor(l2_normalise(query_embeddings), device=device)
    gallery = torch.as_tensor(l2_normalise(gallery_embeddings), device=device)
    k = min(k, gallery.shape[0])

    index_chunks: list[torch.Tensor] = []
    score_chunks: list[torch.Tensor] = []
    for start in range(0, queries.shape[0], chunk_size):
        similarity = queries[start : start + chunk_size] @ gallery.T
        scores, indices = torch.topk(similarity, k=k, dim=1)
        index_chunks.append(indices.cpu())
        score_chunks.append(scores.cpu())

    return torch.cat(index_chunks).numpy(), torch.cat(score_chunks).numpy()


def precision_at_k(
    neighbour_labels: np.ndarray, query_labels: np.ndarray, k: int | None = None
) -> float:
    """Mean fraction of the top-k neighbours sharing the query's label."""
    neighbour_labels = np.asarray(neighbour_labels)
    query_labels = np.asarray(query_labels).ravel()
    if k is not None:
        neighbour_labels = neighbour_labels[:, :k]
    return float((neighbour_labels == query_labels[:, None]).mean())


def recall_at_k(
    neighbour_labels: np.ndarray, query_labels: np.ndarray, k: int | None = None
) -> float:
    """Fraction of queries with at least one correct item in the top-k.

    This is the metric a *more like this* carousel lives or dies by: the shopper
    only needs one genuinely similar product to click.
    """
    neighbour_labels = np.asarray(neighbour_labels)
    query_labels = np.asarray(query_labels).ravel()
    if k is not None:
        neighbour_labels = neighbour_labels[:, :k]
    return float((neighbour_labels == query_labels[:, None]).any(axis=1).mean())


def mean_average_precision(neighbour_labels: np.ndarray, query_labels: np.ndarray) -> float:
    """Mean average precision over the retrieved ranking (mAP@k).

    Rewards putting the relevant items *early*, not merely somewhere in the list,
    which is what matters when only the first few results are visible.
    """
    neighbour_labels = np.asarray(neighbour_labels)
    query_labels = np.asarray(query_labels).ravel()
    relevant = (neighbour_labels == query_labels[:, None]).astype(np.float64)

    positions = np.arange(1, relevant.shape[1] + 1)
    running_precision = np.cumsum(relevant, axis=1) / positions
    n_relevant = relevant.sum(axis=1)

    with np.errstate(invalid="ignore", divide="ignore"):
        average_precision = np.where(
            n_relevant > 0, (running_precision * relevant).sum(axis=1) / np.maximum(n_relevant, 1), 0.0
        )
    return float(average_precision.mean())


@dataclass
class RetrievalReport:
    """Ranking quality of one embedding space."""

    precision_at_1: float
    precision_at_5: float
    precision_at_10: float
    recall_at_10: float
    map_at_10: float
    department_precision_at_10: float

    def as_dict(self) -> dict[str, float]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


def evaluate_retrieval(
    query_embeddings: np.ndarray,
    query_labels: np.ndarray,
    gallery_embeddings: np.ndarray,
    gallery_labels: np.ndarray,
    k: int = 10,
    device: torch.device | str = "cpu",
) -> tuple[RetrievalReport, np.ndarray, np.ndarray]:
    """Score an embedding space and return the report plus the raw neighbours.

    Alongside the exact-class metrics we report department precision, because a
    shopper browsing a sandal is not badly served by a neighbouring sneaker, but
    is badly served by a neighbouring handbag.
    """
    indices, similarities = search(query_embeddings, gallery_embeddings, k=k, device=device)
    gallery_labels = np.asarray(gallery_labels).ravel()
    neighbour_labels = gallery_labels[indices]

    coarse_lookup = np.asarray(config.FINE_TO_COARSE)
    report = RetrievalReport(
        precision_at_1=precision_at_k(neighbour_labels, query_labels, k=1),
        precision_at_5=precision_at_k(neighbour_labels, query_labels, k=5),
        precision_at_10=precision_at_k(neighbour_labels, query_labels, k=10),
        recall_at_10=recall_at_k(neighbour_labels, query_labels, k=10),
        map_at_10=mean_average_precision(neighbour_labels, query_labels),
        department_precision_at_10=precision_at_k(
            coarse_lookup[neighbour_labels], coarse_lookup[np.asarray(query_labels).ravel()], k=10
        ),
    )
    return report, indices, similarities


def pixel_baseline_embeddings(images: np.ndarray) -> np.ndarray:
    """Flattened raw pixels, the reference any learned embedding must beat.

    Raw-pixel cosine similarity is what a naive implementation would do, and it
    is surprisingly hard to beat on silhouette alone - which is exactly why it is
    the right control.
    """
    images = np.asarray(images, dtype=np.float32)
    return images.reshape(images.shape[0], -1)

"""Tests for embedding search and the ranking metrics."""

from __future__ import annotations

import numpy as np
import pytest

from fashionsense import retrieval


@pytest.fixture()
def clustered_embeddings(rng: np.random.Generator):
    """Ten well-separated clusters: retrieval should be near-perfect on these."""
    n_classes, per_class, dimension = 10, 30, 16
    centres = rng.normal(0, 5, size=(n_classes, dimension))
    labels = np.repeat(np.arange(n_classes), per_class)
    embeddings = centres[labels] + rng.normal(0, 0.2, size=(len(labels), dimension))
    return embeddings.astype(np.float32), labels


class TestNormalisation:
    def test_rows_become_unit_length(self, rng: np.random.Generator) -> None:
        normalised = retrieval.l2_normalise(rng.normal(size=(20, 8)) * 100)
        assert np.linalg.norm(normalised, axis=1) == pytest.approx(np.ones(20), abs=1e-5)

    def test_direction_is_preserved(self, rng: np.random.Generator) -> None:
        embeddings = rng.normal(size=(5, 4))
        normalised = retrieval.l2_normalise(embeddings)
        cosines = (embeddings * normalised).sum(axis=1) / np.linalg.norm(embeddings, axis=1)
        assert cosines == pytest.approx(np.ones(5), abs=1e-5)

    def test_zero_vectors_do_not_produce_nan(self) -> None:
        assert np.isfinite(retrieval.l2_normalise(np.zeros((3, 4)))).all()


class TestSearch:
    def test_returns_the_requested_shapes(self, clustered_embeddings) -> None:
        embeddings, _ = clustered_embeddings
        indices, similarities = retrieval.search(embeddings[:20], embeddings, k=7)

        assert indices.shape == (20, 7)
        assert similarities.shape == (20, 7)

    def test_similarities_are_sorted_descending(self, clustered_embeddings) -> None:
        embeddings, _ = clustered_embeddings
        _, similarities = retrieval.search(embeddings[:20], embeddings, k=10)
        assert np.all(np.diff(similarities, axis=1) <= 1e-6)

    def test_identical_query_and_gallery_retrieves_itself_first(self, clustered_embeddings) -> None:
        embeddings, _ = clustered_embeddings
        indices, similarities = retrieval.search(embeddings, embeddings, k=1)

        assert np.array_equal(indices[:, 0], np.arange(len(embeddings)))
        assert similarities[:, 0] == pytest.approx(np.ones(len(embeddings)), abs=1e-4)

    def test_chunking_does_not_change_the_result(self, clustered_embeddings) -> None:
        """Chunking is an implementation detail; the retrieved ranking must not move.

        Compared on similarity values rather than on indices: different chunk
        shapes take different BLAS kernel paths, so two tied neighbours can swap
        order without the ranking being any different.
        """
        embeddings, _ = clustered_embeddings
        _, whole = retrieval.search(embeddings, embeddings, k=5, chunk_size=10_000)
        _, chunked = retrieval.search(embeddings, embeddings, k=5, chunk_size=7)
        assert whole == pytest.approx(chunked, abs=1e-5)

    def test_k_is_clipped_to_the_gallery_size(self, clustered_embeddings) -> None:
        embeddings, _ = clustered_embeddings
        indices, _ = retrieval.search(embeddings[:3], embeddings[:5], k=50)
        assert indices.shape[1] == 5

    def test_cosine_similarity_ignores_vector_magnitude(self) -> None:
        gallery = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        query = np.array([[100.0, 0.0]], dtype=np.float32)

        indices, similarities = retrieval.search(query, gallery, k=1)
        assert indices[0, 0] == 0
        assert similarities[0, 0] == pytest.approx(1.0, abs=1e-5)


class TestRankingMetrics:
    def test_precision_at_k_on_a_hand_computed_example(self) -> None:
        neighbour_labels = np.array([[1, 1, 0, 1], [2, 0, 0, 0]])
        query_labels = np.array([1, 2])

        assert retrieval.precision_at_k(neighbour_labels, query_labels, k=4) == pytest.approx(0.5)
        assert retrieval.precision_at_k(neighbour_labels, query_labels, k=1) == pytest.approx(1.0)

    def test_recall_at_k_counts_queries_not_items(self) -> None:
        neighbour_labels = np.array([[0, 0, 1], [0, 0, 0]])
        query_labels = np.array([1, 1])

        assert retrieval.recall_at_k(neighbour_labels, query_labels, k=3) == pytest.approx(0.5)
        assert retrieval.recall_at_k(neighbour_labels, query_labels, k=2) == pytest.approx(0.0)

    def test_map_rewards_ranking_relevant_items_first(self) -> None:
        early = np.array([[1, 1, 0, 0]])
        late = np.array([[0, 0, 1, 1]])
        query_labels = np.array([1])

        assert retrieval.mean_average_precision(early, query_labels) > (
            retrieval.mean_average_precision(late, query_labels)
        )

    def test_map_matches_a_hand_computed_value(self) -> None:
        """Relevant at ranks 1 and 3: AP = (1/1 + 2/3) / 2."""
        neighbour_labels = np.array([[1, 0, 1, 0]])
        expected = (1.0 + 2.0 / 3.0) / 2
        assert retrieval.mean_average_precision(neighbour_labels, np.array([1])) == pytest.approx(expected)

    def test_map_is_zero_when_nothing_is_relevant(self) -> None:
        assert retrieval.mean_average_precision(np.array([[0, 0, 0]]), np.array([1])) == 0.0

    def test_perfect_ranking_scores_one_everywhere(self) -> None:
        neighbour_labels = np.array([[3, 3, 3, 3]])
        query_labels = np.array([3])

        assert retrieval.precision_at_k(neighbour_labels, query_labels) == 1.0
        assert retrieval.recall_at_k(neighbour_labels, query_labels) == 1.0
        assert retrieval.mean_average_precision(neighbour_labels, query_labels) == pytest.approx(1.0)


class TestEndToEnd:
    def test_well_separated_clusters_retrieve_almost_perfectly(self, clustered_embeddings) -> None:
        embeddings, labels = clustered_embeddings
        report, indices, _ = retrieval.evaluate_retrieval(
            embeddings[:50], labels[:50], embeddings, labels, k=10
        )

        assert report.precision_at_1 > 0.95
        assert report.map_at_10 > 0.9
        assert indices.shape == (50, 10)

    def test_random_embeddings_retrieve_near_chance(self, rng: np.random.Generator) -> None:
        embeddings = rng.normal(size=(400, 16)).astype(np.float32)
        labels = rng.integers(0, 10, size=400)
        report, _, _ = retrieval.evaluate_retrieval(embeddings, labels, embeddings, labels, k=10)

        # Chance is 0.1; self-retrieval lifts P@10 by at most one slot out of ten.
        assert report.precision_at_10 < 0.25

    def test_department_precision_is_at_least_class_precision(self, clustered_embeddings) -> None:
        embeddings, labels = clustered_embeddings
        report, _, _ = retrieval.evaluate_retrieval(embeddings, labels, embeddings, labels, k=10)
        assert report.department_precision_at_10 >= report.precision_at_10

    def test_report_serialises_to_plain_floats(self, clustered_embeddings) -> None:
        embeddings, labels = clustered_embeddings
        report, _, _ = retrieval.evaluate_retrieval(embeddings, labels, embeddings, labels, k=5)
        assert all(isinstance(value, float) for value in report.as_dict().values())


def test_pixel_baseline_flattens_images() -> None:
    images = np.zeros((7, 1, 28, 28), dtype=np.float32)
    assert retrieval.pixel_baseline_embeddings(images).shape == (7, 784)

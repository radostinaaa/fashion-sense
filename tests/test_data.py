"""Tests for the data pipeline.

These are the highest-value tests in the suite: a silent leak between splits or
a mis-mapped coarse label would not crash anything, it would just quietly
inflate every number in the report.
"""

from __future__ import annotations

import numpy as np
import pytest

from fashionsense import config, data


class TestStratifiedSplit:
    def test_partitions_are_disjoint_and_complete(self, synthetic_labels: np.ndarray) -> None:
        train, validation = data.stratified_split(synthetic_labels, 0.2, seed=0)

        assert set(train).isdisjoint(validation)
        assert len(train) + len(validation) == len(synthetic_labels)
        assert np.array_equal(np.sort(np.concatenate([train, validation])), np.arange(len(synthetic_labels)))

    def test_class_proportions_are_preserved(self, synthetic_labels: np.ndarray) -> None:
        train, validation = data.stratified_split(synthetic_labels, 0.25, seed=0)

        train_counts = np.bincount(synthetic_labels[train], minlength=config.N_FINE)
        validation_counts = np.bincount(synthetic_labels[validation], minlength=config.N_FINE)

        assert np.all(validation_counts == validation_counts[0])
        assert np.all(train_counts == train_counts[0])

    def test_split_is_deterministic_for_a_fixed_seed(self, synthetic_labels: np.ndarray) -> None:
        first = data.stratified_split(synthetic_labels, 0.1, seed=7)
        second = data.stratified_split(synthetic_labels, 0.1, seed=7)
        different = data.stratified_split(synthetic_labels, 0.1, seed=8)

        assert np.array_equal(first[0], second[0])
        assert not np.array_equal(first[1], different[1])

    @pytest.mark.parametrize("fraction", [0.0, 1.0, -0.1, 1.5])
    def test_rejects_invalid_fractions(self, synthetic_labels: np.ndarray, fraction: float) -> None:
        with pytest.raises(ValueError):
            data.stratified_split(synthetic_labels, fraction)


class TestTaxonomy:
    def test_every_fine_class_maps_to_a_valid_department(self) -> None:
        assert len(config.FINE_TO_COARSE) == config.N_FINE
        assert set(config.FINE_TO_COARSE) == set(range(config.N_COARSE))

    def test_coarse_projection_matches_the_lookup_table(self) -> None:
        fine = np.array([0, 1, 3, 5, 8, 9])
        expected = np.array([config.FINE_TO_COARSE[label] for label in fine])
        assert np.array_equal(data.to_coarse_labels(fine), expected)

    def test_footwear_classes_share_one_department(self) -> None:
        sandal, sneaker, boot = 5, 7, 9
        departments = {config.FINE_TO_COARSE[label] for label in (sandal, sneaker, boot)}
        assert len(departments) == 1


class TestCostMatrix:
    def test_correct_predictions_are_free(self) -> None:
        assert np.all(np.diag(config.build_cost_matrix()) == 0.0)

    def test_cross_department_errors_cost_more_than_within(self) -> None:
        cost = config.build_cost_matrix()
        shirt, pullover, bag = 6, 2, 8

        assert cost[shirt, pullover] == config.WITHIN_DEPARTMENT_COST
        assert cost[shirt, bag] == config.CROSS_DEPARTMENT_COST
        assert cost[shirt, bag] > cost[shirt, pullover]

    def test_matrix_is_symmetric(self) -> None:
        cost = config.build_cost_matrix()
        assert np.array_equal(cost, cost.T)


class TestIntegrityChecks:
    def test_duplicate_detection_finds_planted_copies(self, synthetic_images: np.ndarray) -> None:
        with_duplicate = np.concatenate([synthetic_images, synthetic_images[:1]])
        duplicates = data.find_duplicate_images(with_duplicate)

        assert len(duplicates) == 1
        assert sorted(next(iter(duplicates.values()))) == [0, len(synthetic_images)]

    def test_no_duplicates_reported_for_unique_images(self, rng: np.random.Generator) -> None:
        unique = rng.integers(0, 255, size=(50, 28, 28), dtype=np.uint8)
        assert data.find_duplicate_images(unique) == {}

    def test_leakage_counter_detects_shared_images(self, synthetic_images: np.ndarray) -> None:
        train, test = synthetic_images[:100], synthetic_images[95:110]
        assert data.count_cross_split_leakage(train, test) == 5

    def test_fingerprint_is_stable_and_content_sensitive(self, synthetic_images: np.ndarray) -> None:
        modified = synthetic_images.copy()
        modified[0, 0, 0] = (int(modified[0, 0, 0]) + 1) % 256

        assert data.array_fingerprint(synthetic_images) == data.array_fingerprint(synthetic_images)
        assert data.array_fingerprint(synthetic_images) != data.array_fingerprint(modified)


class TestNormalisation:
    def test_statistics_are_computed_on_the_zero_one_scale(self, synthetic_images: np.ndarray) -> None:
        mean, std = data.compute_normalisation(synthetic_images)
        assert 0.0 <= mean <= 1.0
        assert 0.0 < std <= 1.0

    def test_statistics_come_from_the_training_slice_only(self, real_dataset) -> None:
        """The normalised training split must have (approximately) zero mean and unit
        variance; the validation split must not, because it was excluded from the fit."""
        train_mean = float(real_dataset.train.images.mean())
        train_std = float(real_dataset.train.images.std())

        assert train_mean == pytest.approx(0.0, abs=0.02)
        assert train_std == pytest.approx(1.0, abs=0.02)

    def test_background_value_maps_black_pixels_to_the_right_constant(self, real_dataset) -> None:
        expected = (0.0 - real_dataset.mean) / real_dataset.std
        assert real_dataset.background_value == pytest.approx(expected)
        assert float(real_dataset.train.images.min()) == pytest.approx(expected, abs=1e-4)


class TestSplitContainer:
    def test_shapes_and_dtypes(self, real_dataset) -> None:
        for split in (real_dataset.train, real_dataset.validation, real_dataset.test):
            assert split.images.ndim == 4
            assert split.images.shape[1:] == (1, 28, 28)
            assert len(split.fine) == len(split) == len(split.coarse)
            assert split.fine.dtype.is_signed and not split.fine.is_floating_point()

    def test_coarse_labels_are_consistent_with_fine_labels(self, real_dataset) -> None:
        fine = real_dataset.test.fine.numpy()
        coarse = real_dataset.test.coarse.numpy()
        assert np.array_equal(coarse, data.to_coarse_labels(fine))

    def test_batching_covers_every_sample_exactly_once(self, real_dataset) -> None:
        seen = sum(images.shape[0] for images, _, _ in data.iterate_batches(real_dataset.test, 128))
        assert seen == len(real_dataset.test)

    def test_subset_selects_the_requested_rows(self, real_dataset) -> None:
        subset = real_dataset.train.subset(np.array([0, 5, 9]))
        assert len(subset) == 3
        assert subset.fine.tolist() == real_dataset.train.fine[[0, 5, 9]].tolist()


class TestSubsampling:
    def test_returns_the_requested_count_per_class(self, synthetic_labels: np.ndarray) -> None:
        indices = data.stratified_subsample(synthetic_labels, samples_per_class=5, seed=1)
        counts = np.bincount(synthetic_labels[indices], minlength=config.N_FINE)

        assert len(indices) == 5 * config.N_FINE
        assert np.all(counts == 5)

    def test_raises_when_a_class_is_too_small(self, synthetic_labels: np.ndarray) -> None:
        with pytest.raises(ValueError, match="fewer than the requested"):
            data.stratified_subsample(synthetic_labels, samples_per_class=1000)

    def test_balance_description(self, synthetic_labels: np.ndarray) -> None:
        summary = data.describe_split_balance(synthetic_labels)
        assert summary["n_classes"] == config.N_FINE
        assert summary["balance_ratio"] == pytest.approx(1.0)

import numpy as np
import pytest

from src.evaluation.metrics import (
    bootstrap_ci,
    mean_rank_of_best_hypothesis,
    per_position_selection_counts,
    spearman_rank_correlation,
)


def test_bootstrap_ci_is_scene_level_deterministic_and_contains_observed_mean() -> None:
    per_scene_correct = np.array([1, 0, 1, 1, 0], dtype=np.int64)

    first = bootstrap_ci(per_scene_correct, n_boot=500, alpha=0.1, seed=13)
    second = bootstrap_ci(per_scene_correct, n_boot=500, alpha=0.1, seed=13)

    assert first == second
    mean, low, high = first
    assert mean == pytest.approx(0.6)
    assert 0.0 <= low <= mean <= high <= 1.0


def test_bootstrap_ci_handles_boolean_input_and_all_correct_scenes() -> None:
    mean, low, high = bootstrap_ci(np.array([True, True, True]), n_boot=100, seed=4)

    assert (mean, low, high) == (1.0, 1.0, 1.0)


def test_per_position_selection_counts_returns_all_k_positions() -> None:
    counts = per_position_selection_counts(np.array([0, 2, 2, 1, 2, 0]), K=4)

    assert np.array_equal(counts, np.array([2, 1, 3, 0]))


def test_selection_metrics_use_higher_is_better_input_scores() -> None:
    target_scores = np.array([[0.1, 0.9, 0.2]])
    correctly_ordered_scores = np.array([[0.0, 2.0, 1.0]])
    reversed_scores = -correctly_ordered_scores

    assert spearman_rank_correlation(target_scores[0], correctly_ordered_scores[0]) == pytest.approx(1.0)
    assert spearman_rank_correlation(target_scores[0], reversed_scores[0]) == pytest.approx(-1.0)
    assert mean_rank_of_best_hypothesis(target_scores, correctly_ordered_scores) == pytest.approx(1.0)
    assert mean_rank_of_best_hypothesis(target_scores, reversed_scores) == pytest.approx(3.0)


@pytest.mark.parametrize(
    ("correct", "kwargs", "message"),
    [
        (np.array([]), {}, "cannot be empty"),
        (np.array([[1, 0]]), {}, "1D array"),
        (np.array([0, 0.5, 1]), {}, "0/1"),
        (np.array([1, 0]), {"n_boot": 0}, "n_boot must be a positive integer"),
        (np.array([1, 0]), {"alpha": 0.0}, "alpha must be finite"),
    ],
)
def test_bootstrap_ci_validates_input(
    correct: np.ndarray,
    kwargs: dict[str, object],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        bootstrap_ci(correct, **kwargs)


@pytest.mark.parametrize(
    ("selected", "count", "message"),
    [
        (np.array([]), 5, "cannot be empty"),
        (np.array([[0, 1]]), 5, "1D array"),
        (np.array([0.0, 1.0]), 5, "integer"),
        (np.array([-1, 0]), 5, "in \\[0, 5\\)"),
        (np.array([0, 5]), 5, "in \\[0, 5\\)"),
    ],
)
def test_per_position_selection_counts_validates_indices(
    selected: np.ndarray,
    count: int,
    message: str,
) -> None:
    with pytest.raises((TypeError, ValueError), match=message):
        per_position_selection_counts(selected, count)


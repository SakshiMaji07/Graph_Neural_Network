import numpy as np
import pytest

from src.evaluation.metrics import (
    bootstrap_ci,
    mcnemar_exact,
    mean_rank_of_best_hypothesis,
    paired_bootstrap_diff,
    per_scene_correct,
    per_position_selection_counts,
    rank_of_best,
    spearman_rank_correlation,
    top_k_accuracy,
    wilcoxon_rank_diff,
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


def test_tie_aware_ranks_and_top_k_accuracy_use_higher_is_better_scores() -> None:
    scores = np.array([[0.9, 0.9, 0.2], [0.3, 0.3, 0.1]])
    target_best = np.array([1, 0])

    ranks = rank_of_best(scores, target_best)

    assert ranks.tolist() == pytest.approx([1.5, 1.5])
    assert top_k_accuracy(scores, target_best, k=1) == 0.0
    assert top_k_accuracy(scores, target_best, k=2) == 1.0
    assert np.array_equal(
        per_scene_correct(np.array([1, 2]), target_best),
        np.array([True, False]),
    )


def test_paired_bootstrap_resamples_scene_differences_jointly() -> None:
    correct_a = np.array([1, 1, 0, 0], dtype=bool)
    correct_b = np.array([0, 1, 0, 1], dtype=bool)

    first = paired_bootstrap_diff(correct_a, correct_b, n_boot=500, seed=7)
    second = paired_bootstrap_diff(correct_a, correct_b, n_boot=500, seed=7)

    assert first == second
    mean, low, high = first
    assert mean == pytest.approx(0.0)
    assert low <= mean <= high


def test_mcnemar_exact_uses_two_sided_binomial_probability() -> None:
    result = mcnemar_exact(
        np.array([1, 1, 1, 0, 0], dtype=bool),
        np.array([0, 0, 0, 0, 0], dtype=bool),
    )

    assert result == {"a_only": 3, "b_only": 0, "p_value": pytest.approx(0.25)}
    assert mcnemar_exact(np.ones(3, dtype=bool), np.ones(3, dtype=bool)) == {
        "a_only": 0,
        "b_only": 0,
        "p_value": 1.0,
    }


def test_wilcoxon_rank_diff_handles_pairs_and_all_zero_differences() -> None:
    result = wilcoxon_rank_diff(
        np.array([1.0, 1.0, 3.0]),
        np.array([3.0, 2.0, 3.0]),
    )
    all_equal = wilcoxon_rank_diff(np.array([1.0, 2.0]), np.array([1.0, 2.0]))

    assert result["statistic"] == pytest.approx(0.0)
    assert result["p_value"] == pytest.approx(0.5)
    assert all_equal == {"statistic": 0.0, "p_value": 1.0}


def test_bootstrap_ci_accepts_general_finite_per_scene_metrics() -> None:
    result = bootstrap_ci(np.array([-1.0, 0.5, 2.0]), n_boot=200, seed=4)

    assert result[0] == pytest.approx(0.5)
    assert result[1] <= result[0] <= result[2]


@pytest.mark.parametrize(
    ("correct", "kwargs", "message"),
    [
        (np.array([]), {}, "cannot be empty"),
        (np.array([[1, 0]]), {}, "1D array"),
        (np.array([0, np.nan, 1]), {}, "finite"),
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


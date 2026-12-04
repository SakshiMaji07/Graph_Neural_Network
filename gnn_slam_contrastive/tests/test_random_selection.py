import numpy as np
import pytest
import torch

from src.baselines.random_selection import (
    empirical_random_runs,
    expected_random_metrics,
    expected_random_top1,
    random_scores,
    random_select,
)


@pytest.mark.parametrize("K", [1, 2, 5, 10])
def test_expected_random_top1_is_reciprocal_of_hypothesis_count(K: int) -> None:
    assert expected_random_top1(K) == pytest.approx(1.0 / K)


def test_expected_random_metrics_match_analytic_values() -> None:
    assert expected_random_metrics(5) == {
        "top1": 0.2,
        "top2": 0.4,
        "mean_rank_of_best": 3.0,
    }


def test_random_scores_are_reproducible_per_scene_and_run() -> None:
    scores = random_scores(3, 5, base_seed=23, run_idx=4)
    repeated = random_scores(3, 5, base_seed=23, run_idx=4)
    one_scene = random_scores(1, 5, base_seed=23, run_idx=4)

    assert scores.shape == (3, 5)
    assert scores.dtype == torch.float32
    assert bool(((scores >= 0) & (scores < 1)).all())
    assert torch.equal(scores, repeated)
    assert torch.equal(scores[0], one_scene[0])
    assert not torch.equal(scores[0], scores[1])
    assert not torch.equal(scores, random_scores(3, 5, base_seed=23, run_idx=5))


def test_random_select_returns_a_full_low_score_first_ranking() -> None:
    first = random_select(8, 5, base_seed=17, run_idx=2)
    second = random_select(8, 5, base_seed=17, run_idx=2)

    assert first.scores.shape == (8, 5)
    assert first.selected.shape == (8,)
    assert first.ranking.shape == (8, 5)
    assert first.distances.shape == (8, 5, 5)
    assert torch.equal(first.selected, first.ranking[:, 0])
    assert torch.equal(first.scores, second.scores)
    assert torch.equal(first.selected, second.selected)
    assert bool((first.margin >= 0).all())


def test_empirical_random_runs_returns_reproducible_top1_statistics() -> None:
    targets = np.array([0, 1, 2, 3, 4], dtype=np.int64)

    first = empirical_random_runs(5, 5, base_seed=13, n_runs=20, target_best=targets)
    second = empirical_random_runs(5, 5, base_seed=13, n_runs=20, target_best=targets)

    assert first == second
    assert 0.0 <= first["top1_mean"] <= 1.0
    assert first["top1_std"] >= 0.0


@pytest.mark.parametrize(
    ("function", "args"),
    [
        (expected_random_top1, (0,)),
        (expected_random_top1, (-1,)),
        (expected_random_metrics, (1,)),
        (random_scores, (0, 5, 1)),
        (random_scores, (2, 0, 1)),
        (random_scores, (2, 5, 1, -1)),
        (random_select, (0, 5, 1)),
        (random_select, (2, 0, 1)),
    ],
)
def test_random_baselines_reject_invalid_sizes_and_runs(function, args) -> None:
    with pytest.raises(ValueError):
        function(*args)


def test_empirical_random_runs_validates_target_best_shape_and_indices() -> None:
    with pytest.raises(ValueError, match="target_best must have shape"):
        empirical_random_runs(2, 3, 1, 4, np.array([0]))
    with pytest.raises(ValueError, match=r"indices must be in \[0, 3\)"):
        empirical_random_runs(2, 3, 1, 4, np.array([0, 3]))

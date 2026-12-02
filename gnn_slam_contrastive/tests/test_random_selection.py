import pytest
import torch

from src.baselines.random_selection import (
    expected_random_top1,
    random_scores,
    random_select,
)


@pytest.mark.parametrize("K", [1, 2, 5, 10])
def test_expected_random_top1_is_reciprocal_of_hypothesis_count(K: int) -> None:
    assert expected_random_top1(K) == pytest.approx(1.0 / K)


def test_random_select_returns_valid_long_indices_and_replays_seed() -> None:
    first = random_select(100, 5, torch.Generator().manual_seed(17))
    second = random_select(100, 5, torch.Generator().manual_seed(17))

    assert first.shape == (100,)
    assert first.dtype == torch.long
    assert bool(((first >= 0) & (first < 5)).all())
    assert torch.equal(first, second)


def test_random_scores_are_reproducible_and_ranking_shaped() -> None:
    first = random_scores(8, 5, torch.Generator().manual_seed(23))
    second = random_scores(8, 5, torch.Generator().manual_seed(23))

    assert first.shape == (8, 5)
    assert first.dtype == torch.float32
    assert bool(((first >= 0) & (first < 1)).all())
    assert torch.equal(first, second)


@pytest.mark.parametrize(
    ("function", "args"),
    [
        (expected_random_top1, (0,)),
        (expected_random_top1, (-1,)),
        (random_select, (0, 5)),
        (random_select, (2, 0)),
        (random_scores, (1, -3)),
    ],
)
def test_random_baselines_reject_non_positive_sizes(function, args) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        function(*args)


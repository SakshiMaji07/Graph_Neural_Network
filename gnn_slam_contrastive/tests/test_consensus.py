import pytest
import torch

from src.selection.consensus import (
    consensus_scores,
    consensus_select,
    pairwise_distances,
    select_medoid,
)


@pytest.mark.parametrize(
    ("metric", "expected_distance"),
    [
        ("cosine", 1.0),
        ("euclidean", 2.0),
        ("l2_normalized_euclidean", 2**0.5),
    ],
)
def test_pairwise_distance_metrics_are_symmetric_with_zero_diagonal(
    metric: str,
    expected_distance: float,
) -> None:
    embeddings = torch.tensor([[[1.0, 0.0], [0.0, 2.0], [0.0, 3.0]]])

    distances = pairwise_distances(embeddings, metric=metric)  # type: ignore[arg-type]

    assert distances.shape == (1, 3, 3)
    assert torch.allclose(distances, distances.transpose(1, 2))
    assert torch.equal(torch.diagonal(distances, dim1=1, dim2=2), torch.zeros(1, 3))
    assert distances[0, 0, 1].item() == pytest.approx(expected_distance)


def test_consensus_scores_exclude_diagonal_and_aggregate_mean_or_median() -> None:
    distances = torch.tensor(
        [[[99.0, 1.0, 3.0], [1.0, 99.0, 5.0], [3.0, 5.0, 99.0]]]
    )

    mean_scores = consensus_scores(distances, aggregation="mean")
    median_scores = consensus_scores(distances, aggregation="median")

    assert torch.allclose(mean_scores, torch.tensor([[2.0, 3.0, 4.0]]))
    assert torch.allclose(median_scores, torch.tensor([[2.0, 3.0, 4.0]]))


def test_select_medoid_resolves_ties_by_lowest_index() -> None:
    scores = torch.tensor([[1.0, 1.0, 2.0], [4.0, 2.0, 2.0]])

    selected = select_medoid(scores)

    assert torch.equal(selected, torch.tensor([0, 1], dtype=torch.long))


def test_consensus_select_returns_ranking_margin_and_tie_mask() -> None:
    # Hypotheses 0 and 1 are symmetrically placed around hypothesis 2,
    # resulting in equal centrality for 0 and 1.
    embeddings = torch.tensor(
        [
            [[-1.0, 0.0], [1.0, 0.0], [0.0, 2.0]],
            [[1.0, 0.0], [0.0, 1.0], [0.0, 2.0]],
        ]
    )

    result = consensus_select(embeddings, metric="euclidean", aggregation="mean")

    assert result.distances.shape == (2, 3, 3)
    assert result.scores.shape == (2, 3)
    assert result.selected.dtype == torch.long
    assert result.ranking.dtype == torch.long
    assert result.ranking.shape == (2, 3)
    assert result.margin.shape == (2,)
    assert result.tie_mask.dtype == torch.bool
    assert result.tie_mask.tolist() == [True, False]
    assert result.selected.tolist() == [0, 1]
    assert result.ranking[0].tolist() == [0, 1, 2]
    assert result.margin[0].item() == pytest.approx(0.0)
    assert result.margin[1].item() > 0


def test_five_point_example_selects_known_euclidean_medoid() -> None:
    points = torch.tensor(
        [[[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [10.0, 0.0], [11.0, 0.0]]]
    )

    result = consensus_select(points, metric="euclidean", aggregation="mean")

    assert result.selected.tolist() == [2]
    assert result.ranking[0].tolist() == result.scores[0].argsort().tolist()
    assert torch.allclose(result.distances, result.distances.transpose(1, 2))
    assert torch.equal(
        torch.diagonal(result.distances, dim1=1, dim2=2),
        torch.zeros((1, 5)),
    )
    assert result.scores[0, 2] == result.scores.min()


@pytest.mark.parametrize(
    ("embeddings", "metric", "aggregation", "message"),
    [
        (torch.randn(2, 2, 4), "cosine", "mean", "at least 3 hypotheses"),
        (torch.randn(2, 3, 4), "bad", "mean", "metric must be"),
        (torch.randn(2, 3, 4), "cosine", "bad", "aggregation must be"),
    ],
)
def test_consensus_select_validates_inputs(
    embeddings: torch.Tensor,
    metric: str,
    aggregation: str,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        consensus_select(embeddings, metric=metric, aggregation=aggregation)  # type: ignore[arg-type]


def test_consensus_scores_requires_at_least_three_hypotheses() -> None:
    with pytest.raises(ValueError, match="at least 3 hypotheses"):
        consensus_scores(torch.zeros(1, 2, 2))
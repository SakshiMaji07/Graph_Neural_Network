import numpy as np
import pytest
import torch

from src.evaluation.diagnostics import (
    alignment_uniformity,
    collapse_stats,
    dispersion_vs_spread_corr,
    failure_cases,
    medoid_vs_best_confusion,
    scene_dispersion,
    target_spread,
)


def test_collapse_stats_reports_spread_and_effective_rank() -> None:
    embeddings = torch.tensor([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])

    stats = collapse_stats(embeddings)

    assert stats["mean_dim_std"] == pytest.approx(torch.tensor([0.8164966, 0.0]).mean().item())
    assert stats["min_dim_std"] == 0.0
    assert stats["effective_rank"] == pytest.approx(1.0)


def test_alignment_uniformity_uses_normalized_embeddings() -> None:
    p1 = torch.tensor([[1.0, 0.0], [0.0, 2.0]])
    p2 = torch.tensor([[2.0, 0.0], [0.0, 4.0]])

    stats = alignment_uniformity(p1, p2)

    assert stats["alignment"] == pytest.approx(0.0)
    assert stats["uniformity"] < 0.0


def test_scene_dispersion_and_target_spread_return_per_scene_values() -> None:
    embeddings = torch.tensor(
        [
            [[0.0, 0.0], [3.0, 0.0], [0.0, 4.0]],
            [[1.0, 1.0], [1.0, 2.0], [1.0, 3.0]],
        ]
    )
    targets = torch.tensor([[0.9, 0.2, 0.5], [0.8, 0.7, 0.3]])

    dispersion = scene_dispersion(embeddings)
    spread = target_spread(targets)

    expected_first_dispersion = (3.0 + 4.0 + 5.0) / 3.0
    assert torch.allclose(dispersion, torch.tensor([expected_first_dispersion, 4 / 3]))
    assert torch.allclose(spread, torch.tensor([0.7, 0.5]))


def test_dispersion_spread_correlation_and_undefined_case() -> None:
    embeddings = torch.tensor(
        [
            [[0.0], [1.0], [2.0]],
            [[0.0], [2.0], [4.0]],
            [[0.0], [3.0], [6.0]],
        ]
    )
    targets = torch.tensor([[1.0, 0.9, 0.8], [1.0, 0.8, 0.6], [1.0, 0.7, 0.4]])

    assert dispersion_vs_spread_corr(embeddings, targets) == pytest.approx(1.0)
    assert np.isnan(dispersion_vs_spread_corr(embeddings[:1], targets[:1]))


def test_medoid_vs_best_confusion_rows_are_selected_and_columns_are_target() -> None:
    selected = np.array([0, 2, 1, 2])
    target_best = np.array([0, 1, 1, 2])

    confusion = medoid_vs_best_confusion(selected, target_best, K=3)

    expected = np.array([[1, 0, 0], [0, 1, 0], [0, 1, 1]])
    assert np.array_equal(confusion, expected)


def test_failure_cases_returns_high_margin_wrong_scenes_only() -> None:
    cases = failure_cases(
        scene_ids=["a", "b", "c", "d"],
        selected=np.array([0, 1, 0, 2]),
        target_best=np.array([0, 0, 1, 1]),
        margin=np.array([0.1, 0.2, 0.9, 0.9]),
    )

    assert cases == [
        {"scene_id": "c", "selected": 0, "target_best": 1, "margin": 0.9},
        {"scene_id": "d", "selected": 2, "target_best": 1, "margin": 0.9},
    ]


def test_diagnostics_validate_shapes_and_non_finite_data() -> None:
    with pytest.raises(ValueError, match="shape"):
        collapse_stats(torch.ones(2))
    with pytest.raises(ValueError, match="finite"):
        scene_dispersion(torch.tensor([[[0.0], [float("nan")]]]))
    with pytest.raises(ValueError, match="same shape"):
        alignment_uniformity(torch.ones(2, 3), torch.ones(3, 2))
    with pytest.raises(ValueError, match="same number of scenes"):
        dispersion_vs_spread_corr(torch.ones(1, 3, 2), torch.ones(2, 3))

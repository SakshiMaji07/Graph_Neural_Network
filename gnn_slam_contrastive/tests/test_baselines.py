import math
from pathlib import Path

import numpy as np
import pytest
import torch

import src.baselines.feature_stats_consensus as feature_stats_module
from src.baselines.feature_stats_consensus import (
    FeatureScaler,
    feature_stats_consensus,
    fit_scaler,
)
from src.baselines.pose_consensus import (
    pairwise_pose_distance,
    pose_consensus,
    wrap_angle,
)
from src.baselines.random_selection import (
    empirical_random_runs,
    expected_random_metrics,
    random_scores,
)
from src.data.graph_schema import GraphData
from src.evaluation.metrics import (
    mcnemar_exact,
    paired_bootstrap_diff,
    top_k_accuracy,
)


def _graph(offset: float = 0.0) -> GraphData:
    """Make a small valid graph with a controllable bearing descriptor."""
    x = torch.zeros((4, 8), dtype=torch.float32)
    x[:, 0] = torch.tensor([0.0, 1.0, 0.0, 1.0])
    x[:, 1] = torch.arange(4, dtype=torch.float32) * 0.1 + offset
    x[:, 2] = torch.tensor([1.0, 2.0, 3.0, 4.0])
    x[:, 3] = 2.0
    x[:, 4] = 2.0
    x[:, 5] = 1.0
    x[:, 7] = 0.5
    edge_index = torch.tensor(
        [[0, 1, 1, 2, 2, 3, 3, 0], [1, 0, 2, 1, 3, 2, 0, 3]],
        dtype=torch.long,
    )
    return GraphData(x=x, edge_index=edge_index)


def test_random_scores_are_repeatable_and_independent_across_scenes() -> None:
    scores = random_scores(5, 5, base_seed=817, run_idx=3)

    assert torch.equal(scores, random_scores(5, 5, base_seed=817, run_idx=3))
    assert not torch.equal(scores[0], scores[1])
    assert not torch.equal(scores[1], scores[2])
    assert expected_random_metrics(5)["top1"] == pytest.approx(1.0 / 5)


def test_empirical_random_top1_is_within_three_standard_errors() -> None:
    num_scenes = 20
    num_runs = 1000
    target_best = np.arange(num_scenes, dtype=np.int64) % 5

    result = empirical_random_runs(
        num_scenes,
        5,
        base_seed=2026,
        n_runs=num_runs,
        target_best=target_best,
    )
    standard_error = math.sqrt(0.2 * 0.8 / (num_scenes * num_runs))

    assert abs(result["top1_mean"] - 0.2) <= 3.0 * standard_error


def test_feature_stats_identical_hypotheses_have_equal_tied_scores() -> None:
    result = feature_stats_consensus(
        [_graph() for _ in range(5)],
        mode="per_scene",
        metric="euclidean",
    )

    assert torch.equal(result.scores, torch.zeros_like(result.scores))
    assert result.tie_mask.tolist() == [True]


def test_feature_stats_outlier_is_not_selected_and_is_permutation_equivariant() -> None:
    descriptors = torch.tensor(
        [[[0.0, 0.0], [0.1, 0.0], [-0.1, 0.0], [0.0, 0.1], [20.0, 20.0]]],
        dtype=torch.float64,
    )
    original = feature_stats_consensus(
        descriptors,
        mode="per_scene",
        metric="euclidean",
    )
    permutation = torch.tensor([4, 2, 0, 3, 1])
    permuted = feature_stats_consensus(
        descriptors[:, permutation],
        mode="per_scene",
        metric="euclidean",
    )

    assert int(original.selected[0]) != 4
    assert torch.allclose(permuted.scores, original.scores[:, permutation])
    assert int(permuted.selected[0]) == int(
        torch.nonzero(permutation == original.selected[0], as_tuple=True)[0][0]
    )


def test_feature_scaler_round_trip_and_fit_uses_only_supplied_train_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    train_graphs = [_graph(float(index)) for index in range(3)]
    train_paths = [tmp_path / "train" / f"h{index}.npz" for index in range(3)]
    test_graph = _graph(1000.0)
    test_graph.source_path = str(tmp_path / "test" / "h0.npz")
    for graph, source in zip(train_graphs, train_paths):
        graph.source_path = str(source)

    seen_paths: list[Path] = []
    original_descriptor = feature_stats_module.graph_descriptor

    def record_descriptor(graph: GraphData) -> torch.Tensor:
        seen_paths.append(Path(graph.source_path))
        return original_descriptor(graph)

    monkeypatch.setattr(feature_stats_module, "graph_descriptor", record_descriptor)
    with pytest.warns(RuntimeWarning, match="Constant training descriptor"):
        scaler = fit_scaler(train_graphs)
    assert seen_paths == train_paths
    assert Path(test_graph.source_path) not in seen_paths

    output = tmp_path / "scaler.json"
    scaler.to_json(output)
    restored = FeatureScaler.from_json(output)

    assert torch.equal(restored.mean, scaler.mean)
    assert torch.equal(restored.std, scaler.std)
    assert restored.feature_names == scaler.feature_names
    assert restored.n_graphs == scaler.n_graphs
    assert restored.descriptor_version == scaler.descriptor_version


def test_pose_angle_wrap_distance_cluster_outlier_and_small_k() -> None:
    angles = wrap_angle(torch.tensor([0.01, 2.0 * math.pi - 0.01]))
    boundary_poses = torch.tensor(
        [[[0.0, 0.0, 0.01], [0.0, 0.0, 2.0 * math.pi - 0.01], [0.0, 0.0, 0.02]]]
    )
    boundary_distances = pairwise_pose_distance(
        boundary_poses,
        combine="normalized_quadrature",
        sigma_t=1.0,
        sigma_r=1.0,
    )
    clustered_poses = torch.tensor(
        [[
            [0.0, 0.0, 0.0],
            [0.05, 0.0, 0.01],
            [-0.05, 0.0, -0.01],
            [0.0, 0.05, 0.0],
            [20.0, 20.0, 0.0],
        ]]
    )
    clustered = pose_consensus(
        clustered_poses,
        combine="normalized_quadrature",
        sigma_t=1.0,
        sigma_r=1.0,
    )

    assert abs(float(angles[0] - angles[1])) < 0.03
    assert boundary_distances[0, 0, 1].item() == pytest.approx(0.02, abs=1e-5)
    assert int(clustered.selected[0]) < 4
    three_pose_result = pose_consensus(torch.zeros((1, 3, 3)))
    assert three_pose_result.selected.shape == (1,)
    with pytest.raises(ValueError, match="at least 3 hypotheses"):
        pose_consensus(torch.zeros((1, 2, 3)))


def test_selection_metrics_cover_top_k_paired_bootstrap_and_mcnemar() -> None:
    scores = np.asarray([[0.9, 0.8, 0.3, 0.2, 0.1]])
    targets = np.asarray([0])
    correct = np.asarray([True, False, True, True])

    assert top_k_accuracy(scores, targets, k=1) == 1.0
    assert top_k_accuracy(scores, targets, k=2) == 1.0
    assert paired_bootstrap_diff(correct, correct, n_boot=100, seed=2) == (
        0.0,
        0.0,
        0.0,
    )
    assert mcnemar_exact(correct, correct) == {
        "a_only": 0,
        "b_only": 0,
        "p_value": 1.0,
    }

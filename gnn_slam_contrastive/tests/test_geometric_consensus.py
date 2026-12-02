import json
import math
from pathlib import Path

import pytest
import torch

from src.baselines.geometric_consensus import (
    feature_stats_consensus,
    graph_descriptor,
    load_hypothesis_poses,
    pose_consensus,
)
from src.data.graph_schema import GraphData


def graph(offset: float, node_count: int = 3) -> GraphData:
    x = torch.zeros((node_count, 8), dtype=torch.float32)
    x[:, 0] = offset
    x[:, 1] = torch.arange(node_count, dtype=torch.float32) + offset
    x[:, 4] = 2.0 + offset
    edge_index = torch.tensor([[0, 1], [1, 2]], dtype=torch.long)
    return GraphData(x=x, edge_index=edge_index)


def test_graph_descriptor_has_expected_statistics_and_size_features() -> None:
    sample = graph(offset=0.0, node_count=3)

    descriptor = graph_descriptor(sample)

    assert descriptor.shape == (34,)
    assert descriptor[0].item() == pytest.approx(0.0)
    assert descriptor[8].item() == pytest.approx(0.0)
    assert descriptor[16].item() == pytest.approx(0.0)
    assert descriptor[24].item() == pytest.approx(0.0)
    assert descriptor[-2].item() == pytest.approx(math.log(3))
    assert descriptor[-1].item() == pytest.approx(2 / 3)


def test_feature_stats_consensus_selects_central_descriptor() -> None:
    hypotheses = [graph(0.0), graph(1.0), graph(2.0), graph(3.0), graph(100.0)]

    result = feature_stats_consensus(hypotheses)

    assert result.distances.shape == (1, 5, 5)
    assert result.scores.shape == (1, 5)
    assert result.selected.shape == (1,)
    assert result.selected.item() == 2
    assert result.ranking.shape == (1, 5)


def test_pose_consensus_wraps_angle_difference_across_pi() -> None:
    poses = torch.tensor(
        [
            [0.0, 0.0, math.pi - 0.05],
            [0.0, 0.0, -math.pi + 0.05],
            [2.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )

    result = pose_consensus(poses, sigma_t=1.0, sigma_r=1.0)

    assert result.distances.shape == (1, 3, 3)
    assert result.distances[0, 0, 1].item() == pytest.approx(0.1, abs=1e-5)
    assert result.distances[0, 0, 1] < result.distances[0, 0, 2]
    assert result.selected.shape == (1,)


def test_load_hypothesis_poses_ignores_gt_and_preserves_h1_to_h5_order(
    tmp_path: Path,
) -> None:
    scene_dir = tmp_path / "scene"
    scene_dir.mkdir()
    metadata = {
        "gt_pose": "intentionally not a pose",
        "hypotheses": {
            f"h{index}": {
                "pose": {
                    "position": [float(index), float(-index)],
                    "rotation": index / 10,
                }
            }
            for index in range(1, 6)
        },
    }
    (scene_dir / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")

    poses = load_hypothesis_poses(scene_dir)

    assert poses.shape == (5, 3)
    assert torch.equal(
        poses,
        torch.tensor(
            [[float(i), float(-i), i / 10] for i in range(1, 6)],
            dtype=torch.float32,
        ),
    )


def test_load_hypothesis_poses_supports_legacy_pose_list(tmp_path: Path) -> None:
    scene_dir = tmp_path / "scene"
    scene_dir.mkdir()
    metadata = {
        "hypotheses": [
            {"position": [float(i), 0.0], "rotation": 0.0}
            for i in range(1, 6)
        ]
    }
    (scene_dir / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")

    poses = load_hypothesis_poses(scene_dir)

    assert poses.shape == (5, 3)
    assert torch.equal(poses[:, 0], torch.arange(1, 6, dtype=torch.float32))


def test_pose_consensus_rejects_bad_inputs_and_scales() -> None:
    poses = torch.zeros((3, 3))

    with pytest.raises(ValueError, match="sigma_t must be finite and positive"):
        pose_consensus(poses, sigma_t=0.0, sigma_r=1.0)
    with pytest.raises(ValueError, match="sigma_r must be finite and positive"):
        pose_consensus(poses, sigma_t=1.0, sigma_r=float("inf"))
    with pytest.raises(ValueError, match="at least 3 hypotheses"):
        pose_consensus(torch.zeros((2, 3)), sigma_t=1.0, sigma_r=1.0)

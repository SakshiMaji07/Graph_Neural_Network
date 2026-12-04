import json
import math
from pathlib import Path

import pytest
import torch

from src.baselines.pose_consensus import (
    load_hypothesis_poses,
    pairwise_pose_distance,
    pose_consensus,
    wrap_angle,
)


def test_pose_loader_uses_requested_hypothesis_order_only(tmp_path: Path) -> None:
    scene_dir = tmp_path / "scene"
    scene_dir.mkdir()
    metadata = {
        "gt_pose": {"unexpected": True},
        "hypotheses": {
            f"h{index}": {
                "pose": {
                    "position": [float(index), 0.0],
                    "rotation": float(index) / 10,
                }
            }
            for index in range(1, 6)
        },
    }
    (scene_dir / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")

    poses = load_hypothesis_poses(scene_dir, ["h3", "h1", "h5", "h2", "h4"])

    assert poses[:, 0].tolist() == [3.0, 1.0, 5.0, 2.0, 4.0]


def test_pose_loader_reports_missing_hypothesis_keys(tmp_path: Path) -> None:
    scene_dir = tmp_path / "scene"
    scene_dir.mkdir()
    (scene_dir / "metadata.json").write_text(
        json.dumps({"hypotheses": {"h1": {}, "h2": {}}}),
        encoding="utf-8",
    )

    with pytest.raises(KeyError, match=r"available hypothesis keys:.*h1.*h2"):
        load_hypothesis_poses(scene_dir)


def test_wrap_angle_and_pairwise_pose_distance_are_symmetric() -> None:
    angles = torch.tensor([0.0, 2 * math.pi, -math.pi, math.pi])

    wrapped = wrap_angle(angles)

    assert wrapped[0].item() == pytest.approx(wrapped[1].item(), abs=1e-6)
    assert wrapped[2].item() == pytest.approx(math.pi)
    assert wrapped[3].item() == pytest.approx(math.pi)

    poses = torch.tensor(
        [[[0.0, 0.0, 0.0], [1.0, 0.0, math.pi / 2], [2.0, 0.0, 0.0]]]
    )
    distances = pairwise_pose_distance(
        poses,
        combine="weighted_sum",
        alpha=2.0,
        beta=3.0,
    )

    assert torch.allclose(distances, distances.transpose(1, 2))
    assert torch.equal(torch.diagonal(distances, dim1=1, dim2=2), torch.zeros((1, 3)))
    assert distances[0, 0, 1].item() == pytest.approx(2.0 + 3.0 * math.pi / 2)


def test_pose_consensus_handles_batched_scenes() -> None:
    poses = torch.tensor(
        [
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
            ],
            [
                [10.0, 0.0, 0.0],
                [11.0, 0.0, 0.0],
                [12.0, 0.0, 0.0],
            ],
        ]
    )

    result = pose_consensus(poses, combine="normalized_quadrature", sigma_t=1, sigma_r=1)

    assert result.distances.shape == (2, 3, 3)
    assert result.selected.tolist() == [1, 1]

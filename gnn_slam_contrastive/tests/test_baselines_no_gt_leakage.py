import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from src.baselines.feature_stats_consensus import (
    FeatureScaler,
    descriptor_names,
    feature_stats_consensus,
)
from src.baselines.pose_consensus import (
    load_hypothesis_poses,
    pose_consensus,
)
from src.baselines.random_selection import random_select
from src.baselines.registry import BASELINES, build_baselines
from src.data.hypothesis_dataset import SceneDataset, discover_scenes


def _write_scene(
    split_dir: Path,
    scene_id: str,
    gt_pose: dict[str, Any],
) -> Path:
    scene_dir = split_dir / scene_id
    scene_dir.mkdir(parents=True)
    edges = np.asarray(
        [[0, 1, 1, 2, 2, 3, 3, 0], [1, 0, 2, 1, 3, 2, 0, 3]],
        dtype=np.int64,
    )
    hypotheses = {}
    for index in range(1, 6):
        features = np.zeros((4, 8), dtype=np.float32)
        features[:, 0] = [0.0, 1.0, 0.0, 1.0]
        features[:, 1] = np.arange(4, dtype=np.float32) * 0.1 + index * 0.01
        features[:, 2] = [1.0, 2.0, 3.0, 4.0]
        features[:, 3] = 2.0
        features[:, 4] = 2.0
        features[:, 5] = 1.0
        features[:, 7] = 0.5
        np.savez(
            scene_dir / f"h{index}.npz",
            node_features=features,
            edge_index=edges,
        )
        hypotheses[f"h{index}"] = {
            "pose": {
                "position": [float(index - 1) * 0.01, 0.0],
                "rotation": float(index - 1) * 0.01,
            }
        }

    metadata = {"gt_pose": gt_pose, "hypotheses": hypotheses}
    (scene_dir / "metadata.json").write_text(
        json.dumps(metadata),
        encoding="utf-8",
    )
    (scene_dir / "gt.npz").write_bytes(b"must never be loaded")
    return scene_dir


def _scaler() -> FeatureScaler:
    names = descriptor_names(has_edge_attr=False)
    return FeatureScaler(
        mean=torch.zeros(len(names), dtype=torch.float64),
        std=torch.ones(len(names), dtype=torch.float64),
        feature_names=names,
        n_graphs=10,
        descriptor_version="structural_v1",
    )


def _assert_same_result(first: Any, second: Any) -> None:
    assert torch.equal(first.selected, second.selected)
    assert torch.equal(first.tie_mask, second.tie_mask)
    assert torch.allclose(first.scores, second.scores)
    assert torch.allclose(first.distances, second.distances)


def test_poisoned_gt_metadata_does_not_change_pose_or_feature_outputs(
    tmp_path: Path,
) -> None:
    split_dir = tmp_path / "test"
    split_dir.mkdir()
    clean_dir = _write_scene(
        split_dir,
        "clean",
        {"position": [0.0, 0.0], "rotation": 0.0},
    )
    poisoned_dir = _write_scene(
        split_dir,
        "poisoned",
        {
            "position": [1e300, -1e300],
            "rotation": float("nan"),
        },
    )
    records = {record.scene_id: record for record in discover_scenes(split_dir)}
    clean_graphs = SceneDataset([records["clean"]])[0]["hypotheses"]
    poisoned_graphs = SceneDataset([records["poisoned"]])[0]["hypotheses"]

    clean_pose = pose_consensus(load_hypothesis_poses(clean_dir).unsqueeze(0))
    poisoned_pose = pose_consensus(
        load_hypothesis_poses(poisoned_dir).unsqueeze(0)
    )
    clean_features = feature_stats_consensus(
        clean_graphs,
        mode="per_scene",
        metric="euclidean",
    )
    poisoned_features = feature_stats_consensus(
        poisoned_graphs,
        mode="per_scene",
        metric="euclidean",
    )

    _assert_same_result(clean_pose, poisoned_pose)
    _assert_same_result(clean_features, poisoned_features)


def test_selection_functions_never_load_gt_npz(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    split_dir = tmp_path / "test"
    split_dir.mkdir()
    scene_dir = _write_scene(
        split_dir,
        "scene-a",
        {"position": [float("nan"), 1e300], "rotation": -1e300},
    )
    original_load = np.load
    loaded_paths: list[Path] = []

    def reject_gt_load(path: Any, *args: Any, **kwargs: Any) -> Any:
        resolved = Path(path)
        if resolved.name.lower() == "gt.npz":
            raise AssertionError(f"Forbidden GT graph load: {resolved}")
        loaded_paths.append(resolved)
        return original_load(path, *args, **kwargs)

    monkeypatch.setattr(np, "load", reject_gt_load)
    records = discover_scenes(split_dir)
    hypotheses = SceneDataset(records)[0]["hypotheses"]
    poses = load_hypothesis_poses(scene_dir)
    config = {
        "experiment": {"seed": 19},
        "consensus": {"metric": "euclidean", "aggregation": "mean"},
        "baselines": {
            "pose_sigma_t": 1.0,
            "pose_sigma_r": 1.0,
        },
    }
    configured = build_baselines(config, scaler=_scaler())

    direct_results = (
        random_select(1, 5, base_seed=19),
        feature_stats_consensus(
            hypotheses,
            scaler=_scaler(),
            mode="global",
            metric="euclidean",
        ),
        feature_stats_consensus(
            hypotheses,
            mode="per_scene",
            metric="euclidean",
        ),
        pose_consensus(poses.unsqueeze(0)),
    )
    registry_results = (
        configured["random"](hypotheses),
        configured["feature_stats_global"](hypotheses),
        configured["feature_stats_scene"](hypotheses),
        configured["pose_consensus"](poses),
    )

    assert loaded_paths
    assert loaded_paths == records[0].hypothesis_paths
    assert all(torch.isfinite(result.scores).all() for result in (*direct_results, *registry_results))


def test_registry_guard_rejects_ground_truth_path() -> None:
    with pytest.raises(ValueError, match="Ground-truth path"):
        BASELINES["random"](Path("scene") / "gt.npz")

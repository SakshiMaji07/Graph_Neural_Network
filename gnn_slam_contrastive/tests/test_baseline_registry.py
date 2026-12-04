from pathlib import Path

import pytest
import torch

from src.baselines.feature_stats_consensus import (
    FeatureScaler,
    descriptor_names,
)
from src.baselines.registry import BASELINES, build_baselines
from src.data.graph_schema import GraphData


def _hypotheses() -> list[GraphData]:
    hypotheses = []
    for offset in range(3):
        x = torch.zeros((3, 8), dtype=torch.float32)
        x[:, 1] = torch.arange(3, dtype=torch.float32) + offset
        edge_index = torch.tensor([[0, 1], [1, 2]], dtype=torch.long)
        hypotheses.append(GraphData(x=x, edge_index=edge_index))
    return hypotheses


def _scaler() -> FeatureScaler:
    names = descriptor_names(has_edge_attr=False)
    return FeatureScaler(
        mean=torch.zeros(len(names), dtype=torch.float64),
        std=torch.ones(len(names), dtype=torch.float64),
        feature_names=names,
        n_graphs=15,
        descriptor_version="structural_v1",
    )


def test_registry_contains_expected_baselines_and_builds_configured_callables() -> None:
    expected_names = {
        "random",
        "feature_stats_global",
        "feature_stats_scene",
        "pose_consensus",
    }

    assert set(BASELINES) == expected_names
    baselines = build_baselines(
        {
            "experiment": {"seed": 9},
            "consensus": {"metric": "euclidean", "aggregation": "mean"},
            "baselines": {"pose_sigma_t": 1.0, "pose_sigma_r": 1.0},
        },
        scaler=_scaler(),
    )

    assert set(baselines) == expected_names
    graph_hypotheses = _hypotheses()
    assert baselines["feature_stats_global"](graph_hypotheses).scores.shape == (1, 3)
    assert baselines["feature_stats_scene"](graph_hypotheses).scores.shape == (1, 3)

    poses = torch.tensor([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]])
    assert baselines["pose_consensus"](poses).scores.shape == (1, 3)
    assert baselines["random"](poses).scores.shape == (1, 3)


@pytest.mark.parametrize(
    "unsafe_input",
    [
        Path("scene") / "gt.npz",
        {"hypotheses": [], "gt": object()},
        {"nested": [{"gt": None}]},
    ],
)
def test_registry_rejects_ground_truth_inputs(unsafe_input) -> None:
    with pytest.raises(ValueError, match="Ground-truth"):
        BASELINES["random"](unsafe_input)


def test_build_baselines_rejects_gt_key_in_configuration() -> None:
    with pytest.raises(ValueError, match="Ground-truth"):
        build_baselines({"gt": "must not enter baseline config"}, scaler=None)

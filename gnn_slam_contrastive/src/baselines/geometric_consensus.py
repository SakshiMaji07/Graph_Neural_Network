"""Non-learned consensus baselines using graph statistics or hypothesis poses."""

from __future__ import annotations

import math
from typing import Literal

import torch
from torch import Tensor

from src.baselines.pose_consensus import (
    load_hypothesis_poses as _load_hypothesis_poses,
    pose_consensus as _pose_consensus,
)
from src.data.graph_schema import GraphData, validate_graph_data
from src.selection.consensus import (
    ConsensusResult,
    consensus_from_distance,
    pairwise_distances,
)


def graph_descriptor(data: GraphData) -> Tensor:
    """Describe a graph by node-feature statistics and simple size statistics.

    The descriptor concatenates per-feature mean, population standard
    deviation, minimum, and maximum (32 values for the eight-feature schema),
    followed by ``log(N)`` and ``E/N``. ``E`` is the number of stored directed
    edges in the graph's COO representation.
    """
    if not isinstance(data, GraphData):
        raise TypeError(f"data must be GraphData, got {type(data).__name__}.")
    validate_graph_data(data)
    if data.x.size(0) == 0:
        raise ValueError("Cannot describe a graph with no nodes.")

    features = data.x.float()
    node_count = features.size(0)
    edge_count = data.edge_index.size(1)
    statistics = torch.cat(
        (
            features.mean(dim=0),
            features.std(dim=0, unbiased=False),
            features.amin(dim=0),
            features.amax(dim=0),
            features.new_tensor(
                [math.log(node_count), edge_count / node_count]
            ),
        )
    )
    return statistics


def feature_stats_consensus(
    hypotheses: list[GraphData],
    metric: Literal["cosine", "euclidean", "l2_normalized_euclidean"] = "euclidean",
) -> ConsensusResult:
    """Select a medoid using within-scene standardized graph descriptors.

    Descriptors are z-scored independently across the hypotheses in one scene.
    This puts heterogeneous statistics on comparable scales without using
    ground truth or fitting statistics across the dataset; constant descriptor
    dimensions map to zero rather than causing division by zero.
    """
    if not isinstance(hypotheses, list):
        raise TypeError("hypotheses must be a list of GraphData objects.")
    if len(hypotheses) < 3:
        raise ValueError("Consensus requires at least 3 hypotheses per scene.")

    descriptors = torch.stack([graph_descriptor(graph) for graph in hypotheses], dim=0)
    mean = descriptors.mean(dim=0, keepdim=True)
    std = descriptors.std(dim=0, unbiased=False, keepdim=True)
    standardized = torch.where(std > 0, (descriptors - mean) / std, torch.zeros_like(descriptors))
    return consensus_from_distance(
        pairwise_distances(standardized.unsqueeze(0), metric=metric),
        aggregation="mean",
    )


def pose_consensus(
    hypothesis_poses: Tensor,
    sigma_t: float,
    sigma_r: float,
) -> ConsensusResult:
    """Compatibility wrapper for normalized-quadrature pose consensus."""
    if not isinstance(hypothesis_poses, Tensor):
        raise TypeError("hypothesis_poses must be a torch.Tensor with shape [K, 3].")
    if hypothesis_poses.ndim != 2 or hypothesis_poses.size(1) != 3:
        raise ValueError(
            "hypothesis_poses must have shape [K, 3] containing (x, y, theta)."
        )
    if hypothesis_poses.size(0) < 3:
        raise ValueError("Consensus requires at least 3 hypotheses per scene.")
    return _pose_consensus(
        hypothesis_poses.unsqueeze(0),
        combine="normalized_quadrature",
        sigma_t=sigma_t,
        sigma_r=sigma_r,
    )


load_hypothesis_poses = _load_hypothesis_poses


__all__ = [
    "graph_descriptor",
    "feature_stats_consensus",
    "pose_consensus",
    "load_hypothesis_poses",
]
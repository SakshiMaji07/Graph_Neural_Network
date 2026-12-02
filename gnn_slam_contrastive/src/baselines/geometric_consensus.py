"""Non-learned consensus baselines using graph statistics or hypothesis poses."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import torch
from torch import Tensor

from src.data.graph_schema import GraphData, validate_graph_data
from src.selection.consensus import (
    ConsensusResult,
    consensus_scores,
    pairwise_distances,
    select_medoid,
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
    return _consensus_from_distances(
        pairwise_distances(standardized.unsqueeze(0), metric=metric),
    )


def pose_consensus(
    hypothesis_poses: Tensor,
    sigma_t: float,
    sigma_r: float,
) -> ConsensusResult:
    """Select a pose medoid using only the hypotheses' own ``(x, y, theta)``.

    Translation is Euclidean distance in the x-y plane. Angular difference is
    wrapped to ``[-pi, pi]`` before applying the normalized joint distance.
    """
    if not isinstance(hypothesis_poses, Tensor):
        raise TypeError("hypothesis_poses must be a torch.Tensor with shape [K, 3].")
    if hypothesis_poses.ndim != 2 or hypothesis_poses.size(1) != 3:
        raise ValueError(
            "hypothesis_poses must have shape [K, 3] containing (x, y, theta)."
        )
    if hypothesis_poses.size(0) < 3:
        raise ValueError("Consensus requires at least 3 hypotheses per scene.")
    if not hypothesis_poses.is_floating_point():
        raise TypeError("hypothesis_poses must have a floating-point dtype.")
    if not bool(torch.isfinite(hypothesis_poses).all()):
        raise ValueError("hypothesis_poses must contain only finite values.")
    _validate_scale(sigma_t, "sigma_t")
    _validate_scale(sigma_r, "sigma_r")

    poses = hypothesis_poses.float()
    positions = poses[:, :2]
    theta = poses[:, 2]
    translation_distance = torch.cdist(positions.unsqueeze(0), positions.unsqueeze(0), p=2)[0]
    angle_delta = theta[:, None] - theta[None, :]
    wrapped_angle = torch.atan2(torch.sin(angle_delta), torch.cos(angle_delta))
    distances = torch.sqrt(
        (translation_distance / sigma_t).square()
        + (wrapped_angle / sigma_r).square()
    )
    distances.fill_diagonal_(0.0)
    return _consensus_from_distances(distances.unsqueeze(0))


def _validate_scale(scale: float, name: str) -> None:
    if not isinstance(scale, (int, float)) or not math.isfinite(scale) or scale <= 0:
        raise ValueError(f"{name} must be finite and positive, got {scale!r}.")


def _consensus_from_distances(distances: Tensor) -> ConsensusResult:
    scores = consensus_scores(distances, aggregation="mean")
    selected = select_medoid(scores)
    ordered_scores, ranking = torch.sort(scores, dim=1, stable=True)
    margin = ordered_scores[:, 1] - ordered_scores[:, 0]
    tie_mask = (scores == ordered_scores[:, :1]).sum(dim=1) > 1
    return ConsensusResult(
        distances=distances,
        scores=scores,
        selected=selected,
        ranking=ranking,
        margin=margin,
        tie_mask=tie_mask,
    )


def load_hypothesis_poses(scene_dir: Path) -> Tensor:
    """Load only h1-h5 pose entries from a scene's ``metadata.json``.

    The supported layouts match ``similarity_targets_from_metadata``: either a
    mapping with ``h1`` through ``h5`` entries containing a nested ``pose``
    mapping, or a five-element list of pose mappings. Ground-truth keys are not
    inspected or used.
    """
    metadata_path = Path(scene_dir) / "metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Scene metadata file not found: {metadata_path}")
    with metadata_path.open("r", encoding="utf-8") as handle:
        metadata: Any = json.load(handle)
    if not isinstance(metadata, Mapping):
        raise ValueError("Scene metadata must be a JSON object.")

    hypotheses = metadata.get("hypotheses")
    if isinstance(hypotheses, Mapping):
        ordered_hypotheses = [hypotheses.get(f"h{index}") for index in range(1, 6)]
        if any(hypothesis is None for hypothesis in ordered_hypotheses):
            raise ValueError("'hypotheses' must contain h1 through h5.")
        poses: list[Mapping[str, Any]] = []
        for index, hypothesis in enumerate(ordered_hypotheses, start=1):
            if not isinstance(hypothesis, Mapping):
                raise ValueError(f"Hypothesis h{index} metadata must be an object.")
            pose = hypothesis.get("pose")
            if not isinstance(pose, Mapping):
                raise ValueError(f"Hypothesis h{index} metadata must contain a 'pose' object.")
            poses.append(pose)
    elif isinstance(hypotheses, list) and len(hypotheses) == 5:
        if any(not isinstance(pose, Mapping) for pose in hypotheses):
            raise ValueError("Each hypothesis metadata entry must be a pose object.")
        poses = hypotheses
    else:
        raise ValueError("'hypotheses' must be a mapping with h1-h5 or a five-pose list.")

    rows: list[list[float]] = []
    for index, pose in enumerate(poses, start=1):
        if "position" not in pose or "rotation" not in pose:
            raise ValueError(
                f"Hypothesis {index} pose must contain 'position' and 'rotation'."
            )
        position = pose["position"]
        if not isinstance(position, (list, tuple)) or len(position) < 2:
            raise ValueError(
                f"Hypothesis {index} position must contain at least x and y."
            )
        try:
            x, y = float(position[0]), float(position[1])
            theta = float(pose["rotation"])
        except (TypeError, ValueError) as error:
            raise ValueError(f"Hypothesis {index} pose values must be numeric.") from error
        rows.append([x, y, theta])

    result = torch.tensor(rows, dtype=torch.float32)
    if not bool(torch.isfinite(result).all()):
        raise ValueError("Hypothesis poses must contain only finite numeric values.")
    return result


__all__ = [
    "graph_descriptor",
    "feature_stats_consensus",
    "pose_consensus",
    "load_hypothesis_poses",
]
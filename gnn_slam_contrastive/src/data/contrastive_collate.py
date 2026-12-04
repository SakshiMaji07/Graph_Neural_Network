"""PyG batch collation for contrastive views and multi-hypothesis scenes."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor
from torch_geometric.data import Batch

from .graph_schema import GraphData


def _require_graph(item: dict[str, Any], key: str, item_index: int) -> GraphData:
    graph = item.get(key)
    if not isinstance(graph, GraphData):
        raise TypeError(
            f"Item {item_index} field '{key}' must be GraphData, "
            f"got {type(graph).__name__}."
        )
    return graph


def collate_contrastive(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Batch each augmented view separately, preserving corresponding positions.

    The first graphs of ``view1`` and ``view2`` are views of the same sample,
    as are the second graphs, and so on. Separate ``Batch`` objects preserve
    independent PyG batch vectors for each view.
    """
    if not items:
        raise ValueError("collate_contrastive requires at least one item.")

    view1_graphs = [_require_graph(item, "view1", index) for index, item in enumerate(items)]
    view2_graphs = [_require_graph(item, "view2", index) for index, item in enumerate(items)]

    scene_indices: list[int] = []
    hypothesis_indices: list[int] = []
    for index, item in enumerate(items):
        for key, destination in (
            ("scene_idx", scene_indices),
            ("hyp_idx", hypothesis_indices),
        ):
            value = item.get(key)
            if not isinstance(value, int):
                raise TypeError(
                    f"Item {index} field '{key}' must be an integer, "
                    f"got {type(value).__name__}."
                )
            destination.append(value)

    return {
        "view1": Batch.from_data_list(view1_graphs),
        "view2": Batch.from_data_list(view2_graphs),
        "scene_idx": torch.tensor(scene_indices, dtype=torch.long),
        "hyp_idx": torch.tensor(hypothesis_indices, dtype=torch.long),
    }


def collate_scenes(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Batch scene hypotheses in scene-major order and report the graph count."""
    if not items:
        raise ValueError("collate_scenes requires at least one item.")

    first_hypotheses = items[0].get("hypotheses")
    if not isinstance(first_hypotheses, (list, tuple)) or not first_hypotheses:
        raise ValueError("Each item must contain a non-empty hypotheses list.")
    hypothesis_count = len(first_hypotheses)

    flattened_graphs: list[GraphData] = []
    scene_ids: list[str] = []
    for item_index, item in enumerate(items):
        hypotheses = item.get("hypotheses")
        if not isinstance(hypotheses, (list, tuple)):
            raise TypeError(f"Item {item_index} field 'hypotheses' must be a list or tuple.")
        if len(hypotheses) != hypothesis_count:
            raise ValueError(
                f"Inconsistent hypothesis count: item 0 has {hypothesis_count}, "
                f"item {item_index} has {len(hypotheses)}."
            )
        flattened_graphs.extend(
            _require_graph({"hypotheses": graph}, "hypotheses", item_index)
            for graph in hypotheses
        )
        scene_id = item.get("scene_id")
        if not isinstance(scene_id, str):
            raise TypeError(
                f"Item {item_index} field 'scene_id' must be a string, "
                f"got {type(scene_id).__name__}."
            )
        scene_ids.append(scene_id)

    return {
        "hypotheses": Batch.from_data_list(flattened_graphs),
        "num_hypotheses": hypothesis_count,
        "scene_ids": scene_ids,
    }


def reshape_to_scenes(z: Tensor, k: int) -> Tensor:
    """Reshape graph embeddings from ``[B*K, D]`` to ``[B, K, D]``."""
    if z.ndim != 2:
        raise ValueError(
            f"z must have 2 dimensions with shape [B*K, D], "
            f"got tensor with {z.ndim} dimensions."
        )
    if not isinstance(k, int) or k < 1:
        raise ValueError(f"k must be a positive integer, got {k!r}.")
    if z.size(0) == 0:
        raise ValueError("z must contain at least one graph embedding.")
    if z.size(0) % k != 0:
        raise ValueError(
            f"Embedding count {z.size(0)} is not divisible by hypotheses per scene ({k})."
        )
    return z.reshape(z.size(0) // k, k, z.size(1))


__all__ = ["collate_contrastive", "collate_scenes", "reshape_to_scenes"]
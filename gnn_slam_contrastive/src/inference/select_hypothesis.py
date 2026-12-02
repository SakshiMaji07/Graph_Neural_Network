"""Inference utility for selecting a medoid hypothesis from graph embeddings."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal

import torch
from torch_geometric.data import Batch

from src.data.graph_schema import GraphData
from src.models.contrastive_gnn import GraphContrastiveModel
from src.selection.consensus import consensus_select

DistanceMetric = Literal["cosine", "euclidean", "l2_normalized_euclidean"]
Aggregation = Literal["mean", "median"]

__all__ = ["select_hypothesis"]


def _resolve_device(
    model: torch.nn.Module,
    device: torch.device | str | None,
) -> torch.device:
    """Resolve an explicit device or the model's parameter device."""
    if device is not None:
        return torch.device(device)
    for parameter in model.parameters():
        return parameter.device
    for buffer in model.buffers():
        return buffer.device
    return torch.device("cpu")


def _hypothesis_id(graph: GraphData, fallback: int) -> Any:
    """Extract optional hypothesis identity metadata without affecting selection."""
    direct_id = getattr(graph, "hypothesis_id", None)
    if direct_id is not None:
        return direct_id

    metadata = getattr(graph, "graph_metadata", None)
    if isinstance(metadata, Mapping):
        value = metadata.get("hypothesis_id")
        if value is not None:
            return value
    else:
        value = getattr(metadata, "hypothesis_id", None)
        if value is not None:
            return value
    return fallback


def select_hypothesis(
    model: GraphContrastiveModel,
    hypotheses: Sequence[GraphData],
    metric: DistanceMetric = "cosine",
    aggregation: Aggregation = "mean",
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Select the most central hypothesis using pooled graph embeddings.

    Args:
        model: A trained contrastive graph model. Its pooled representation
            before the projection head is used for consensus.
        hypotheses: Candidate hypothesis graphs, with at least three entries.
        metric: Pairwise embedding distance passed to :func:`consensus_select`.
        aggregation: Neighbor-distance aggregation passed to
            :func:`consensus_select`.
        device: Optional inference device. When omitted, the model parameter
            device is used.

    Returns:
        A dictionary containing the selected index and ID, per-hypothesis
        consensus scores, best-first ranking, selection margin, and pairwise
        distance matrix. Consensus scores are lower-is-better.

    Raises:
        TypeError: If the model or any hypothesis has an incompatible type.
        ValueError: If fewer than three hypotheses are supplied.
    """
    if not isinstance(model, GraphContrastiveModel):
        raise TypeError(
            "model must be a GraphContrastiveModel, "
            f"got {type(model).__name__}."
        )
    if hypotheses is None:
        raise ValueError("hypotheses must be provided.")
    if not isinstance(hypotheses, Sequence):
        raise TypeError(
            f"hypotheses must be a sequence, got {type(hypotheses).__name__}."
        )
    hypothesis_list = list(hypotheses)
    if len(hypothesis_list) < 3:
        raise ValueError(
            f"At least 3 hypothesis graphs are required, got {len(hypothesis_list)}."
        )
    for index, graph in enumerate(hypothesis_list):
        if not isinstance(graph, GraphData):
            raise TypeError(
                f"Hypothesis at index {index} must be GraphData, "
                f"got {type(graph).__name__}."
            )

    target_device = _resolve_device(model, device)
    model.to(target_device)
    model.eval()
    graph_batch = Batch.from_data_list(
        [graph.clone() for graph in hypothesis_list]
    ).to(target_device)

    with torch.no_grad():
        embeddings = model.embed_scenes(graph_batch, len(hypothesis_list))
        result = consensus_select(
            embeddings,
            metric=metric,
            aggregation=aggregation,
        )

    selected_index = int(result.selected[0].item())
    return {
        "selected_index": selected_index,
        "selected_hypothesis_id": _hypothesis_id(
            hypothesis_list[selected_index],
            selected_index,
        ),
        "consensus_scores": result.scores[0].detach().cpu().tolist(),
        "ranking": result.ranking[0].detach().cpu().tolist(),
        "margin": float(result.margin[0].detach().cpu().item()),
        "distance_matrix": result.distances[0].detach().cpu().tolist(),
    }

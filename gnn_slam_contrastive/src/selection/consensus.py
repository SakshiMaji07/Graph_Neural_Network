"""Pure tensor utilities for multi-hypothesis consensus selection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor
import torch.nn.functional as F

DistanceMetric = Literal["cosine", "euclidean", "l2_normalized_euclidean"]
Aggregation = Literal["mean", "median"]


@dataclass
class ConsensusResult:
    """Pairwise distances, per-hypothesis centrality, and medoid ranking."""

    distances: Tensor
    scores: Tensor
    selected: Tensor
    ranking: Tensor
    margin: Tensor
    tie_mask: Tensor


def _validate_embeddings(z: Tensor, *, require_three: bool) -> None:
    if not isinstance(z, Tensor):
        raise TypeError(f"z must be a torch.Tensor, got {type(z).__name__}.")
    if z.ndim != 3:
        raise ValueError(f"z must have shape [B, K, D], got {tuple(z.shape)}.")
    if z.size(0) == 0:
        raise ValueError("z must contain at least one scene.")
    if z.size(1) < (3 if require_three else 1):
        minimum = 3 if require_three else 1
        raise ValueError(f"z must contain at least {minimum} hypotheses per scene.")
    if z.size(2) == 0:
        raise ValueError("Embedding dimension D must be positive.")
    if not z.is_floating_point():
        raise TypeError(f"z must have a floating-point dtype, got {z.dtype}.")
    if not bool(torch.isfinite(z).all()):
        raise ValueError("z must contain only finite values.")


def pairwise_distances(z: Tensor, metric: DistanceMetric = "cosine") -> Tensor:
    """Compute symmetric pairwise distances for ``[B, K, D]`` embeddings.

    Cosine distance is ``1 - cosine_similarity``. Euclidean distance uses raw
    embeddings; ``l2_normalized_euclidean`` first L2-normalizes each embedding.
    The returned diagonal is exactly zero for every metric.
    """
    _validate_embeddings(z, require_three=False)
    if metric not in {"cosine", "euclidean", "l2_normalized_euclidean"}:
        raise ValueError(
            "metric must be 'cosine', 'euclidean', or "
            f"'l2_normalized_euclidean', got {metric!r}."
        )

    embeddings = z.float()
    if metric == "cosine":
        normalized = F.normalize(embeddings, p=2, dim=-1)
        distances = 1.0 - torch.matmul(normalized, normalized.transpose(-1, -2))
        distances = distances.clamp(min=0.0, max=2.0)
    else:
        if metric == "l2_normalized_euclidean":
            embeddings = F.normalize(embeddings, p=2, dim=-1)
        distances = torch.cdist(embeddings, embeddings, p=2)

    diagonal = torch.eye(z.size(1), dtype=torch.bool, device=z.device).unsqueeze(0)
    return distances.masked_fill(diagonal, 0.0)


def consensus_scores(
    dist: Tensor,
    aggregation: Aggregation = "mean",
) -> Tensor:
    """Aggregate each hypothesis' distances to all other hypotheses.

    The diagonal is excluded regardless of its contents. Mean aggregation
    divides by ``K - 1``; median aggregation uses PyTorch's median convention
    (the lower middle value when the count is even).
    """
    if not isinstance(dist, Tensor):
        raise TypeError(f"dist must be a torch.Tensor, got {type(dist).__name__}.")
    if dist.ndim != 3 or dist.size(1) != dist.size(2):
        raise ValueError(f"dist must have shape [B, K, K], got {tuple(dist.shape)}.")
    if dist.size(0) == 0:
        raise ValueError("dist must contain at least one scene.")
    if dist.size(1) < 3:
        raise ValueError("Consensus requires at least 3 hypotheses per scene.")
    if not dist.is_floating_point():
        raise TypeError(f"dist must have a floating-point dtype, got {dist.dtype}.")
    if not bool(torch.isfinite(dist).all()):
        raise ValueError("dist must contain only finite values.")
    if aggregation not in {"mean", "median"}:
        raise ValueError(f"aggregation must be 'mean' or 'median', got {aggregation!r}.")

    non_diagonal = ~torch.eye(dist.size(1), dtype=torch.bool, device=dist.device)
    neighbor_distances = dist.masked_select(non_diagonal.unsqueeze(0)).reshape(
        dist.size(0), dist.size(1), dist.size(1) - 1
    )
    if aggregation == "mean":
        return neighbor_distances.mean(dim=-1)
    return torch.quantile(neighbor_distances, 0.5, dim=-1)


def select_medoid(scores: Tensor) -> Tensor:
    """Select the minimum-score hypothesis; ties choose the lowest index."""
    if not isinstance(scores, Tensor):
        raise TypeError(f"scores must be a torch.Tensor, got {type(scores).__name__}.")
    if scores.ndim != 2:
        raise ValueError(f"scores must have shape [B, K], got {tuple(scores.shape)}.")
    if scores.size(0) == 0:
        raise ValueError("scores must contain at least one scene.")
    if scores.size(1) < 3:
        raise ValueError("Consensus requires at least 3 hypotheses per scene.")
    if not scores.is_floating_point():
        raise TypeError(f"scores must have a floating-point dtype, got {scores.dtype}.")
    if not bool(torch.isfinite(scores).all()):
        raise ValueError("scores must contain only finite values.")
    return scores.argmin(dim=1)


def _result_from_scores(scores: Tensor, distances: Tensor) -> ConsensusResult:
    if not isinstance(scores, Tensor):
        raise TypeError(f"scores must be a torch.Tensor, got {type(scores).__name__}.")
    if scores.ndim != 2 or scores.size(0) == 0 or scores.size(1) == 0:
        raise ValueError(f"scores must have non-empty shape [B, K], got {tuple(scores.shape)}.")
    if not scores.is_floating_point():
        raise TypeError(f"scores must have a floating-point dtype, got {scores.dtype}.")
    if not bool(torch.isfinite(scores).all()):
        raise ValueError("scores must contain only finite values.")

    ordered_scores, ranking = torch.sort(scores, dim=1, stable=True)
    selected = ranking[:, 0]
    if scores.size(1) > 1:
        margin = ordered_scores[:, 1] - ordered_scores[:, 0]
    else:
        margin = torch.zeros(scores.size(0), dtype=scores.dtype, device=scores.device)
    tie_mask = (scores == ordered_scores[:, :1]).sum(dim=1) > 1
    return ConsensusResult(
        distances=distances,
        scores=scores,
        selected=selected,
        ranking=ranking,
        margin=margin,
        tie_mask=tie_mask,
    )


def result_from_scores(scores: Tensor) -> ConsensusResult:
    """Build a result by ascending score, resolving ties by the lowest index.

    Since score-only callers have no pairwise metric, ``distances`` stores
    absolute pairwise score differences for diagnostics.
    """
    if not isinstance(scores, Tensor):
        raise TypeError(f"scores must be a torch.Tensor, got {type(scores).__name__}.")
    if scores.ndim != 2 or scores.size(0) == 0 or scores.size(1) == 0:
        raise ValueError(f"scores must have non-empty shape [B, K], got {tuple(scores.shape)}.")
    distances = torch.abs(scores.unsqueeze(2) - scores.unsqueeze(1))
    return _result_from_scores(scores, distances)


def consensus_from_distance(
    dist: Tensor,
    aggregation: Aggregation = "mean",
) -> ConsensusResult:
    """Build a medoid result from precomputed pairwise distances."""
    if not isinstance(dist, Tensor):
        raise TypeError(f"dist must be a torch.Tensor, got {type(dist).__name__}.")
    if dist.ndim != 3 or dist.size(0) == 0 or dist.size(1) != dist.size(2):
        raise ValueError(f"dist must have non-empty shape [B, K, K], got {tuple(dist.shape)}.")
    if not dist.is_floating_point():
        raise TypeError(f"dist must have a floating-point dtype, got {dist.dtype}.")
    if not bool(torch.isfinite(dist).all()):
        raise ValueError("dist must contain only finite values.")
    if bool((dist < 0).any()):
        raise ValueError("dist must contain only non-negative distances.")
    if not torch.allclose(dist, dist.transpose(1, 2), rtol=1e-5, atol=1e-6):
        raise ValueError("dist must be symmetric.")
    diagonal = torch.diagonal(dist, dim1=1, dim2=2)
    if not torch.allclose(diagonal, torch.zeros_like(diagonal), rtol=0.0, atol=1e-6):
        raise ValueError("dist must have a zero diagonal.")

    scores = consensus_scores(dist, aggregation=aggregation)
    ranked = result_from_scores(scores)
    return ConsensusResult(
        distances=dist,
        scores=ranked.scores,
        selected=ranked.selected,
        ranking=ranked.ranking,
        margin=ranked.margin,
        tie_mask=ranked.tie_mask,
    )


# Backward-compatible plural aliases for callers using the earlier API.
consensus_from_distances = consensus_from_distance
consensus_from_scores = result_from_scores


def consensus_select(
    z: Tensor,
    metric: DistanceMetric = "cosine",
    aggregation: Aggregation = "mean",
) -> ConsensusResult:
    """Select the medoid of each scene and return scores and confidence margins.

    Scores are lower for more central hypotheses. For evaluation metrics whose
    convention is higher-is-better, pass ``-result.scores``.
    """
    _validate_embeddings(z, require_three=True)
    distances = pairwise_distances(z, metric=metric)
    return consensus_from_distance(distances, aggregation=aggregation)


__all__ = [
    "ConsensusResult",
    "pairwise_distances",
    "consensus_scores",
    "select_medoid",
    "result_from_scores",
    "consensus_from_distance",
    "consensus_from_distances",
    "consensus_from_scores",
    "consensus_select",
]
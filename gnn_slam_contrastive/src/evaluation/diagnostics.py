"""Embedding-space and selection diagnostics for evaluation.

Functions consuming targets or target-best indices are evaluation-only. Do not
call them from training or validation code with ground-truth-derived data.
"""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any

import numpy as np
import torch
from torch import Tensor
import torch.nn.functional as F


def _embedding_matrix(z: Tensor, name: str = "z") -> Tensor:
    if not isinstance(z, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(z).__name__}.")
    if z.ndim not in (2, 3):
        raise ValueError(f"{name} must have shape [N, D] or [B, K, D], got {tuple(z.shape)}.")
    if any(size == 0 for size in z.shape):
        raise ValueError(f"{name} dimensions must all be non-empty.")
    if not z.is_floating_point():
        raise TypeError(f"{name} must have a floating-point dtype, got {z.dtype}.")
    matrix = z.reshape(-1, z.size(-1)).float()
    if not bool(torch.isfinite(matrix).all()):
        raise ValueError(f"{name} must contain only finite values.")
    return matrix


def collapse_stats(z: Tensor) -> dict[str, float]:
    """Measure per-dimension spread and effective rank of embeddings.

    Leading dimensions are flattened into samples. Effective rank is
    ``exp(entropy(p))`` over the eigenvalue spectrum of the centered feature
    covariance; it is zero when the embeddings have no variance.
    """
    matrix = _embedding_matrix(z)
    centered = matrix - matrix.mean(dim=0, keepdim=True)
    dim_std = matrix.std(dim=0, unbiased=False)
    if matrix.size(0) < 2:
        effective_rank = 0.0
    else:
        singular_values = torch.linalg.svdvals(centered)
        eigenvalues = singular_values.square()
        total_variance = eigenvalues.sum()
        if total_variance.item() <= 0.0:
            effective_rank = 0.0
        else:
            probabilities = eigenvalues / total_variance
            probabilities = probabilities[probabilities > 0]
            effective_rank = float(
                torch.exp(-(probabilities * probabilities.log()).sum()).item()
            )
    return {
        "mean_dim_std": float(dim_std.mean().item()),
        "min_dim_std": float(dim_std.min().item()),
        "effective_rank": effective_rank,
    }


def alignment_uniformity(
    p1: Tensor,
    p2: Tensor,
    t: float = 2.0,
) -> dict[str, float]:
    """Compute Wang–Isola alignment and uniformity for paired view embeddings.

    Alignment is the mean squared distance between L2-normalized positive pairs.
    Uniformity is ``log(mean(exp(-t * squared_distance)))`` over ordered
    non-self pairs from the concatenated, normalized views. Lower alignment
    indicates closer positives; more negative uniformity indicates broader
    representation coverage.
    """
    first = _embedding_matrix(p1, "p1")
    second = _embedding_matrix(p2, "p2")
    if p1.shape != p2.shape:
        raise ValueError(f"p1 and p2 must have the same shape, got {p1.shape} and {p2.shape}.")
    if not isinstance(t, (int, float)) or not np.isfinite(t) or t <= 0:
        raise ValueError(f"t must be finite and positive, got {t!r}.")

    first = F.normalize(first, p=2, dim=-1)
    second = F.normalize(second, p=2, dim=-1)
    alignment = (first - second).square().sum(dim=-1).mean()

    all_embeddings = torch.cat((first, second), dim=0)
    pairwise_squared = torch.cdist(all_embeddings, all_embeddings, p=2).square()
    non_self = ~torch.eye(
        all_embeddings.size(0),
        dtype=torch.bool,
        device=all_embeddings.device,
    )
    uniformity = torch.logsumexp(
        -float(t) * pairwise_squared[non_self], dim=0
    ) - math.log(int(non_self.sum().item()))
    return {
        "alignment": float(alignment.item()),
        "uniformity": float(uniformity.item()),
    }


def scene_dispersion(z: Tensor) -> Tensor:
    """Return each scene's mean raw Euclidean distance between embeddings."""
    if not isinstance(z, Tensor):
        raise TypeError(f"z must be a torch.Tensor, got {type(z).__name__}.")
    if z.ndim != 3:
        raise ValueError(f"z must have shape [B, K, D], got {tuple(z.shape)}.")
    if z.size(0) == 0 or z.size(1) < 2 or z.size(2) == 0:
        raise ValueError("z must contain scenes with at least two non-empty embeddings.")
    if not z.is_floating_point() or not bool(torch.isfinite(z).all()):
        raise ValueError("z must contain finite floating-point embeddings.")
    distances = torch.cdist(z.float(), z.float(), p=2)
    upper_triangle = torch.triu_indices(z.size(1), z.size(1), offset=1, device=z.device)
    return distances[:, upper_triangle[0], upper_triangle[1]].mean(dim=1)


def target_spread(targets: Tensor) -> Tensor:
    """Return max-minus-min target similarity per scene (evaluation only)."""
    if not isinstance(targets, Tensor):
        raise TypeError(f"targets must be a torch.Tensor, got {type(targets).__name__}.")
    if targets.ndim != 2 or targets.size(0) == 0 or targets.size(1) < 2:
        raise ValueError(f"targets must have shape [B, K] with K >= 2, got {tuple(targets.shape)}.")
    if not targets.is_floating_point() or not bool(torch.isfinite(targets).all()):
        raise ValueError("targets must contain finite floating-point values.")
    return targets.max(dim=1).values - targets.min(dim=1).values


def dispersion_vs_spread_corr(z: Tensor, targets: Tensor) -> float:
    """Correlate scene embedding dispersion with target-similarity spread.

    This is evaluation-only because ``targets`` may be derived from ground truth.
    Returns NaN when fewer than two scenes are available or either quantity is
    constant.
    """
    dispersion = scene_dispersion(z).detach().cpu().numpy()
    spread = target_spread(targets).detach().cpu().numpy()
    if dispersion.shape != spread.shape:
        raise ValueError(
            "z and targets must contain the same number of scenes, "
            f"got {dispersion.size} and {spread.size}."
        )
    if dispersion.size < 2 or np.std(dispersion) == 0 or np.std(spread) == 0:
        return float("nan")
    return float(np.corrcoef(dispersion, spread)[0, 1])


def medoid_vs_best_confusion(
    selected: np.ndarray,
    target_best: np.ndarray,
    K: int,
) -> np.ndarray:
    """Return a K-by-K confusion matrix (rows selected, columns target-best).

    ``target_best`` is evaluation-only and should be the GT-derived best
    hypothesis index. Indices are zero-based.
    """
    _validate_k(K)
    selected_indices = _index_array(selected, "selected", K)
    target_indices = _index_array(target_best, "target_best", K)
    if selected_indices.shape != target_indices.shape:
        raise ValueError("selected and target_best must have the same number of entries.")
    confusion = np.zeros((K, K), dtype=np.int64)
    np.add.at(confusion, (selected_indices, target_indices), 1)
    return confusion


def failure_cases(
    scene_ids: Sequence[str],
    selected: np.ndarray,
    target_best: np.ndarray,
    margin: np.ndarray,
) -> list[dict[str, Any]]:
    """List confident-but-wrong selections, ranked by confidence margin.

    Confidence is defined as a margin at or above the 75th percentile of
    margins across the supplied scenes. For consensus scores (lower is better),
    margin is the second-lowest score minus the lowest score. ``target_best``
    is evaluation-only.
    """
    selected_indices = np.asarray(selected)
    target_indices = np.asarray(target_best)
    margins = np.asarray(margin, dtype=np.float64)
    scene_id_list = list(scene_ids)
    if selected_indices.ndim != 1 or target_indices.ndim != 1 or margins.ndim != 1:
        raise ValueError("selected, target_best, and margin must be 1D arrays.")
    count = len(scene_id_list)
    if selected_indices.size != count or target_indices.size != count or margins.size != count:
        raise ValueError("scene_ids, selected, target_best, and margin must have equal lengths.")
    if count == 0:
        return []
    if not np.issubdtype(selected_indices.dtype, np.integer) or not np.issubdtype(
        target_indices.dtype, np.integer
    ):
        raise TypeError("selected and target_best must contain integer indices.")
    if np.any(selected_indices < 0) or np.any(target_indices < 0):
        raise ValueError("selected and target_best indices must be non-negative.")
    if not np.isfinite(margins).all():
        raise ValueError("margin must contain only finite values.")

    confidence_threshold = float(np.quantile(margins, 0.75))
    failures = [
        {
            "scene_id": scene_id_list[index],
            "selected": int(selected_indices[index]),
            "target_best": int(target_indices[index]),
            "margin": float(margins[index]),
        }
        for index in range(count)
        if selected_indices[index] != target_indices[index]
        and margins[index] >= confidence_threshold
    ]
    return sorted(failures, key=lambda failure: failure["margin"], reverse=True)


def _validate_k(K: int) -> None:
    if isinstance(K, bool) or not isinstance(K, (int, np.integer)) or K <= 0:
        raise ValueError(f"K must be a positive integer, got {K!r}.")


def _index_array(values: np.ndarray, name: str, K: int) -> np.ndarray:
    indices = np.asarray(values)
    if indices.ndim != 1:
        raise ValueError(f"{name} must be a 1D array, got shape {indices.shape}.")
    if not np.issubdtype(indices.dtype, np.integer):
        raise TypeError(f"{name} must contain integer hypothesis indices.")
    indices = indices.astype(np.int64, copy=False)
    if np.any(indices < 0) or np.any(indices >= K):
        raise ValueError(f"{name} indices must be in [0, {K}).")
    return indices


__all__ = [
    "collapse_stats",
    "alignment_uniformity",
    "scene_dispersion",
    "target_spread",
    "dispersion_vs_spread_corr",
    "medoid_vs_best_confusion",
    "failure_cases",
]
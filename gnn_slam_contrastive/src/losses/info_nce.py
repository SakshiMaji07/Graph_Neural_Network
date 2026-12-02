"""Symmetric NT-Xent loss with optional same-scene negative exclusion."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
import torch.nn.functional as F


def _contrastive_masks(
    scene_idx: Tensor,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    """Build positive and valid-negative masks for symmetric view embeddings."""
    batch_size = int(scene_idx.numel())
    total_size = 2 * batch_size
    indices = torch.arange(total_size, device=device)
    positive_indices = (indices + batch_size) % total_size

    non_self = ~torch.eye(total_size, dtype=torch.bool, device=device)
    positive_mask = torch.zeros_like(non_self)
    positive_mask[indices, positive_indices] = True
    negative_mask = non_self & ~positive_mask

    scene_ids = scene_idx.to(device=device)
    paired_scene_ids = torch.cat((scene_ids, scene_ids), dim=0)
    same_scene = paired_scene_ids[:, None] == paired_scene_ids[None, :]
    negative_mask &= ~same_scene
    return positive_mask, negative_mask


class InfoNCELoss(nn.Module):
    """Compute symmetric instance-discrimination loss for two graph views.

    Args:
        temperature: Positive scale applied to cosine similarities.
        same_scene_policy: ``"exclude"`` removes other same-scene instances
            from the denominator; ``"negative"`` treats them as ordinary
            negatives.

    For a batch of size ``B``, the two views are concatenated into ``2B``
    anchors. Each anchor's positive is the matching item in the other view.
    Anchors with no valid negatives are omitted from the loss and metrics;
    training fails explicitly if every anchor would be omitted.
    """

    def __init__(
        self,
        temperature: float = 0.2,
        same_scene_policy: str = "exclude",
    ) -> None:
        super().__init__()
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError(f"temperature must be finite and positive, got {temperature}.")
        if same_scene_policy not in {"exclude", "negative"}:
            raise ValueError(
                "same_scene_policy must be either 'exclude' or 'negative', "
                f"got {same_scene_policy!r}."
            )
        self.temperature = float(temperature)
        self.same_scene_policy = same_scene_policy

    def forward(
        self,
        p1: Tensor,
        p2: Tensor,
        scene_idx: Tensor,
    ) -> tuple[Tensor, dict[str, float]]:
        """Return scalar NT-Xent loss and detached summary statistics."""
        if not isinstance(p1, Tensor) or not isinstance(p2, Tensor):
            raise TypeError("p1 and p2 must be torch.Tensor instances.")
        if p1.ndim != 2 or p2.ndim != 2:
            raise ValueError("p1 and p2 must both have shape [B, d].")
        if p1.shape != p2.shape:
            raise ValueError(f"p1 and p2 must have the same shape, got {p1.shape} and {p2.shape}.")
        if p1.size(0) == 0:
            raise ValueError("Contrastive batches must contain at least one pair.")
        if p1.size(1) == 0:
            raise ValueError("Projection dimension d must be positive.")
        if not torch.isfinite(p1).all() or not torch.isfinite(p2).all():
            raise ValueError("p1 and p2 must contain only finite values.")
        if not isinstance(scene_idx, Tensor):
            raise TypeError("scene_idx must be a torch.LongTensor with shape [B].")
        if scene_idx.dtype != torch.long or scene_idx.ndim != 1 or scene_idx.size(0) != p1.size(0):
            raise ValueError("scene_idx must be a torch.LongTensor with shape [B].")

        batch_size = p1.size(0)
        embeddings = torch.cat((p1.float(), p2.float()), dim=0)
        embeddings = F.normalize(embeddings, p=2, dim=1)
        similarities = embeddings @ embeddings.transpose(0, 1)
        logits = similarities / self.temperature

        if self.same_scene_policy == "exclude":
            positive_mask, negative_mask = _contrastive_masks(scene_idx, logits.device)
        else:
            total_size = 2 * batch_size
            indices = torch.arange(total_size, device=logits.device)
            positive_indices = (indices + batch_size) % total_size
            non_self = ~torch.eye(total_size, dtype=torch.bool, device=logits.device)
            positive_mask = torch.zeros_like(non_self)
            positive_mask[indices, positive_indices] = True
            negative_mask = non_self & ~positive_mask

        total_size = 2 * batch_size
        indices = torch.arange(total_size, device=logits.device)
        positive_indices = (indices + batch_size) % total_size

        valid_anchor_mask = negative_mask.any(dim=1)
        if not bool(valid_anchor_mask.any()):
            raise ValueError(
                "InfoNCE has no valid anchors: every anchor has zero valid negatives. "
                "Use a batch containing multiple scenes or same_scene_policy='negative'."
            )

        allowed_mask = positive_mask | negative_mask
        masked_logits = logits.masked_fill(~allowed_mask, float("-inf"))
        row_log_normalizers = torch.logsumexp(masked_logits, dim=1)
        positive_logits = logits[indices, positive_indices]
        per_anchor_loss = row_log_normalizers - positive_logits
        loss = per_anchor_loss[valid_anchor_mask].mean()

        with torch.no_grad():
            positive_similarities = similarities[indices, positive_indices]
            all_negative_mask = negative_mask
            negative_similarities = similarities[all_negative_mask]
            valid_logits = masked_logits[valid_anchor_mask]
            valid_positive_indices = positive_indices[valid_anchor_mask]
            top1_predictions = valid_logits.argmax(dim=1)
            instance_top1_acc = (
                top1_predictions == valid_positive_indices
            ).float().mean()

            stats = {
                "pos_sim_mean": float(positive_similarities.mean().item()),
                "neg_sim_mean": float(negative_similarities.mean().item()),
                "instance_top1_acc": float(instance_top1_acc.item()),
                "num_valid_negatives": float(negative_mask.sum().item()),
            }

        return loss, stats


__all__ = ["InfoNCELoss"]
"""Stochastic graph augmentations for contrastive view generation."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import math
from typing import Generator as ContextGenerator

import torch
from torch_geometric.utils import subgraph

from .graph_schema import GraphData, validate_graph_data


@dataclass
class AugmentationConfig:
    """Controls the stochastic operations used to create contrastive views."""

    node_drop_p: float = 0.1
    edge_drop_p: float = 0.1
    feature_mask_p: float = 0.1
    feature_noise_std: float = 0.02
    noise_columns: list[int] | None = None
    protected_columns: list[int] = field(default_factory=lambda: [0])
    min_nodes: int = 3
    seed: int | None = None

    def __post_init__(self) -> None:
        _validate_probability(self.node_drop_p, "node_drop_p")
        _validate_probability(self.edge_drop_p, "edge_drop_p")
        _validate_probability(self.feature_mask_p, "feature_mask_p")
        if not math.isfinite(self.feature_noise_std) or self.feature_noise_std < 0:
            raise ValueError("feature_noise_std must be finite and non-negative.")
        if self.min_nodes < 1:
            raise ValueError("min_nodes must be at least 1.")
        _validate_columns(self.noise_columns, "noise_columns")
        _validate_columns(self.protected_columns, "protected_columns")


def _validate_probability(probability: float, name: str) -> None:
    if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
        raise ValueError(f"{name} must be finite and in [0, 1].")


def _validate_columns(columns: list[int] | None, name: str) -> None:
    if columns is not None and any(not isinstance(column, int) or column < 0 for column in columns):
        raise ValueError(f"{name} must contain only non-negative integer column indices.")


def _check_columns(columns: list[int], feature_count: int, name: str) -> None:
    if any(column >= feature_count for column in columns):
        raise ValueError(f"{name} contains a column index outside the feature width {feature_count}.")


def node_dropout(
    data: GraphData,
    p: float,
    min_nodes: int = 3,
    gen: torch.Generator | None = None,
) -> GraphData:
    """Drop nodes, retaining at least ``min_nodes`` when the input permits.

    If the Bernoulli sample leaves too few nodes, the deficit is filled by
    uniformly selecting from the nodes that would otherwise be dropped.
    """
    _validate_probability(p, "p")
    if min_nodes < 1:
        raise ValueError("min_nodes must be at least 1.")

    result = data.clone()
    node_count = int(data.x.size(0))
    keep = torch.rand(node_count, device=data.x.device, generator=gen) >= p
    required = min(min_nodes, node_count)
    missing_count = required - int(keep.sum().item())
    if missing_count > 0:
        candidates = torch.nonzero(~keep, as_tuple=False).flatten()
        selected = torch.randperm(candidates.numel(), device=data.x.device, generator=gen)[:missing_count]
        keep[candidates[selected]] = True

    edge_index, _, edge_mask = subgraph(
        keep,
        data.edge_index,
        relabel_nodes=True,
        num_nodes=node_count,
        return_edge_mask=True,
    )
    result.x = data.x[keep]
    result.edge_index = edge_index
    if data.edge_attr is not None:
        result.edge_attr = data.edge_attr[edge_mask]
    validate_graph_data(result)
    return result


def edge_dropout(
    data: GraphData,
    p: float,
    gen: torch.Generator | None = None,
) -> GraphData:
    """Drop undirected edges as pairs, keeping opposite directions together.

    Edges are grouped by their canonical unordered endpoint pair. One Bernoulli
    decision is made per pair, so an input containing both directions remains
    symmetric after augmentation; a one-way input edge remains one-way.
    """
    _validate_probability(p, "p")
    result = data.clone()
    edge_count = int(data.edge_index.size(1))
    if edge_count == 0:
        validate_graph_data(result)
        return result

    source, target = data.edge_index
    pair_ids = torch.minimum(source, target) * int(data.x.size(0)) + torch.maximum(source, target)
    _, inverse = torch.unique(pair_ids, sorted=True, return_inverse=True)
    pair_keep = torch.rand(
        int(inverse.max().item()) + 1,
        device=data.edge_index.device,
        generator=gen,
    ) >= p
    keep = pair_keep[inverse]
    result.edge_index = data.edge_index[:, keep]
    if data.edge_attr is not None:
        result.edge_attr = data.edge_attr[keep]
    validate_graph_data(result)
    return result


def feature_mask(
    data: GraphData,
    p: float,
    protected_columns: list[int] | None = None,
    gen: torch.Generator | None = None,
) -> GraphData:
    """Zero node-feature entries using element-wise Bernoulli masking."""
    _validate_probability(p, "p")
    protected = [] if protected_columns is None else list(protected_columns)
    _validate_columns(protected, "protected_columns")
    _check_columns(protected, int(data.x.size(1)), "protected_columns")

    result = data.clone()
    masked = torch.rand(data.x.shape, device=data.x.device, generator=gen) < p
    if protected:
        masked[:, protected] = False
    result.x[masked] = 0
    validate_graph_data(result)
    return result


def feature_noise(
    data: GraphData,
    std: float,
    columns: list[int] | None = None,
    gen: torch.Generator | None = None,
) -> GraphData:
    """Apply multiplicative Gaussian noise to selected node-feature columns.

    When ``columns`` is omitted, every column except point type (column 0) is
    treated as continuous. Covariance eigenvalues are clamped to non-negative
    values, and the eigenvalue-ratio feature is recomputed from its definition.
    """
    if not math.isfinite(std) or std < 0:
        raise ValueError("std must be finite and non-negative.")
    selected_columns = (
        [column for column in range(data.x.size(1)) if column != 0]
        if columns is None
        else list(columns)
    )
    _validate_columns(selected_columns, "columns")
    _check_columns(selected_columns, int(data.x.size(1)), "columns")

    result = data.clone()
    if selected_columns and std > 0:
        column_indices = torch.tensor(selected_columns, device=data.x.device, dtype=torch.long)
        noise = torch.randn(
            (data.x.size(0), len(selected_columns)),
            device=data.x.device,
            dtype=data.x.dtype,
            generator=gen,
        )
        result.x[:, column_indices] = data.x[:, column_indices] * (1 + std * noise)

    if result.x.size(1) >= 8:
        result.x[:, 4:7].clamp_(min=0)
        # Column 7 must stay consistent with generate_synthetic_data.py's lambda_2 / lambda_1 definition.
        lambda_1 = result.x[:, 4]
        result.x[:, 7] = torch.where(
            lambda_1 > 0,
            result.x[:, 5] / lambda_1.clamp_min(torch.finfo(result.x.dtype).tiny),
            torch.zeros_like(lambda_1),
        )
    validate_graph_data(result)
    return result


class GraphAugmenter:
    """Create independently randomized augmented views of a graph."""

    def __init__(self, cfg: AugmentationConfig) -> None:
        self.cfg = cfg
        self._seed = cfg.seed
        self._generators: dict[str, torch.Generator] = {}

    def _generator_for(self, data: GraphData) -> torch.Generator | None:
        if self._seed is None:
            return None
        device = data.x.device
        key = str(device)
        if key not in self._generators:
            self._generators[key] = torch.Generator(device=device).manual_seed(self._seed)
        return self._generators[key]

    def __call__(self, data: GraphData) -> GraphData:
        """Return one augmented graph view, applying operations in fixed order."""
        gen = self._generator_for(data)
        result = node_dropout(data, self.cfg.node_drop_p, self.cfg.min_nodes, gen)
        result = edge_dropout(result, self.cfg.edge_drop_p, gen)
        result = feature_mask(result, self.cfg.feature_mask_p, self.cfg.protected_columns, gen)

        noise_columns = self.cfg.noise_columns
        if noise_columns is None:
            noise_columns = [
                column
                for column in range(result.x.size(1))
                if column not in self.cfg.protected_columns
            ]
        else:
            noise_columns = [
                column for column in noise_columns if column not in self.cfg.protected_columns
            ]
        result = feature_noise(result, self.cfg.feature_noise_std, noise_columns, gen)
        return result

    def make_views(self, data: GraphData) -> tuple[GraphData, GraphData]:
        """Return two views generated from independent draws of the RNG stream."""
        return self(data), self(data)

    @contextmanager
    def deterministic(self, seed: int) -> ContextGenerator[None, None, None]:
        """Temporarily use a repeatable RNG stream, restoring state on exit."""
        previous_seed = self._seed
        previous_generators = self._generators
        self._seed = seed
        self._generators = {}
        try:
            yield
        finally:
            self._seed = previous_seed
            self._generators = previous_generators


__all__ = [
    "AugmentationConfig",
    "GraphAugmenter",
    "node_dropout",
    "edge_dropout",
    "feature_mask",
    "feature_noise",
]
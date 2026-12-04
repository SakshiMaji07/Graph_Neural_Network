"""Structural graph descriptors and feature-statistics medoid selection."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Literal
import warnings

import torch
from torch import Tensor

from src.data.graph_schema import GraphData, validate_graph_data
from src.selection.consensus import ConsensusResult, consensus_select

DESCRIPTOR_VERSION = "structural_v1"
_NODE_FEATURE_NAMES = (
    "point_type",
    "bearing",
    "nearest_neighbour_distance",
    "neighbour_count",
    "covariance_eigenvalue_1",
    "covariance_eigenvalue_2",
    "covariance_eigenvalue_3",
    "eigenvalue_ratio",
)


def descriptor_names(has_edge_attr: bool) -> list[str]:
    """Return descriptor names in the same order as :func:`graph_descriptor`.

    The synthetic-data generator currently writes only ``node_features`` and
    ``edge_index``. The graph schema permits optional edge attributes but does
    not define their column semantics, so column zero is named generically and
    is not asserted to be an edge length.
    """
    names: list[str] = []
    for statistic in ("mean", "std", "min", "max"):
        names.extend(f"{statistic}_{feature}" for feature in _NODE_FEATURE_NAMES)
    names.extend(
        (
            "log_node_count",
            "log_directed_edge_count_plus_one",
            "mean_degree",
            "degree_std",
            "density",
            "connected_components",
        )
    )
    if has_edge_attr:
        names.extend(("edge_attr_0_mean", "edge_attr_0_std"))
    return names


def _connected_component_count(edge_index: Tensor, node_count: int) -> int:
    """Count weak components with union-find, including isolated nodes."""
    if node_count == 0:
        return 0
    parent = list(range(node_count))
    rank = [0] * node_count

    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for source, target in edge_index.detach().cpu().t().tolist():
        root_source = find(int(source))
        root_target = find(int(target))
        if root_source == root_target:
            continue
        if rank[root_source] < rank[root_target]:
            parent[root_source] = root_target
        elif rank[root_source] > rank[root_target]:
            parent[root_target] = root_source
        else:
            parent[root_target] = root_source
            rank[root_source] += 1
    return len({find(node) for node in range(node_count)})


def graph_descriptor(data: GraphData) -> Tensor:
    """Return float64 node and structural statistics for one graph.

    The 8 node features each contribute mean, population standard deviation,
    minimum, and maximum. Structural values follow: ``log(N)`` (defined as
    zero for an empty graph), ``log(E+1)``, mean out-degree, population
    out-degree standard deviation, directed density ``E/(N(N-1))``, and weak
    connected-component count. Component counting treats each directed edge
    as an undirected connection and includes isolated nodes.

    Optional ``edge_attr[:, 0]`` contributes generic mean/std statistics. The
    generator does not currently emit edge attributes, and the schema does not
    guarantee that column zero means edge length; these values must only be
    interpreted as lengths when the producing dataset documents that meaning.
    Average clustering is omitted because computing it robustly would require
    building per-node neighbor sets and is not needed for this descriptor.
    """
    if not isinstance(data, GraphData):
        raise TypeError(f"data must be GraphData, got {type(data).__name__}.")
    if data.x is None or data.edge_index is None:
        raise ValueError("Graph data must contain x and edge_index tensors.")
    if data.x.ndim != 2 or data.x.size(1) < len(_NODE_FEATURE_NAMES):
        raise ValueError(
            "Graph node features must have shape [N, 8] or wider, "
            f"got {tuple(data.x.shape)}."
        )
    if data.edge_index.ndim != 2 or data.edge_index.size(0) != 2:
        raise ValueError(
            "Graph edge_index must have shape [2, E], "
            f"got {tuple(data.edge_index.shape)}."
        )

    node_count = int(data.x.size(0))
    edge_count = int(data.edge_index.size(1))
    if node_count:
        validate_graph_data(data)
    elif edge_count:
        raise ValueError("An empty graph cannot contain edges.")

    features = data.x[:, : len(_NODE_FEATURE_NAMES)].to(dtype=torch.float64)
    if node_count:
        node_statistics = torch.cat(
            (
                features.mean(dim=0),
                features.std(dim=0, unbiased=False),
                features.amin(dim=0),
                features.amax(dim=0),
            )
        )
    else:
        node_statistics = torch.zeros(
            4 * len(_NODE_FEATURE_NAMES),
            dtype=torch.float64,
            device=data.x.device,
        )

    if node_count:
        degrees = torch.bincount(
            data.edge_index[0].to(device=data.x.device),
            minlength=node_count,
        ).to(dtype=torch.float64)
        mean_degree = degrees.mean()
        degree_std = degrees.std(unbiased=False)
    else:
        mean_degree = torch.zeros((), dtype=torch.float64, device=data.x.device)
        degree_std = torch.zeros((), dtype=torch.float64, device=data.x.device)
    density = (
        float(edge_count) / (node_count * (node_count - 1))
        if node_count > 1
        else 0.0
    )
    structural = torch.tensor(
        [
            math.log(node_count) if node_count > 0 else 0.0,
            math.log(edge_count + 1),
            mean_degree.item(),
            degree_std.item(),
            density,
            _connected_component_count(data.edge_index, node_count),
        ],
        dtype=torch.float64,
        device=data.x.device,
    )
    # Clustering is omitted: sparse COO input has no neighbor index, and
    # constructing per-node neighbor sets is not cheap enough for this baseline.
    parts = [node_statistics, structural]

    if data.edge_attr is not None:
        if data.edge_attr.ndim != 2 or data.edge_attr.size(0) != edge_count:
            raise ValueError("edge_attr must have shape [E, D] matching edge_index.")
        if data.edge_attr.size(1) < 1:
            raise ValueError("edge_attr must contain at least one feature column.")
        if edge_count:
            edge_values = data.edge_attr[:, 0].to(dtype=torch.float64)
            edge_statistics = torch.stack(
                (
                    edge_values.mean(),
                    edge_values.std(unbiased=False),
                )
            )
        else:
            edge_statistics = torch.zeros(
                2,
                dtype=torch.float64,
                device=data.x.device,
            )
        parts.append(edge_statistics)

    result = torch.cat(parts)
    if not bool(torch.isfinite(result).all()):
        raise ValueError("Graph descriptor contains non-finite values.")
    return result


@dataclass
class FeatureScaler:
    """Training-fitted standardizer for structural graph descriptors."""

    mean: Tensor
    std: Tensor
    feature_names: list[str]
    n_graphs: int
    descriptor_version: str

    def __post_init__(self) -> None:
        """Validate scaler dimensions and guarantee a safe minimum scale."""
        self.mean = torch.as_tensor(self.mean, dtype=torch.float64).detach().cpu()
        self.std = torch.as_tensor(self.std, dtype=torch.float64).detach().cpu()
        if self.mean.ndim != 1 or self.std.shape != self.mean.shape:
            raise ValueError("FeatureScaler mean and std must be matching 1D tensors.")
        if len(self.feature_names) != self.mean.numel():
            raise ValueError("feature_names length must match scaler dimensions.")
        if self.n_graphs < 1:
            raise ValueError("n_graphs must be positive.")
        if not bool(torch.isfinite(self.mean).all()) or not bool(torch.isfinite(self.std).all()):
            raise ValueError("FeatureScaler mean and std must be finite.")
        if bool((self.std < 0).any()):
            raise ValueError("FeatureScaler std values cannot be negative.")
        self.std = self.std.clamp_min(1e-8)

    def transform(self, desc: Tensor) -> Tensor:
        """Standardize descriptors with arbitrary leading dimensions."""
        if not isinstance(desc, Tensor) or not desc.is_floating_point():
            raise TypeError("desc must be a floating-point torch.Tensor.")
        if desc.ndim < 1 or desc.size(-1) != self.mean.numel():
            raise ValueError(
                f"Descriptor last dimension must be {self.mean.numel()}, "
                f"got {tuple(desc.shape)}."
            )
        if not bool(torch.isfinite(desc).all()):
            raise ValueError("desc must contain only finite values.")
        mean = self.mean.to(device=desc.device, dtype=desc.dtype)
        std = self.std.to(device=desc.device, dtype=desc.dtype).clamp_min(1e-8)
        return (desc - mean) / std

    def to_json(self, path: str | Path) -> None:
        """Serialize scaler metadata and tensors to a JSON file."""
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "feature_names": self.feature_names,
            "n_graphs": self.n_graphs,
            "descriptor_version": self.descriptor_version,
        }
        with output_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, allow_nan=False)

    @classmethod
    def from_json(cls, path: str | Path) -> FeatureScaler:
        """Load a scaler serialized by :meth:`to_json`."""
        input_path = Path(path)
        with input_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if not isinstance(payload, dict):
            raise ValueError("Feature scaler JSON must contain an object.")
        try:
            return cls(
                mean=torch.tensor(payload["mean"], dtype=torch.float64),
                std=torch.tensor(payload["std"], dtype=torch.float64),
                feature_names=list(payload["feature_names"]),
                n_graphs=int(payload["n_graphs"]),
                descriptor_version=str(payload["descriptor_version"]),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Invalid feature scaler file: {input_path}") from error


def fit_scaler(train_hypothesis_graphs: Iterable[GraphData]) -> FeatureScaler:
    """Fit descriptor mean/std using only the supplied training hypotheses."""
    descriptors: list[Tensor] = []
    names: list[str] | None = None
    for graph in train_hypothesis_graphs:
        descriptor = graph_descriptor(graph).detach().cpu()
        graph_names = descriptor_names(graph.edge_attr is not None)
        if names is None:
            names = graph_names
        elif names != graph_names:
            raise ValueError(
                "Training graphs have inconsistent edge_attr presence and descriptor schemas."
            )
        descriptors.append(descriptor)
    if not descriptors or names is None:
        raise ValueError("Cannot fit FeatureScaler without training hypothesis graphs.")

    matrix = torch.stack(descriptors, dim=0).to(torch.float64)
    mean = matrix.mean(dim=0)
    raw_std = matrix.std(dim=0, unbiased=False)
    constant_mask = raw_std == 0
    constant_names = [
        name for name, constant in zip(names, constant_mask.tolist()) if constant
    ]
    if constant_names:
        warnings.warn(
            "Constant training descriptor feature(s) use std=1: "
            + ", ".join(constant_names),
            RuntimeWarning,
            stacklevel=2,
        )
    std = torch.where(constant_mask, torch.ones_like(raw_std), raw_std.clamp_min(1e-8))
    return FeatureScaler(
        mean=mean,
        std=std,
        feature_names=names,
        n_graphs=len(descriptors),
        descriptor_version=DESCRIPTOR_VERSION,
    )


def feature_stats_consensus(
    hypotheses: Sequence[GraphData] | Tensor,
    scaler: FeatureScaler | None = None,
    mode: Literal["global", "per_scene"] = "global",
    metric: Literal["euclidean", "cosine"] = "euclidean",
    aggregation: Literal["mean", "median"] = "mean",
) -> ConsensusResult:
    """Select feature-statistics medoids from one graph sequence or a descriptor batch.

    A tensor input must be precomputed descriptors with shape ``[B, K, d]``.
    Global scaling uses statistics fitted on training hypotheses. Per-scene
    scaling is an ablation: global scaling down-weights features that vary a
    lot between scenes, while per-scene scaling inflates features that barely
    differ between hypotheses.
    """
    if mode not in {"global", "per_scene"}:
        raise ValueError(f"mode must be 'global' or 'per_scene', got {mode!r}.")
    if metric not in {"euclidean", "cosine"}:
        raise ValueError(f"metric must be 'euclidean' or 'cosine', got {metric!r}.")
    if aggregation not in {"mean", "median"}:
        raise ValueError(
            f"aggregation must be 'mean' or 'median', got {aggregation!r}."
        )

    if isinstance(hypotheses, Tensor):
        descriptors = hypotheses
        if descriptors.ndim != 3:
            raise ValueError(
                "Tensor hypotheses must contain descriptors with shape [B, K, d]."
            )
        if not descriptors.is_floating_point():
            raise TypeError("Descriptor tensor must have a floating-point dtype.")
        if descriptors.size(0) == 0 or descriptors.size(1) < 3 or descriptors.size(2) == 0:
            raise ValueError("Descriptor tensor requires B>0, K>=3, and d>0.")
        if not bool(torch.isfinite(descriptors).all()):
            raise ValueError("Descriptor tensor must contain only finite values.")
    else:
        if isinstance(hypotheses, (str, bytes)) or not isinstance(hypotheses, Sequence):
            raise TypeError("hypotheses must be a GraphData sequence or descriptor tensor.")
        if len(hypotheses) < 3:
            raise ValueError("Consensus requires at least 3 hypotheses per scene.")
        if not all(isinstance(graph, GraphData) for graph in hypotheses):
            raise TypeError("Every hypothesis must be GraphData.")
        graph_names = [
            descriptor_names(graph.edge_attr is not None)
            for graph in hypotheses
        ]
        if any(names != graph_names[0] for names in graph_names[1:]):
            raise ValueError(
                "Hypotheses have inconsistent edge_attr presence and descriptor schemas."
            )
        if mode == "global" and scaler is not None and graph_names[0] != scaler.feature_names:
            raise ValueError(
                "Scaler feature_names do not match the hypothesis descriptor schema."
            )
        descriptors = torch.stack([graph_descriptor(graph) for graph in hypotheses])
        descriptors = descriptors.unsqueeze(0)

    if mode == "global":
        if scaler is None:
            raise ValueError("mode='global' requires a scaler fitted on training hypotheses.")
        if scaler.descriptor_version != DESCRIPTOR_VERSION:
            raise ValueError(
                f"Scaler descriptor version {scaler.descriptor_version!r} "
                f"does not match {DESCRIPTOR_VERSION!r}."
            )
        if scaler.mean.numel() != descriptors.size(-1):
            raise ValueError(
                "Scaler dimension does not match descriptors: "
                f"{scaler.mean.numel()} != {descriptors.size(-1)}."
            )
        standardized = scaler.transform(descriptors)
    else:
        mean = descriptors.mean(dim=1, keepdim=True)
        std = descriptors.std(dim=1, unbiased=False, keepdim=True)
        safe_std = torch.where(std > 0, std, torch.ones_like(std))
        standardized = (descriptors - mean) / safe_std

    return consensus_select(
        standardized,
        metric=metric,
        aggregation=aggregation,
    )


__all__ = [
    "FeatureScaler",
    "descriptor_names",
    "graph_descriptor",
    "fit_scaler",
    "feature_stats_consensus",
]

import json
import math
from pathlib import Path

import pytest
import torch

from src.baselines.feature_stats_consensus import (
    DESCRIPTOR_VERSION,
    FeatureScaler,
    descriptor_names,
    feature_stats_consensus,
    fit_scaler,
    graph_descriptor,
)
from src.data.graph_schema import GraphData


def graph(
    offset: float,
    edges: list[tuple[int, int]] | None = None,
    edge_attr: torch.Tensor | None = None,
) -> GraphData:
    x = torch.zeros((4, 8), dtype=torch.float32)
    x[:, 0] = torch.tensor([0.0, 1.0, 0.0, 1.0])
    x[:, 1] = torch.arange(4, dtype=torch.float32) + offset
    x[:, 2] = torch.tensor([1.0, 2.0, 3.0, 4.0])
    x[:, 4] = 2.0
    x[:, 5] = 1.0
    x[:, 7] = 0.5
    edge_pairs = (
        [(0, 1), (1, 0), (1, 2), (2, 1)]
        if edges is None
        else edges
    )
    edge_index = (
        torch.tensor(edge_pairs, dtype=torch.long).t().contiguous()
        if edge_pairs
        else torch.empty((2, 0), dtype=torch.long)
    )
    return GraphData(x=x, edge_index=edge_index, edge_attr=edge_attr)


def test_descriptor_includes_structural_features_and_component_count() -> None:
    sample = graph(
        0.0,
        edges=[(0, 1), (1, 0), (2, 3)],
    )

    descriptor = graph_descriptor(sample)
    names = descriptor_names(has_edge_attr=False)
    values = dict(zip(names, descriptor.tolist()))

    assert descriptor.dtype == torch.float64
    assert descriptor.shape == (38,)
    assert len(names) == descriptor.numel()
    assert values["log_node_count"] == pytest.approx(math.log(4))
    assert values["log_directed_edge_count_plus_one"] == pytest.approx(math.log(4))
    assert values["mean_degree"] == pytest.approx(0.75)
    assert values["density"] == pytest.approx(3 / 12)
    assert values["connected_components"] == 2


def test_empty_graph_descriptor_is_finite_and_counts_zero_components() -> None:
    sample = graph(0.0, edges=[])
    sample.x = torch.empty((0, 8), dtype=torch.float32)

    descriptor = graph_descriptor(sample)

    assert descriptor.shape == (38,)
    assert torch.isfinite(descriptor).all()
    assert descriptor[32].item() == 0.0
    assert descriptor[33].item() == 0.0
    assert descriptor[37].item() == 0.0


def test_optional_edge_attributes_add_generic_column_zero_moments() -> None:
    attributes = torch.tensor([[2.0, 0.0, 0.0], [4.0, 1.0, 0.0]])
    sample = graph(0.0, edges=[(0, 1), (1, 0)], edge_attr=attributes)

    descriptor = graph_descriptor(sample)

    assert descriptor.shape == (40,)
    assert descriptor_names(True)[-2:] == ["edge_attr_0_mean", "edge_attr_0_std"]
    assert descriptor[-2].item() == pytest.approx(3.0)
    assert descriptor[-1].item() == pytest.approx(1.0)


def test_fit_scaler_uses_train_descriptors_and_serializes(tmp_path: Path) -> None:
    train_graphs = [graph(0.0), graph(1.0), graph(2.0)]

    with pytest.warns(RuntimeWarning, match="Constant training descriptor"):
        scaler = fit_scaler(iter(train_graphs))

    descriptions = torch.stack([graph_descriptor(item) for item in train_graphs])
    assert scaler.n_graphs == 3
    assert scaler.descriptor_version == DESCRIPTOR_VERSION
    assert torch.allclose(scaler.mean, descriptions.mean(dim=0))
    assert scaler.std[0].item() == 1.0
    transformed = scaler.transform(descriptions)
    assert torch.allclose(transformed.mean(dim=0), torch.zeros(38, dtype=torch.float64), atol=1e-10)

    output = tmp_path / "nested" / "scaler.json"
    scaler.to_json(output)
    restored = FeatureScaler.from_json(output)
    assert restored.n_graphs == scaler.n_graphs
    assert restored.feature_names == scaler.feature_names
    assert torch.equal(restored.mean, scaler.mean)
    assert torch.equal(restored.std, scaler.std)
    assert json.loads(output.read_text(encoding="utf-8"))["descriptor_version"] == DESCRIPTOR_VERSION


def test_global_scaling_requires_fitted_scaler_and_per_scene_is_an_ablation() -> None:
    hypotheses = [graph(float(index)) for index in range(5)]
    with pytest.raises(ValueError, match="requires a scaler"):
        feature_stats_consensus(hypotheses, mode="global")

    with pytest.warns(RuntimeWarning):
        scaler = fit_scaler([graph(0.0), graph(1.0)])
    result = feature_stats_consensus(
        hypotheses,
        scaler=scaler,
        mode="global",
        metric="euclidean",
    )
    ablation = feature_stats_consensus(
        hypotheses,
        mode="per_scene",
        metric="euclidean",
    )

    assert result.distances.shape == ablation.distances.shape == (1, 5, 5)
    assert result.scores.shape == (1, 5)
    assert result.selected.shape == (1,)


def test_batch_descriptors_match_single_scene_calls() -> None:
    with pytest.warns(RuntimeWarning):
        scaler = fit_scaler([graph(0.0), graph(1.0), graph(2.0)])
    descriptor_batch = torch.stack(
        [
            torch.stack([graph_descriptor(graph(float(i + j))) for j in range(5)])
            for i in range(2)
        ]
    )

    batch_result = feature_stats_consensus(
        descriptor_batch,
        scaler=scaler,
        mode="global",
        metric="cosine",
    )
    per_scene_results = [
        feature_stats_consensus(
            [graph(float(i + j)) for j in range(5)],
            scaler=scaler,
            mode="global",
            metric="cosine",
        )
        for i in range(2)
    ]

    assert batch_result.distances.shape == (2, 5, 5)
    assert batch_result.scores.shape == (2, 5)
    assert torch.allclose(
        batch_result.scores,
        torch.cat([result.scores for result in per_scene_results]),
    )

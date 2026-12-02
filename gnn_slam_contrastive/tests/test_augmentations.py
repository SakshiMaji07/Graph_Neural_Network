import torch

from src.data.augmentations import (
    AugmentationConfig,
    GraphAugmenter,
    edge_dropout,
    feature_mask,
    feature_noise,
    node_dropout,
)
from src.data.graph_schema import GraphData, validate_graph_data


def make_graph() -> GraphData:
    x = torch.tensor(
        [
            [float(i % 2), 0.1 * i, 1.0, 2.0, 4.0, 2.0, 1.0, 0.5]
            for i in range(5)
        ],
        dtype=torch.float32,
    )
    edge_index = torch.tensor(
        [[0, 1, 1, 2, 2, 3, 3, 4], [1, 0, 2, 1, 3, 2, 4, 3]],
        dtype=torch.long,
    )
    edge_attr = torch.arange(24, dtype=torch.float32).reshape(8, 3)
    return GraphData(x=x, edge_index=edge_index, edge_attr=edge_attr)


def test_node_dropout_respects_minimum_and_keeps_edge_attributes_aligned() -> None:
    graph = make_graph()
    original_x = graph.x.clone()
    original_edges = graph.edge_index.clone()
    original_edge_attr = graph.edge_attr.clone()

    view = node_dropout(graph, p=1.0, min_nodes=3, gen=torch.Generator().manual_seed(7))

    assert view.x.size(0) == 3
    assert view.edge_attr is not None
    assert view.edge_attr.size(0) == view.edge_index.size(1)
    assert view.edge_index.numel() == 0 or int(view.edge_index.max()) < 3
    validate_graph_data(view)
    assert torch.equal(graph.x, original_x)
    assert torch.equal(graph.edge_index, original_edges)
    assert torch.equal(graph.edge_attr, original_edge_attr)


def test_edge_dropout_keeps_reverse_edges_together() -> None:
    graph = make_graph()
    original_edges = graph.edge_index.clone()
    original_edge_attr = graph.edge_attr.clone()

    view = edge_dropout(graph, p=0.5, gen=torch.Generator().manual_seed(11))

    edges = {tuple(edge) for edge in view.edge_index.t().tolist()}
    assert all((target, source) in edges for source, target in edges)
    assert view.edge_attr is not None
    assert view.edge_attr.size(0) == view.edge_index.size(1)
    validate_graph_data(view)
    assert torch.equal(graph.edge_index, original_edges)
    assert torch.equal(graph.edge_attr, original_edge_attr)


def test_feature_mask_preserves_protected_columns_and_input() -> None:
    graph = make_graph()
    original_x = graph.x.clone()

    view = feature_mask(graph, p=1.0, protected_columns=[0], gen=torch.Generator().manual_seed(13))

    assert torch.equal(view.x[:, 0], graph.x[:, 0])
    assert torch.count_nonzero(view.x[:, 1:]) == 0
    validate_graph_data(view)
    assert torch.equal(graph.x, original_x)


def test_feature_noise_clamps_eigenvalues_and_recomputes_ratio() -> None:
    graph = make_graph()
    original_x = graph.x.clone()
    original_edges = graph.edge_index.clone()
    original_edge_attr = graph.edge_attr.clone()

    view = feature_noise(
        graph,
        std=2.0,
        columns=[4, 5, 6],
        gen=torch.Generator().manual_seed(17),
    )

    assert torch.equal(view.x[:, 0], graph.x[:, 0])
    assert torch.all(view.x[:, 4:7] >= 0)
    validate_graph_data(view)
    expected_ratio = torch.where(
        view.x[:, 4] > 0,
        view.x[:, 5] / view.x[:, 4].clamp_min(torch.finfo(view.x.dtype).tiny),
        torch.zeros_like(view.x[:, 4]),
    )
    assert torch.allclose(view.x[:, 7], expected_ratio)
    assert torch.equal(graph.x, original_x)
    assert torch.equal(graph.edge_index, original_edges)
    assert torch.equal(graph.edge_attr, original_edge_attr)


def test_graph_augmenter_deterministic_context_replays_views() -> None:
    graph = make_graph()
    original_x = graph.x.clone()
    original_edges = graph.edge_index.clone()
    original_edge_attr = graph.edge_attr.clone()
    augmenter = GraphAugmenter(
        AugmentationConfig(node_drop_p=0.3, edge_drop_p=0.4, feature_mask_p=0.2)
    )

    with augmenter.deterministic(23):
        first_pair = augmenter.make_views(graph)
    with augmenter.deterministic(23):
        second_pair = augmenter.make_views(graph)

    for first, second in zip(first_pair, second_pair):
        assert torch.equal(first.x, second.x)
        assert torch.equal(first.edge_index, second.edge_index)
        assert torch.equal(first.edge_attr, second.edge_attr)
        validate_graph_data(first)
        validate_graph_data(second)
    assert torch.equal(graph.x, original_x)
    assert torch.equal(graph.edge_index, original_edges)
    assert torch.equal(graph.edge_attr, original_edge_attr)
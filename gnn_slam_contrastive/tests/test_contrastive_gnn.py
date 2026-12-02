from typing import Any

import pytest
import torch
from torch_geometric.data import Batch

from src.data.graph_schema import GraphData
from src.models.contrastive_gnn import GraphContrastiveModel
from src.models.gnn_encoder import GraphEncoder
from src.models.graph_pooling import GraphPooling
from src.models.projection_head import ProjectionHead


def model_config(pooling: str = "mean") -> dict[str, Any]:
    return {
        "model": {
            "gnn": {
                "input_dim": 8,
                "hidden_dim": 12,
                "embedding_dim": 6,
                "num_layers": 2,
                "conv_type": "sage",
            },
            "pooling": {"type": pooling},
            "projection": {
                "hidden_dim": 10,
                "out_dim": 4,
                "num_layers": 2,
            },
        }
    }


def graph(node_count: int, offset: float = 0.0) -> GraphData:
    x = torch.randn(node_count, 8)
    x[:, 0] = offset
    sources = torch.arange(node_count - 1, dtype=torch.long)
    edge_index = torch.stack((sources, sources + 1), dim=0)
    return GraphData(x=x, edge_index=edge_index)


def test_model_has_one_encoder_pooling_and_projection_head() -> None:
    model = GraphContrastiveModel(model_config())

    assert sum(isinstance(module, GraphEncoder) for module in model.modules()) == 1
    assert sum(isinstance(module, GraphPooling) for module in model.modules()) == 1
    assert sum(isinstance(module, ProjectionHead) for module in model.modules()) == 1


@pytest.mark.parametrize(("pooling", "expected_dim"), [("mean", 6), ("mean_max", 12)])
def test_embed_and_project_use_pooled_and_projection_dimensions(
    pooling: str,
    expected_dim: int,
) -> None:
    model = GraphContrastiveModel(model_config(pooling))
    batch = Batch.from_data_list([graph(3), graph(5)])

    pooled = model.embed(batch)
    projected = model.project(pooled)

    assert model.embedding_dim == expected_dim
    assert pooled.shape == (2, expected_dim)
    assert projected.shape == (2, 4)


def test_forward_returns_pooled_and_projected_embeddings_for_both_views() -> None:
    model = GraphContrastiveModel(model_config())
    view1 = Batch.from_data_list([graph(3), graph(4)])
    view2 = Batch.from_data_list([graph(4), graph(6)])

    output = model(view1, view2)

    assert set(output) == {"z1", "z2", "p1", "p2"}
    assert output["z1"].shape == output["z2"].shape == (2, 6)
    assert output["p1"].shape == output["p2"].shape == (2, 4)


def test_embed_scenes_returns_pooled_scene_major_embeddings() -> None:
    model = GraphContrastiveModel(model_config("mean_max"))
    batch = Batch.from_data_list([graph(3), graph(5), graph(4), graph(6)])
    model.eval()

    with torch.no_grad():
        scene_embeddings = model.embed_scenes(batch, K=2)

    assert scene_embeddings.shape == (2, 2, 12)
    assert not scene_embeddings.requires_grad


def test_projection_input_dimension_must_match_pooling_output() -> None:
    config = model_config("mean_max")
    config["model"]["projection"]["in_dim"] = 6

    with pytest.raises(ValueError, match="match pooled embedding dimension"):
        GraphContrastiveModel(config)


def test_embed_scenes_rejects_non_batch_and_invalid_hypothesis_count() -> None:
    model = GraphContrastiveModel(model_config())

    with pytest.raises(TypeError, match="PyG Batch"):
        model.embed_scenes(graph(3), K=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="positive integer"):
        model.embed_scenes(Batch.from_data_list([graph(3)]), K=0)

import pytest
import torch

from src.data.graph_schema import GraphData, GraphMetadata
from src.inference.select_hypothesis import select_hypothesis
from src.models.contrastive_gnn import GraphContrastiveModel


def _model() -> GraphContrastiveModel:
    return GraphContrastiveModel(
        {
            "model": {
                "gnn": {
                    "input_dim": 8,
                    "hidden_dim": 4,
                    "embedding_dim": 4,
                    "num_layers": 1,
                    "conv_type": "sage",
                },
                "pooling": {"type": "mean"},
                "projection": {"hidden_dim": 4, "out_dim": 2},
            }
        }
    )


def _graph(hypothesis_id: str) -> GraphData:
    return GraphData(
        x=torch.ones((3, 8), dtype=torch.float32),
        edge_index=torch.tensor([[0, 1], [1, 2]], dtype=torch.long),
        graph_metadata=GraphMetadata(
            graph_id=hypothesis_id,
            hypothesis_id=hypothesis_id,
        ),
    )


def test_select_hypothesis_batches_all_candidates_and_returns_consensus(monkeypatch) -> None:
    model = _model()
    embedding = torch.tensor(
        [[[1.0, 0.0], [1.0, 0.1], [0.0, 1.0], [-1.0, 0.0]]]
    )

    def fake_embed_scenes(batch, count):
        assert batch.num_graphs == 4
        assert count == 4
        return embedding

    monkeypatch.setattr(model, "embed_scenes", fake_embed_scenes)

    result = select_hypothesis(
        model,
        [_graph(f"h{index}") for index in range(1, 5)],
        metric="euclidean",
        aggregation="mean",
        device="cpu",
    )

    assert result["selected_index"] == 1
    assert result["selected_hypothesis_id"] == "h2"
    assert result["ranking"][0] == 1
    assert len(result["consensus_scores"]) == 4
    assert len(result["distance_matrix"]) == 4
    assert all(len(row) == 4 for row in result["distance_matrix"])
    assert result["margin"] >= 0.0


def test_select_hypothesis_accepts_variable_k_and_defaults_id_to_index(monkeypatch) -> None:
    model = _model()
    embedding = torch.tensor([[[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]]])

    def fake_embed_scenes(batch, count):
        assert batch.num_graphs == count == 3
        return embedding

    monkeypatch.setattr(model, "embed_scenes", fake_embed_scenes)
    result = select_hypothesis(model, [_graph(str(i)) for i in range(3)])

    assert result["selected_index"] == 1
    assert result["selected_hypothesis_id"] == "1"


def test_select_hypothesis_requires_at_least_three_graphs() -> None:
    with pytest.raises(ValueError, match="At least 3"):
        select_hypothesis(_model(), [_graph("a"), _graph("b")])


def test_select_hypothesis_rejects_non_graph_inputs() -> None:
    with pytest.raises(TypeError, match="must be GraphData"):
        select_hypothesis(_model(), [_graph("a"), _graph("b"), object()])

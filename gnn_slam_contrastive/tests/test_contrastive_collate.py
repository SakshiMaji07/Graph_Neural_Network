import pytest
import torch

from src.data.contrastive_collate import (
    collate_contrastive,
    collate_scenes,
    reshape_to_scenes,
)
from src.data.graph_schema import GraphData


def graph(offset: float = 0.0, node_count: int = 2) -> GraphData:
    x = torch.zeros((node_count, 8), dtype=torch.float32)
    x[:, 0] = offset
    edge_index = torch.tensor(
        [[index for index in range(node_count - 1)], [index + 1 for index in range(node_count - 1)]],
        dtype=torch.long,
    )
    return GraphData(x=x, edge_index=edge_index)


def test_collate_contrastive_keeps_views_separate_and_aligned() -> None:
    items = [
        {
            "view1": graph(1.0),
            "view2": graph(2.0),
            "scene_idx": 0,
            "hyp_idx": 3,
        },
        {
            "view1": graph(3.0),
            "view2": graph(4.0),
            "scene_idx": 1,
            "hyp_idx": 0,
        },
    ]

    batch = collate_contrastive(items)

    assert isinstance(batch["view1"], type(batch["view2"]))
    assert batch["view1"] is not batch["view2"]
    assert batch["view1"].num_graphs == batch["view2"].num_graphs == 2
    assert torch.equal(batch["view1"].batch, torch.tensor([0, 0, 1, 1]))
    assert torch.equal(batch["view2"].batch, torch.tensor([0, 0, 1, 1]))
    assert torch.equal(batch["scene_idx"], torch.tensor([0, 1], dtype=torch.long))
    assert torch.equal(batch["hyp_idx"], torch.tensor([3, 0], dtype=torch.long))
    assert torch.equal(batch["view1"].x[:, 0], torch.tensor([1.0, 1.0, 3.0, 3.0]))
    assert torch.equal(batch["view2"].x[:, 0], torch.tensor([2.0, 2.0, 4.0, 4.0]))


def test_collate_contrastive_rejects_empty_or_invalid_items() -> None:
    with pytest.raises(ValueError, match="at least one"):
        collate_contrastive([])
    with pytest.raises(TypeError, match="view1"):
        collate_contrastive(
            [{"view1": object(), "view2": graph(), "scene_idx": 0, "hyp_idx": 0}]
        )


def test_collate_scenes_uses_scene_major_order_and_reports_count() -> None:
    items = [
        {"scene_id": "scene-a", "hypotheses": [graph(float(i)) for i in range(5)]},
        {"scene_id": "scene-b", "hypotheses": [graph(float(i + 5)) for i in range(5)]},
    ]

    batch = collate_scenes(items)

    assert batch["hypotheses"].num_graphs == 10
    assert batch["num_hypotheses"] == 5
    assert batch["scene_ids"] == ["scene-a", "scene-b"]
    assert torch.equal(
        batch["hypotheses"].x[:, 0],
        torch.tensor([value for value in range(10) for _ in range(2)], dtype=torch.float32),
    )
    assert torch.equal(batch["hypotheses"].batch, torch.repeat_interleave(torch.arange(10), 2))


def test_collate_scenes_rejects_inconsistent_hypothesis_counts() -> None:
    items = [
        {"scene_id": "scene-a", "hypotheses": [graph() for _ in range(5)]},
        {"scene_id": "scene-b", "hypotheses": [graph() for _ in range(4)]},
    ]

    with pytest.raises(ValueError, match="Inconsistent hypothesis count"):
        collate_scenes(items)


def test_reshape_to_scenes_preserves_scene_major_order() -> None:
    embeddings = torch.arange(30, dtype=torch.float32).reshape(10, 3)

    scenes = reshape_to_scenes(embeddings, 5)

    assert scenes.shape == (2, 5, 3)
    assert torch.equal(scenes[0], embeddings[:5])
    assert torch.equal(scenes[1], embeddings[5:])


@pytest.mark.parametrize(
    ("embeddings", "count", "message"),
    [
        (torch.zeros(2, 3, 4), 4, "2 dimensions"),
        (torch.zeros(5, 3), 0, "positive integer"),
        (torch.zeros(5, 3), 2, "not divisible"),
        (torch.zeros(0, 3), 1, "at least one"),
    ],
)
def test_reshape_to_scenes_rejects_invalid_shapes(
    embeddings: torch.Tensor,
    count: int,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        reshape_to_scenes(embeddings, count)

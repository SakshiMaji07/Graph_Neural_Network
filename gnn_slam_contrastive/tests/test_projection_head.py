import pytest
import torch
from torch import nn

from src.models.projection_head import ProjectionHead


def test_projection_head_returns_requested_shape_without_l2_normalizing() -> None:
    head = ProjectionHead(in_dim=12, hidden_dim=16, out_dim=5, num_layers=2)
    representations = torch.full((4, 12), 2.0)

    projected = head(representations)

    assert projected.shape == (4, 5)
    assert not torch.allclose(projected.norm(dim=1), torch.ones(4))


def test_projection_head_supports_direct_single_layer_projection() -> None:
    head = ProjectionHead(in_dim=8, out_dim=3, num_layers=1)

    projected = head(torch.ones(2, 8))

    assert projected.shape == (2, 3)
    assert len(head.network) == 1
    assert isinstance(head.network[0], nn.Linear)


def test_projection_head_builds_batchnorm_on_hidden_layers_only() -> None:
    head = ProjectionHead(
        in_dim=8,
        hidden_dim=10,
        out_dim=4,
        num_layers=3,
        use_batchnorm=True,
    )

    assert sum(isinstance(layer, nn.BatchNorm1d) for layer in head.modules()) == 2
    assert isinstance(head.network[-1], nn.Linear)
    assert head(torch.randn(6, 8)).shape == (6, 4)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"in_dim": 0}, "in_dim must be positive"),
        ({"hidden_dim": 0}, "hidden_dim must be positive"),
        ({"out_dim": 0}, "out_dim must be positive"),
        ({"num_layers": 0}, "num_layers must be at least 1"),
        ({"activation": "unknown"}, "Unsupported activation"),
    ],
)
def test_projection_head_rejects_invalid_configuration(
    kwargs: dict[str, object],
    message: str,
) -> None:
    config = {"in_dim": 8}
    config.update(kwargs)
    with pytest.raises(ValueError, match=message):
        ProjectionHead(**config)


@pytest.mark.parametrize(
    ("representations", "message"),
    [
        (torch.randn(3, 4, 5), "shape \\[B, in_dim\\]"),
        (torch.randn(3, 7), "input width 8"),
        (torch.empty(0, 8), "at least one"),
    ],
)
def test_projection_head_rejects_invalid_inputs(
    representations: torch.Tensor,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        ProjectionHead(in_dim=8)(representations)

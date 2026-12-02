"""MLP projection head used to train contrastive graph representations."""

from __future__ import annotations

from typing import Callable

from torch import Tensor, nn


class ProjectionHead(nn.Module):
    """Project pooled graph representations into the contrastive space.

    The output is intentionally not L2-normalized; the contrastive loss owns
    normalization. The input to this module should be the pooled representation,
    while consensus should use that pooled representation directly and discard
    this projection head.

    Args:
        in_dim: Width of the pooled graph representation.
        hidden_dim: Width of each hidden layer.
        out_dim: Width of the projected contrastive representation.
        num_layers: Number of linear layers. A value of one gives a direct
            ``in_dim`` to ``out_dim`` projection.
        activation: Hidden-layer activation. Supported values are ``relu``,
            ``elu``, ``gelu``, ``leaky_relu``, ``tanh``, and ``silu``.
        use_batchnorm: Whether to apply batch normalization after each hidden
            linear layer and before its activation.
    """

    _ACTIVATIONS: dict[str, Callable[[], nn.Module]] = {
        "relu": nn.ReLU,
        "elu": nn.ELU,
        "gelu": nn.GELU,
        "leaky_relu": nn.LeakyReLU,
        "tanh": nn.Tanh,
        "silu": nn.SiLU,
    }

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 128,
        out_dim: int = 64,
        num_layers: int = 2,
        activation: str = "relu",
        use_batchnorm: bool = False,
    ) -> None:
        super().__init__()

        if in_dim <= 0:
            raise ValueError(f"in_dim must be positive, got {in_dim}.")
        if hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be positive, got {hidden_dim}.")
        if out_dim <= 0:
            raise ValueError(f"out_dim must be positive, got {out_dim}.")
        if num_layers < 1:
            raise ValueError(f"num_layers must be at least 1, got {num_layers}.")

        activation_name = activation.lower()
        if activation_name not in self._ACTIVATIONS:
            raise ValueError(
                f"Unsupported activation '{activation}'. "
                f"Supported: {sorted(self._ACTIVATIONS)}."
            )

        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim
        self.num_layers = num_layers
        self.activation_name = activation_name
        self.use_batchnorm = use_batchnorm

        layers: list[nn.Module] = []
        if num_layers == 1:
            layers.append(nn.Linear(in_dim, out_dim))
        else:
            layer_dims = [in_dim] + [hidden_dim] * (num_layers - 1) + [out_dim]
            for layer_index in range(num_layers):
                layers.append(nn.Linear(layer_dims[layer_index], layer_dims[layer_index + 1]))
                if layer_index < num_layers - 1:
                    if use_batchnorm:
                        layers.append(nn.BatchNorm1d(layer_dims[layer_index + 1]))
                    layers.append(self._ACTIVATIONS[activation_name]())

        self.network = nn.Sequential(*layers)

    def forward(self, z: Tensor) -> Tensor:
        """Return unnormalized projected embeddings with shape ``[B, out_dim]``."""
        if z.ndim != 2:
            raise ValueError(f"Expected z to have shape [B, in_dim], got {tuple(z.shape)}.")
        if z.size(1) != self.in_dim:
            raise ValueError(f"Expected input width {self.in_dim}, got {z.size(1)}.")
        if z.size(0) == 0:
            raise ValueError("z must contain at least one graph representation.")
        return self.network(z)


__all__ = ["ProjectionHead"]
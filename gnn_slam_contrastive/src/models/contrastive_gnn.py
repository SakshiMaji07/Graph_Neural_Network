"""Graph encoder, pooling, and projection model for contrastive learning."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from torch import Tensor, nn
from torch_geometric.data import Batch, Data

from src.data.contrastive_collate import reshape_to_scenes

from .gnn_encoder import GraphEncoder
from .graph_pooling import GraphPooling
from .projection_head import ProjectionHead


def _section(config: Mapping[str, Any], key: str) -> dict[str, Any]:
    value = config.get(key, {})
    if not isinstance(value, Mapping):
        raise TypeError(f"cfg['model']['{key}'] must be a mapping.")
    return dict(value)


class GraphContrastiveModel(nn.Module):
    """Encode and pool graphs, with a projection head used only for training.

    The pooled representation returned by :meth:`embed` is the graph embedding
    for downstream consensus. :meth:`project` maps it to the contrastive space;
    consensus should not use that projected output.

    Configuration is read from ``cfg["model"]["gnn"]``,
    ``cfg["model"]["pooling"]``, and ``cfg["model"]["projection"]``.
    """

    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__()
        model_config = cfg.get("model")
        if not isinstance(model_config, Mapping):
            raise TypeError("cfg['model'] must be a mapping.")

        gnn_config = _section(model_config, "gnn")
        pooling_value = model_config.get("pooling", {})
        if isinstance(pooling_value, str):
            pooling_config = {"type": pooling_value}
        elif isinstance(pooling_value, Mapping):
            pooling_config = dict(pooling_value)
        else:
            raise TypeError("cfg['model']['pooling'] must be a string or mapping.")
        projection_config = _section(model_config, "projection")

        self.encoder = GraphEncoder(
            input_dim=int(gnn_config.get("input_dim", 8)),
            hidden_dim=int(gnn_config.get("hidden_dim", 64)),
            embedding_dim=int(gnn_config.get("embedding_dim", 64)),
            num_layers=int(gnn_config.get("num_layers", 2)),
            dropout=float(gnn_config.get("dropout", 0.0)),
            activation=str(gnn_config.get("activation", "relu")),
            conv_type=str(
                gnn_config.get("conv_type", gnn_config.get("type", "sage"))
            ),
        )
        pooling_name = pooling_config.get("type", pooling_config.get("pooling", "mean"))
        if not isinstance(pooling_name, str):
            raise TypeError("cfg['model']['pooling']['type'] must be a string.")
        self.pooling = GraphPooling(pooling=pooling_name)

        self._embedding_dim = self.encoder.embedding_dim * (
            2 if pooling_name == "mean_max" else 1
        )
        configured_projection_input = projection_config.get("in_dim")
        if configured_projection_input is not None and int(configured_projection_input) != self._embedding_dim:
            raise ValueError(
                "Projection input dimension must match pooled embedding dimension: "
                f"expected {self._embedding_dim}, got {configured_projection_input}."
            )
        self.projection = ProjectionHead(
            in_dim=self._embedding_dim,
            hidden_dim=int(projection_config.get("hidden_dim", 128)),
            out_dim=int(projection_config.get("out_dim", 64)),
            num_layers=int(projection_config.get("num_layers", 2)),
            activation=str(projection_config.get("activation", "relu")),
            use_batchnorm=bool(projection_config.get("use_batchnorm", False)),
        )

    @property
    def embedding_dim(self) -> int:
        """Width of the pooled representation used for consensus."""
        return self._embedding_dim

    def embed(self, graph: Data | Batch) -> Tensor:
        """Encode nodes and pool them into one representation per graph."""
        if not isinstance(graph, Data):
            raise TypeError(f"graph must be a PyG Data or Batch, got {type(graph).__name__}.")
        node_embeddings = self.encoder(graph)
        batch_vector = getattr(graph, "batch", None)
        return self.pooling(node_embeddings, batch_vector)

    def project(self, z: Tensor) -> Tensor:
        """Map pooled graph embeddings into the contrastive projection space."""
        return self.projection(z)

    def forward(self, view1: Data | Batch, view2: Data | Batch) -> dict[str, Tensor]:
        """Return pooled and projected embeddings for two contrastive views."""
        z1 = self.embed(view1)
        z2 = self.embed(view2)
        return {
            "z1": z1,
            "z2": z2,
            "p1": self.project(z1),
            "p2": self.project(z2),
        }

    def embed_scenes(self, batch: Batch, K: int) -> Tensor:
        """Embed scene-major flattened hypotheses and return ``[B, K, D_pool]``.

        Callers must put the model in evaluation mode and disable gradient
        tracking before invoking this method.
        """
        if not isinstance(batch, Batch):
            raise TypeError(f"batch must be a PyG Batch, got {type(batch).__name__}.")
        if not isinstance(K, int) or K < 1:
            raise ValueError(f"K must be a positive integer, got {K!r}.")
        z = self.embed(batch)
        return reshape_to_scenes(z, K)


__all__ = ["GraphContrastiveModel"]
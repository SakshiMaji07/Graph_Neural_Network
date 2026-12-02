"""GT-isolated datasets for contrastive training and hypothesis evaluation.

Scene discovery and both dataset classes operate only on the five hypothesis
archives in each scene. They do not construct, inspect, or load paths to ground
truth graphs or pose metadata.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from torch.utils.data import Dataset

from .augmentations import GraphAugmenter
from .graph_loader import GraphLoader
from .graph_schema import GraphData

_HYPOTHESIS_COUNT = 5
_MAX_SEED = (1 << 63) - 1


@dataclass(frozen=True)
class SceneRecord:
    """Paths for one scene's five hypothesis graphs; deliberately no GT paths."""

    scene_id: str
    split: str
    scene_dir: Path
    hypothesis_paths: list[Path]


def discover_scenes(split_dir: Path) -> list[SceneRecord]:
    """Find sorted scene directories and verify each has h1.npz through h5.npz.

    Only child directories and those five expected hypothesis paths are
    inspected. Other files in a scene directory are ignored.

    Raises:
        FileNotFoundError: If ``split_dir`` or any expected hypothesis archive is
            missing.
        NotADirectoryError: If ``split_dir`` is not a directory.
    """
    split_dir = Path(split_dir)
    if not split_dir.exists():
        raise FileNotFoundError(f"Split directory not found: {split_dir}")
    if not split_dir.is_dir():
        raise NotADirectoryError(f"Expected split directory, got: {split_dir}")

    records: list[SceneRecord] = []
    for scene_dir in sorted(
        (path for path in split_dir.iterdir() if path.is_dir()),
        key=lambda path: path.name,
    ):
        hypothesis_paths = [
            scene_dir / f"h{index}.npz" for index in range(1, _HYPOTHESIS_COUNT + 1)
        ]
        missing_paths = [path for path in hypothesis_paths if not path.is_file()]
        if missing_paths:
            missing = ", ".join(path.name for path in missing_paths)
            raise FileNotFoundError(
                f"Scene '{scene_dir.name}' is missing required hypothesis archive(s): {missing}"
            )
        records.append(
            SceneRecord(
                scene_id=scene_dir.name,
                split=split_dir.name,
                scene_dir=scene_dir,
                hypothesis_paths=hypothesis_paths,
            )
        )
    return records


def assert_no_scene_overlap(a: list[SceneRecord], b: list[SceneRecord]) -> None:
    """Raise when two record collections contain the same scene identifier."""
    scene_ids_a = {record.scene_id for record in a}
    scene_ids_b = {record.scene_id for record in b}
    overlap = sorted(scene_ids_a & scene_ids_b)
    if overlap:
        raise ValueError(f"Scene overlap detected: {', '.join(overlap)}")


class ContrastiveHypothesisDataset(Dataset[dict[str, Any]]):
    """Return two augmented views for each scene-hypothesis graph.

    The flattened index order is record-major and then hypothesis-major:
    a scene's five hypotheses occupy five consecutive indices.
    """

    def __init__(
        self,
        records: list[SceneRecord],
        augmenter: GraphAugmenter,
        cache: bool = True,
        val_seed: int | None = None,
    ) -> None:
        self.records = list(records)
        self.augmenter = augmenter
        self.cache = cache
        self.val_seed = val_seed
        self._loader = GraphLoader(normalize=False)
        self._graph_cache: dict[Path, GraphData] = {}

    def __len__(self) -> int:
        return len(self.records) * _HYPOTHESIS_COUNT

    def _normalize_index(self, index: int) -> int:
        if not isinstance(index, int):
            raise TypeError(f"Dataset index must be an integer, got {type(index).__name__}.")
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(f"Dataset index out of range: {index}")
        return index

    def _load_graph(self, path: Path) -> GraphData:
        if self.cache and path in self._graph_cache:
            return self._graph_cache[path]
        graph = self._loader.load(path)
        if self.cache:
            self._graph_cache[path] = graph
        return graph

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Load one hypothesis and return two independently augmented views."""
        index = self._normalize_index(index)
        scene_idx, hyp_idx = divmod(index, _HYPOTHESIS_COUNT)
        path = self.records[scene_idx].hypothesis_paths[hyp_idx]
        graph = self._load_graph(path)

        if self.val_seed is None:
            view1, view2 = self.augmenter.make_views(graph)
        else:
            seed = (self.val_seed + index * 1_000_003) % _MAX_SEED
            with self.augmenter.deterministic(seed):
                view1, view2 = self.augmenter.make_views(graph)

        return {
            "view1": view1,
            "view2": view2,
            "scene_idx": scene_idx,
            "hyp_idx": hyp_idx,
        }


class SceneDataset(Dataset[dict[str, Any]]):
    """Load all five hypothesis graphs for one scene without targets or GT."""

    def __init__(self, records: list[SceneRecord]) -> None:
        self.records = list(records)
        self._loader = GraphLoader(normalize=False)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Return a scene identifier, five hypothesis graphs, and their indices."""
        if not isinstance(index, int):
            raise TypeError(f"Dataset index must be an integer, got {type(index).__name__}.")
        if index < 0:
            index += len(self.records)
        if index < 0 or index >= len(self.records):
            raise IndexError(f"Dataset index out of range: {index}")

        record = self.records[index]
        hypotheses = [self._loader.load(path) for path in record.hypothesis_paths]
        return {
            "scene_id": record.scene_id,
            "hypotheses": hypotheses,
            "hyp_ids": list(range(_HYPOTHESIS_COUNT)),
        }


__all__ = [
    "SceneRecord",
    "discover_scenes",
    "assert_no_scene_overlap",
    "ContrastiveHypothesisDataset",
    "SceneDataset",
]
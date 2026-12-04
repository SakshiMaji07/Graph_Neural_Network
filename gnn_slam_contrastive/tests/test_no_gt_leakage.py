import builtins
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from src.data.augmentations import AugmentationConfig, GraphAugmenter
from src.data.graph_schema import GraphData
from src.data.graph_loader import GraphLoader
from src.data.hypothesis_dataset import (
    ContrastiveHypothesisDataset,
    SceneDataset,
    SceneRecord,
    assert_no_scene_overlap,
    discover_scenes,
)
from src.losses.info_nce import InfoNCELoss
from src.models.contrastive_gnn import GraphContrastiveModel
from src.training.train import _build_data_loaders
from src.training.trainer import Trainer


def _graph() -> GraphData:
    return GraphData(
        x=torch.tensor(
            [
                [0.0, 0.1, 1.0, 2.0, 4.0, 2.0, 1.0, 0.5],
                [1.0, 0.2, 1.0, 2.0, 4.0, 2.0, 1.0, 0.5],
                [0.0, 0.3, 1.0, 2.0, 4.0, 2.0, 1.0, 0.5],
            ],
            dtype=torch.float32,
        ),
        edge_index=torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]], dtype=torch.long),
    )


def _scene(split_dir: Path, scene_id: str) -> SceneRecord:
    scene_dir = split_dir / scene_id
    scene_dir.mkdir(parents=True)
    for index in range(1, 6):
        (scene_dir / f"h{index}.npz").touch()
    return discover_scenes(split_dir)[-1]


def test_discover_scenes_ignores_gt_and_sidecar_metadata(tmp_path: Path) -> None:
    split_dir = tmp_path / "train"
    split_dir.mkdir()
    scene_dir = split_dir / "scene-a"
    scene_dir.mkdir()
    for index in range(1, 6):
        (scene_dir / f"h{index}.npz").touch()
    (scene_dir / "gt.npz").write_text("not a graph archive", encoding="utf-8")
    (scene_dir / "metadata.json").write_text("{invalid json", encoding="utf-8")

    [record] = discover_scenes(split_dir)

    assert record.scene_id == "scene-a"
    assert record.split == "train"
    assert record.hypothesis_paths == [
        scene_dir / f"h{index}.npz" for index in range(1, 6)
    ]
    assert "gt_path" not in record.__dataclass_fields__
    assert "metadata_path" not in record.__dataclass_fields__


def test_discovery_requires_all_five_hypotheses(tmp_path: Path) -> None:
    split_dir = tmp_path / "validation"
    scene_dir = split_dir / "scene-a"
    scene_dir.mkdir(parents=True)
    for index in range(1, 5):
        (scene_dir / f"h{index}.npz").touch()

    with pytest.raises(FileNotFoundError, match="h5.npz"):
        discover_scenes(split_dir)


def test_datasets_load_only_hypothesis_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    split_dir = tmp_path / "test"
    record = _scene(split_dir, "scene-a")
    (record.scene_dir / "gt.npz").write_text("must not be loaded", encoding="utf-8")
    (record.scene_dir / "metadata.json").write_text("must not be loaded", encoding="utf-8")
    loaded_paths: list[Path] = []

    def fake_load(loader: GraphLoader, path: str | Path) -> GraphData:
        del loader
        loaded_paths.append(Path(path))
        return _graph()

    monkeypatch.setattr(GraphLoader, "load", fake_load)
    augmenter = GraphAugmenter(
        AugmentationConfig(
            node_drop_p=0,
            edge_drop_p=0,
            feature_mask_p=0,
            feature_noise_std=0,
        )
    )
    contrastive = ContrastiveHypothesisDataset([record], augmenter, cache=False, val_seed=41)
    scene_dataset = SceneDataset([record])

    contrastive_item = contrastive[0]
    scene_item = scene_dataset[0]

    assert set(contrastive_item) == {"view1", "view2", "scene_idx", "hyp_idx"}
    assert contrastive_item["scene_idx"] == 0
    assert contrastive_item["hyp_idx"] == 0
    assert set(scene_item) == {"scene_id", "hypotheses", "hyp_ids"}
    assert len(scene_item["hypotheses"]) == 5
    assert scene_item["hyp_ids"] == [0, 1, 2, 3, 4]
    assert all(path in record.hypothesis_paths for path in loaded_paths)
    assert all(path.name not in {"gt.npz", "metadata.json"} for path in loaded_paths)


def test_validation_views_are_repeatable_for_each_dataset_index(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    split_dir = tmp_path / "validation"
    record = _scene(split_dir, "scene-a")

    def fake_load(loader: GraphLoader, path: str | Path) -> GraphData:
        del loader, path
        return _graph()

    monkeypatch.setattr(GraphLoader, "load", fake_load)
    augmenter = GraphAugmenter(AugmentationConfig(node_drop_p=0.4, seed=3))
    dataset = ContrastiveHypothesisDataset([record], augmenter, val_seed=101)

    first = dataset[2]
    second = dataset[2]

    assert torch.equal(first["view1"].x, second["view1"].x)
    assert torch.equal(first["view2"].x, second["view2"].x)
    assert torch.equal(first["view1"].edge_index, second["view1"].edge_index)
    assert torch.equal(first["view2"].edge_index, second["view2"].edge_index)


def test_assert_no_scene_overlap_uses_scene_ids(tmp_path: Path) -> None:
    train_record = SceneRecord("scene-1", "train", tmp_path / "train" / "scene-1", [])
    validation_record = SceneRecord("scene-1", "validation", tmp_path / "validation" / "scene-1", [])

    with pytest.raises(ValueError, match="scene-1"):
        assert_no_scene_overlap([train_record], [validation_record])


def _write_scene_archives(split_dir: Path, scene_count: int, prefix: str,) -> None:
    for scene_index in range(scene_count):
        scene_dir = split_dir / f"{prefix}-scene-{scene_index:02d}"
        scene_dir.mkdir(parents=True)
        for hypothesis_index in range(1, 6):
            node_features = np.asarray(
                [
                    [0.0, 0.1, 1.0, 2.0, 4.0, 2.0, 1.0, 0.5],
                    [1.0, 0.2, 1.1, 2.0, 4.2, 2.1, 1.0, 0.5],
                    [0.0, 0.3, 0.9, 1.0, 3.8, 1.9, 1.0, 0.5],
                    [1.0, 0.4, 1.2, 2.0, 4.1, 2.0, 1.0, 0.5],
                ],
                dtype=np.float32,
            )
            node_features[:, 1] += 0.01 * scene_index + 0.001 * hypothesis_index
            edge_index = np.asarray(
                [[0, 1, 1, 2, 2, 3, 3, 0], [1, 0, 2, 1, 3, 2, 0, 3]],
                dtype=np.int64,
            )
            np.savez(
                scene_dir / f"h{hypothesis_index}.npz",
                node_features=node_features,
                edge_index=edge_index,
            )
        (scene_dir / "gt.npz").write_text("must not be loaded", encoding="utf-8")
        (scene_dir / "metadata.json").write_text(
            "must not be read",
            encoding="utf-8",
        )


def test_training_step_and_datasets_never_open_gt_or_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    train_dir = tmp_path / "train"
    val_dir = tmp_path / "val"
    train_dir.mkdir()
    val_dir.mkdir()
    _write_scene_archives(train_dir, scene_count=8, prefix='train')
    _write_scene_archives(val_dir, scene_count=2, prefix='val')

    original_open = builtins.open
    original_np_load = np.load

    def reject_forbidden_path(path: Any) -> None:
        path_text = str(path).lower()
        if "gt.npz" in path_text or "metadata.json" in path_text:
            raise AssertionError(f"Forbidden test-only file access: {path}")

    def guarded_open(file: Any, *args: Any, **kwargs: Any) -> Any:
        reject_forbidden_path(file)
        return original_open(file, *args, **kwargs)

    def guarded_np_load(file: Any, *args: Any, **kwargs: Any) -> Any:
        reject_forbidden_path(file)
        return original_np_load(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", guarded_open)
    monkeypatch.setattr(np, "load", guarded_np_load)

    config = {
        "data": {
            "train_dir": str(train_dir),
            "val_dir": str(val_dir),
            "num_hypotheses": 5,
        },
        "augmentation": {
            "node_drop_p": 0.0,
            "edge_drop_p": 0.0,
            "feature_mask_p": 0.0,
            "feature_noise_std": 0.0,
            "protected_columns": [0],
            "min_nodes": 3,
        },
        "model": {
            "gnn": {
                "type": "sage",
                "input_dim": 8,
                "hidden_dim": 8,
                "embedding_dim": 8,
                "num_layers": 1,
                "dropout": 0.0,
                "activation": "relu",
            },
            "pooling": {"type": "mean"},
            "projection": {"hidden_dim": 8, "out_dim": 4, "num_layers": 2},
        },
        "loss": {"temperature": 0.2, "same_scene_policy": "exclude"},
        "training": {
            "batch_size": 4,
            "num_workers": 0,
            "early_stopping_patience": 2,
        },
    }

    train_dataset, val_dataset, train_loader, _, _, _ = _build_data_loaders(
        config,
        seed=17,
        device=torch.device("cpu"),
    )
    assert len(train_dataset.records) == 8
    assert len(val_dataset.records) == 2
    assert len(train_dataset[0]["view1"].x) >= 3
    assert len(SceneDataset(discover_scenes(train_dir))[0]["hypotheses"]) == 5

    model = GraphContrastiveModel(config)
    trainer = Trainer(
        model=model,
        criterion=InfoNCELoss(same_scene_policy="exclude"),
        train_loader=[next(iter(train_loader))],
        device="cpu",
        save_dir=tmp_path / "checkpoints",
        max_epochs=1,
        verbose=False,
    )
    loss = trainer.train_epoch()

    assert np.isfinite(loss)

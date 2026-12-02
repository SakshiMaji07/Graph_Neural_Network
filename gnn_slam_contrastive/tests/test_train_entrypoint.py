from pathlib import Path
from typing import Any

import torch

from src.training.train import (
    SceneInterleavedSampler,
    _build_data_loaders,
)


def _create_scenes(split_dir: Path, prefix: str, count: int) -> None:
    for scene_number in range(count):
        scene_dir = split_dir / f"{prefix}-{scene_number}"
        scene_dir.mkdir(parents=True)
        for hypothesis_number in range(1, 6):
            (scene_dir / f"h{hypothesis_number}.npz").touch()


def _config(train_dir: Path, val_dir: Path, batch_size: int = 6) -> dict[str, Any]:
    return {
        "dataset": {"train_dir": str(train_dir), "val_dir": str(val_dir)},
        "augmentation": {},
        "loss": {"same_scene_policy": "exclude"},
        "training": {"batch_size": batch_size, "num_workers": 0},
    }


def test_scene_interleaved_sampler_keeps_neighbors_from_different_scenes() -> None:
    sampler = SceneInterleavedSampler(
        num_scenes=3,
        hypotheses_per_scene=5,
        shuffle=False,
        generator=torch.Generator().manual_seed(7),
    )

    sample_indices = list(sampler)
    sample_scenes = [index // 5 for index in sample_indices]

    assert len(sample_indices) == 15
    assert len(set(sample_indices)) == 15
    assert all(left != right for left, right in zip(sample_scenes, sample_scenes[1:]))


def test_build_data_loaders_uses_gt_isolated_scenes_and_stable_batches(
    tmp_path: Path,
) -> None:
    train_dir = tmp_path / "train"
    val_dir = tmp_path / "val"
    train_dir.mkdir()
    val_dir.mkdir()
    _create_scenes(train_dir, "train", 3)
    _create_scenes(val_dir, "val", 2)

    train_dataset, val_dataset, train_loader, val_loader, _, _ = _build_data_loaders(
        _config(train_dir, val_dir),
        seed=19,
        device=torch.device("cpu"),
    )

    assert len(train_dataset) == 15
    assert len(val_dataset) == 10
    assert train_loader.drop_last is True
    assert val_loader.drop_last is False
    assert val_dataset.val_seed == 19
    assert len(train_loader) == 2
    assert all(len(batch) == 6 for batch in train_loader.batch_sampler)
    assert all(len(batch) >= 2 for batch in val_loader.batch_sampler)


def test_build_data_loaders_rejects_same_scene_exclusion_without_two_scenes(
    tmp_path: Path,
) -> None:
    train_dir = tmp_path / "train"
    val_dir = tmp_path / "val"
    train_dir.mkdir()
    val_dir.mkdir()
    _create_scenes(train_dir, "train", 1)
    _create_scenes(val_dir, "val", 2)

    try:
        _build_data_loaders(
            _config(train_dir, val_dir, batch_size=2),
            seed=3,
            device=torch.device("cpu"),
        )
    except ValueError as error:
        assert "at least two scenes" in str(error)
    else:
        raise AssertionError("Expected a split-size validation error.")

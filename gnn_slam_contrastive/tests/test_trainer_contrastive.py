from pathlib import Path
from typing import Any

import pytest
import torch
from torch import Tensor, nn

from src.losses.info_nce import InfoNCELoss
from src.training.trainer import Trainer


class TinyContrastiveModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Linear(3, 4)

    def forward(self, view1: Tensor, view2: Tensor) -> dict[str, Tensor]:
        z1 = self.encoder(view1)
        z2 = self.encoder(view2)
        return {"z1": z1, "z2": z2, "p1": z1, "p2": z2}


def _batch() -> dict[str, Any]:
    return {
        "view1": torch.randn(4, 3),
        "view2": torch.randn(4, 3),
        "scene_idx": torch.tensor([0, 0, 1, 1], dtype=torch.long),
        "hyp_idx": torch.tensor([0, 1, 0, 1], dtype=torch.long),
    }


def _trainer(tmp_path: Path, verbose: bool = False) -> Trainer:
    return Trainer(
        model=TinyContrastiveModel(),
        criterion=InfoNCELoss(same_scene_policy="exclude"),
        train_loader=[_batch()],
        val_loader=[_batch()],
        device="cpu",
        save_dir=tmp_path,
        max_epochs=1,
        patience=2,
        verbose=verbose,
    )


def test_prepare_batch_moves_only_contrastive_inputs(tmp_path: Path) -> None:
    trainer = _trainer(tmp_path)
    batch = _batch()

    view1, view2, scene_idx = trainer._prepare_batch(batch)

    assert torch.equal(view1, batch["view1"])
    assert torch.equal(view2, batch["view2"])
    assert torch.equal(scene_idx, batch["scene_idx"])
    assert scene_idx.dtype == torch.long


def test_fit_trains_and_validates_with_infonce_and_records_diagnostics(
    tmp_path: Path,
) -> None:
    trainer = _trainer(tmp_path)

    history = trainer.fit()

    assert len(history["train_loss"]) == len(history["val_loss"]) == 1
    for metric in (
        "pos_sim_mean",
        "neg_sim_mean",
        "instance_top1_acc",
        "mean_dim_std",
        "min_dim_std",
        "effective_rank",
    ):
        assert len(history[metric]) == 1
        assert torch.isfinite(torch.tensor(history[metric][0]))


def test_checkpoint_uses_contrastive_state_keys_and_rng_snapshot(
    tmp_path: Path,
) -> None:
    trainer = _trainer(tmp_path)
    trainer.fit()

    checkpoint = torch.load(trainer.checkpoint_path, map_location="cpu", weights_only=False)

    assert {
        "model_state",
        "optimizer_state",
        "epoch",
        "best_val_loss",
        "config",
        "rng_state",
    }.issubset(checkpoint)
    assert {"python", "numpy", "torch", "cuda"}.issubset(checkpoint["rng_state"])


def test_prepare_batch_rejects_target_based_layout(tmp_path: Path) -> None:
    trainer = _trainer(tmp_path)

    with pytest.raises(ValueError, match="missing required fields"):
        trainer._prepare_batch(
            {
                "hypothesis": torch.randn(2, 3),
                "ground_truth": torch.randn(2, 3),
                "target": torch.ones(2),
            }
        )

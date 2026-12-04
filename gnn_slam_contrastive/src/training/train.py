"""Train the unsupervised graph contrastive model from a YAML configuration."""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
import yaml
from torch.optim import Adam, AdamW, Optimizer
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau, StepLR
from torch.utils.data import DataLoader, Sampler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.augmentations import AugmentationConfig, GraphAugmenter
from src.data.contrastive_collate import collate_contrastive
from src.data.hypothesis_dataset import (
    ContrastiveHypothesisDataset,
    SceneDataset,
    assert_no_scene_overlap,
    discover_scenes,
)
from src.losses.info_nce import InfoNCELoss
from src.models.contrastive_gnn import GraphContrastiveModel
from src.training.trainer import Trainer, set_seed


def _load_config(config_path: Path) -> dict[str, Any]:
    """Load a YAML mapping from ``config_path``."""
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError(f"Configuration must contain a YAML mapping: {config_path}")
    return config


def _mapping(config: dict[str, Any], key: str) -> dict[str, Any]:
    """Return a named config section as a mapping."""
    value = config.get(key, {})
    if not isinstance(value, dict):
        raise ValueError(f"Configuration section '{key}' must be a mapping.")
    return value


def _resolve_path(value: str | Path, base_directory: Path = PROJECT_ROOT) -> Path:
    """Resolve configured paths relative to the project root unless absolute."""
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    return (base_directory / path).resolve()


def _resolve_device(configured_device: str | None, cli_device: str | None) -> torch.device:
    """Resolve an explicit device, falling back from unavailable configured CUDA."""
    requested = cli_device or configured_device or "auto"
    if requested.lower() == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        if cli_device is not None:
            raise RuntimeError("CUDA was requested with --device, but CUDA is not available.")
        print("CUDA configured but unavailable; using CPU.")
        return torch.device("cpu")
    return device


def _build_optimizer(model: torch.nn.Module, config: dict[str, Any]) -> Optimizer:
    """Construct the configured Adam or AdamW optimizer."""
    training = _mapping(config, "training")
    name = str(training.get("optimizer", "adam")).lower()
    learning_rate = float(training.get("learning_rate", training.get("lr", 1e-3)))
    weight_decay = float(training.get("weight_decay", 0.0))
    if name == "adam":
        return Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    if name == "adamw":
        return AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    raise ValueError(f"Unsupported optimizer '{name}'. Supported optimizers are 'adam' and 'adamw'.")


def _build_scheduler(optimizer: Optimizer, config: dict[str, Any]) -> Any | None:
    """Construct an optional learning-rate scheduler."""
    training = _mapping(config, "training")
    scheduler_config = training.get("scheduler")
    if scheduler_config is None or str(scheduler_config).lower() in {"", "none", "null"}:
        return None

    if isinstance(scheduler_config, dict):
        scheduler_type = str(
            scheduler_config.get("type", scheduler_config.get("name", ""))
        ).lower()
        options = scheduler_config
    else:
        scheduler_type = str(scheduler_config).lower()
        options = {}

    if scheduler_type in {"cosine", "cosine_annealing", "cosineannealing"}:
        return CosineAnnealingLR(
            optimizer,
            T_max=int(
                options.get(
                    "T_max",
                    options.get("t_max", training.get("epochs", 100)),
                )
            ),
            eta_min=float(options.get("eta_min", 0.0)),
        )
    if scheduler_type in {"step", "steplr"}:
        return StepLR(
            optimizer,
            step_size=int(options.get("step_size", 10)),
            gamma=float(options.get("gamma", 0.5)),
        )
    if scheduler_type in {
        "plateau",
        "reduce_on_plateau",
        "reduceonplateau",
        "reducelronplateau",
    }:
        return ReduceLROnPlateau(
            optimizer,
            mode=str(options.get("mode", "min")),
            factor=float(options.get("factor", 0.5)),
            patience=int(options.get("patience", 3)),
            min_lr=float(options.get("min_lr", 1e-6)),
            threshold=float(options.get("threshold", 1e-4)),
        )
    raise ValueError(
        f"Unsupported scheduler '{scheduler_type}'. "
        "Supported schedulers are cosine_annealing, step, plateau, or null."
    )


def _restore_checkpoint(
    resume_path: Path,
    trainer: Trainer,
    train_generator: torch.Generator,
    val_generator: torch.Generator,
) -> None:
    """Restore contrastive model, optimizer, scheduler, and RNG state."""
    if not resume_path.is_file():
        raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
    checkpoint = torch.load(resume_path, map_location=trainer.device, weights_only=False)
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Resume checkpoint must contain a mapping: {resume_path}")

    model_state = checkpoint.get("model_state", checkpoint.get("model_state_dict"))
    if model_state is None:
        raise ValueError("Resume checkpoint is missing model_state.")
    trainer.model.load_state_dict(model_state)

    optimizer_state = checkpoint.get("optimizer_state", checkpoint.get("optimizer_state_dict"))
    if optimizer_state is not None:
        trainer.optimizer.load_state_dict(optimizer_state)
    scheduler_state = checkpoint.get("scheduler_state", checkpoint.get("scheduler_state_dict"))
    if scheduler_state is not None:
        if trainer.scheduler is None:
            raise ValueError("Resume checkpoint has scheduler state but no scheduler is configured.")
        trainer.scheduler.load_state_dict(scheduler_state)

    trainer.current_epoch = int(checkpoint.get("epoch", 0))
    trainer.best_val_loss = float(checkpoint.get("best_val_loss", float("inf")))
    trainer.best_epoch = int(checkpoint.get("best_epoch", trainer.current_epoch))
    trainer.epochs_without_improvement = int(checkpoint.get("epochs_without_improvement", 0))

    history = checkpoint.get("history")
    if isinstance(history, dict):
        for key in trainer.training_history:
            values = history.get(key)
            if isinstance(values, list):
                trainer.training_history[key] = [float(value) for value in values]

    rng_state = checkpoint.get("rng_state", checkpoint.get("random_state"))
    if isinstance(rng_state, dict):
        if "python" in rng_state:
            random.setstate(rng_state["python"])
        if "numpy" in rng_state:
            np.random.set_state(rng_state["numpy"])
        if "torch" in rng_state:
            torch.set_rng_state(rng_state["torch"].cpu())
        cuda_state = rng_state.get("cuda")
        if torch.cuda.is_available() and cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)

    scaler_state = checkpoint.get("scaler_state")
    if trainer.scaler is not None and scaler_state is not None:
        trainer.scaler.load_state_dict(scaler_state)

    train_state = checkpoint.get("train_generator_state")
    if isinstance(train_state, torch.Tensor):
        train_generator.set_state(train_state.cpu())
    val_state = checkpoint.get("val_generator_state")
    if isinstance(val_state, torch.Tensor):
        val_generator.set_state(val_state.cpu())


def _checkpoint_payload(
    trainer: Trainer,
    config: dict[str, Any],
    train_generator: torch.Generator,
    val_generator: torch.Generator,
) -> dict[str, Any]:
    """Build the final checkpoint using the same schema as best checkpoints."""
    return {
        "model_state": trainer.model.state_dict(),
        "optimizer_state": trainer.optimizer.state_dict(),
        "scheduler_state": (
            trainer.scheduler.state_dict() if trainer.scheduler is not None else None
        ),
        "scaler_state": trainer.scaler.state_dict() if trainer.scaler is not None else None,
        "epoch": trainer.current_epoch,
        "best_epoch": trainer.best_epoch,
        "best_val_loss": trainer.best_val_loss,
        "epochs_without_improvement": trainer.epochs_without_improvement,
        "config": config,
        "rng_state": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
        "train_generator_state": train_generator.get_state(),
        "val_generator_state": val_generator.get_state(),
        "history": trainer.training_history,
    }


def _worker_seed(_worker_id: int) -> None:
    """Initialize Python and NumPy worker RNGs from PyTorch's worker seed."""
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


class SceneInterleavedSampler(Sampler[int]):
    """Yield flattened hypothesis indices interleaved across scene identities."""

    def __init__(
        self,
        num_scenes: int,
        hypotheses_per_scene: int,
        shuffle: bool,
        generator: torch.Generator,
    ) -> None:
        if num_scenes < 1 or hypotheses_per_scene < 1:
            raise ValueError("Sampler requires positive scene and hypothesis counts.")
        self.num_scenes = num_scenes
        self.hypotheses_per_scene = hypotheses_per_scene
        self.shuffle = shuffle
        self.generator = generator

    def __len__(self) -> int:
        return self.num_scenes * self.hypotheses_per_scene

    def __iter__(self) -> Iterator[int]:
        if self.shuffle:
            scene_order = torch.randperm(
                self.num_scenes,
                generator=self.generator,
            ).tolist()
            hypothesis_orders = [
                torch.randperm(
                    self.hypotheses_per_scene,
                    generator=self.generator,
                ).tolist()
                for _ in range(self.num_scenes)
            ]
        else:
            scene_order = list(range(self.num_scenes))
            hypothesis_orders = [
                list(range(self.hypotheses_per_scene))
                for _ in range(self.num_scenes)
            ]

        for round_index in range(self.hypotheses_per_scene):
            for scene_index in scene_order:
                hyp_index = hypothesis_orders[scene_index][round_index]
                yield scene_index * self.hypotheses_per_scene + hyp_index


def _build_data_loaders(
    config: dict[str, Any],
    seed: int,
    device: torch.device,
) -> tuple[
    ContrastiveHypothesisDataset,
    ContrastiveHypothesisDataset,
    DataLoader,
    DataLoader,
    torch.Generator,
    torch.Generator,
]:
    """Discover isolated scene splits and build contrastive dataloaders."""
    dataset_config = _mapping(config, "data")
    if not dataset_config:
        dataset_config = _mapping(config, "dataset")
    training_config = _mapping(config, "training")
    num_hypotheses = int(dataset_config.get("num_hypotheses", 5))
    if num_hypotheses != 5:
        raise ValueError(
            "The scene dataset currently requires data.num_hypotheses to equal 5, "
            f"got {num_hypotheses}."
        )
    if "train_dir" not in dataset_config or "val_dir" not in dataset_config:
        raise ValueError("Configuration dataset section must define train_dir and val_dir.")

    train_records = discover_scenes(_resolve_path(dataset_config["train_dir"]))
    val_records = discover_scenes(_resolve_path(dataset_config["val_dir"]))
    if not train_records or not val_records:
        raise ValueError("Both training and validation splits must contain at least one scene.")
    assert_no_scene_overlap(train_records, val_records)

    loss_config = _mapping(config, "loss")
    same_scene_policy = str(loss_config.get("same_scene_policy", "exclude"))
    if same_scene_policy == "exclude" and (
        len(train_records) < 2 or len(val_records) < 2
    ):
        raise ValueError(
            "same_scene_policy='exclude' requires at least two scenes in both "
            "training and validation splits."
        )

    augmentation_config = _mapping(config, "augmentation")
    augmenter = GraphAugmenter(AugmentationConfig(**augmentation_config))
    train_dataset = ContrastiveHypothesisDataset(
        train_records,
        augmenter,
        cache=bool(dataset_config.get("cache", True)),
    )
    val_dataset = ContrastiveHypothesisDataset(
        val_records,
        augmenter,
        cache=bool(dataset_config.get("cache", True)),
        val_seed=int(training_config.get("val_seed", seed)),
    )

    batch_size = int(training_config.get("batch_size", 32))
    if batch_size < 2:
        raise ValueError("training.batch_size must be at least 2 for InfoNCE.")
    if len(train_dataset) < batch_size:
        raise ValueError(
            "Training dataset is smaller than training.batch_size while drop_last=True: "
            f"{len(train_dataset)} < {batch_size}."
        )
    num_workers = int(training_config.get("num_workers", 0))
    if num_workers < 0:
        raise ValueError(f"training.num_workers must be non-negative, got {num_workers}.")

    train_generator = torch.Generator().manual_seed(seed)
    val_generator = torch.Generator().manual_seed(seed + 1)
    loader_options: dict[str, Any] = {
        "num_workers": num_workers,
        "collate_fn": collate_contrastive,
        "worker_init_fn": _worker_seed,
        "pin_memory": device.type == "cuda",
        "persistent_workers": bool(
            training_config.get("persistent_workers", False) and num_workers > 0
        ),
    }
    train_sampler = SceneInterleavedSampler(
        len(train_records),
        hypotheses_per_scene=5,
        shuffle=True,
        generator=train_generator,
    )
    val_sampler = SceneInterleavedSampler(
        len(val_records),
        hypotheses_per_scene=5,
        shuffle=False,
        generator=val_generator,
    )
    train_loader = DataLoader(
        train_dataset,
        sampler=train_sampler,
        batch_size=batch_size,
        drop_last=True,
        generator=train_generator,
        **loader_options,
    )
    val_batch_size = min(batch_size, len(val_dataset))
    if val_batch_size == 1:
        raise ValueError("Validation batches must contain at least two graph views for InfoNCE.")
    if len(val_dataset) % val_batch_size == 1:
        candidates = [
            candidate
            for candidate in range(val_batch_size - 1, 1, -1)
            if len(val_dataset) % candidate != 1
        ]
        val_batch_size = candidates[0] if candidates else len(val_dataset)
    val_loader = DataLoader(
        val_dataset,
        sampler=val_sampler,
        batch_size=val_batch_size,
        drop_last=False,
        generator=val_generator,
        **loader_options,
    )
    return (
        train_dataset,
        val_dataset,
        train_loader,
        val_loader,
        train_generator,
        val_generator,
    )


def main() -> None:
    """Run configured unsupervised contrastive training."""
    parser = argparse.ArgumentParser(description="Train the contrastive graph hypothesis model.")
    parser.add_argument(
        "--config",
        required=True,
        type=Path,
        help="Path to the YAML training configuration.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Override configured device (for example: cpu or cuda:0).",
    )
    parser.add_argument(
        "--resume",
        default=None,
        type=Path,
        help="Optional contrastive checkpoint to resume from.",
    )
    arguments = parser.parse_args()

    config_path = arguments.config.expanduser().resolve()
    config = _load_config(config_path)
    training_config = _mapping(config, "training")
    hardware_config = _mapping(config, "hardware")
    logging_config = _mapping(config, "logging")
    reproducibility_config = _mapping(config, "reproducibility")
    experiment_config = _mapping(config, "experiment")

    seed = int(
        reproducibility_config.get(
            "seed",
            experiment_config.get("seed", config.get("seed", 42)),
        )
    )
    set_seed(seed)
    device = _resolve_device(hardware_config.get("device"), arguments.device)

    (
        train_dataset,
        val_dataset,
        train_loader,
        val_loader,
        train_generator,
        val_generator,
    ) = _build_data_loaders(config, seed, device)

    val_scene_ds = SceneDataset(val_dataset.records)
    model = GraphContrastiveModel(config)
    loss_config = _mapping(config, "loss")
    criterion = InfoNCELoss(
        temperature=float(loss_config.get("temperature", 0.2)),
        same_scene_policy=str(loss_config.get("same_scene_policy", "exclude")),
    )
    optimizer = _build_optimizer(model, config)
    scheduler = _build_scheduler(optimizer, config)

    paths_config = _mapping(config, "paths")
    checkpoint_directory = _resolve_path(
        paths_config.get(
            "checkpoint_dir",
            logging_config.get("checkpoint_dir", "checkpoints"),
        )
    )
    patience = int(training_config.get("early_stopping_patience", 10))
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        scheduler=scheduler,
        mixed_precision=bool(training_config.get("mixed_precision", False)),
        save_dir=checkpoint_directory,
        checkpoint_name="contrastive_best.pt",
        max_epochs=int(training_config.get("epochs", 100)),
        patience=patience,
        min_delta=float(training_config.get("min_delta", 1e-6)),
        early_stopping=bool(training_config.get("early_stopping", True)),
        seed=None,
        verbose=bool(logging_config.get("verbose", True)),
        train_generator=train_generator,
        val_generator=val_generator,
        val_scene_dataset=val_scene_ds,
        diag_every=int(training_config.get("diag_every", 5)),
    )
    trainer.checkpoint_config = config

    if arguments.resume is not None:
        _restore_checkpoint(
            arguments.resume.expanduser().resolve(),
            trainer,
            train_generator,
            val_generator,
        )

    model_configuration = {
        "model": _mapping(config, "model"),
        "loss": loss_config,
    }
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(f"Experiment: {experiment_config.get('name', 'unnamed')}")
    print(f"Training scenes: {len(train_dataset.records)}")
    print(f"Validation scenes: {len(val_dataset.records)}")
    print(f"Training graph views per epoch: {len(train_loader) * int(training_config.get('batch_size', 32))}")
    print(f"Validation graph views: {len(val_dataset)}")
    print(f"Number of parameters: {parameter_count:,}")
    print(f"Device: {device}")
    print("Model configuration:")
    print(json.dumps(model_configuration, indent=2, sort_keys=True, default=str))

    history = trainer.fit()
    final_checkpoint_path = checkpoint_directory / "final.pt"
    torch.save(
        _checkpoint_payload(trainer, config, train_generator, val_generator),
        final_checkpoint_path,
    )

    with (checkpoint_directory / "training_history.json").open(
        "w", encoding="utf-8"
    ) as stream:
        json.dump(history, stream, indent=2)
    with (checkpoint_directory / "training_history.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        if trainer.epoch_metrics:
            fieldnames = list(trainer.epoch_metrics[0])
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(trainer.epoch_metrics)
        else:
            stream.write("")

    print(f"Best checkpoint: {trainer.checkpoint_path}")
    print(f"Final checkpoint: {final_checkpoint_path}")
    print(f"Training history: {checkpoint_directory / 'training_history.json'}")
    print(f"Epoch history: {checkpoint_directory / 'training_history.csv'}")


if __name__ == "__main__":
    main()

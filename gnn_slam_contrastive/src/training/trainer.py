from __future__ import annotations

import random
import warnings
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import torch
from torch import nn
from torch.optim import Adam, AdamW, Optimizer
from torch.optim.lr_scheduler import ReduceLROnPlateau, StepLR
from torch.utils.data import DataLoader

from src.evaluation.diagnostics import (
    collapse_stats,
    collect_scene_embeddings,
    representation_report,
)
from src.losses.info_nce import InfoNCELoss


def set_seed(seed: int) -> None:
    """Set the global random seed to improve reproducibility across the training run."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class Trainer:
    """Train a graph contrastive model with validation-loss checkpointing.

    The trainer orchestrates the full experiment lifecycle:
      1. Move two augmented views and scene indices to the selected device.
      2. Run a forward pass through the contrastive graph model.
      3. Compute the task loss and backpropagate it.
      4. Update optimizer parameters.
      5. Validate without gradient tracking.
      6. Save the best checkpoint according to validation loss.
      7. Apply optional learning-rate scheduling and early stopping.

    Dataloader batches must be dictionaries containing ``view1``, ``view2``,
    and ``scene_idx``. Validation augmentation must be made repeatable by
    configuring the validation dataset with its fixed ``val_seed``.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: Optional[Optimizer] = None,
        criterion: Optional[Callable[..., Any]] = None,
        train_loader: Optional[DataLoader] = None,
        val_loader: Optional[DataLoader] = None,
        device: Optional[torch.device | str] = None,
        lr: float = 1e-3,
        optimizer_name: str = "adam",
        weight_decay: float = 0.0,
        scheduler: Optional[Any] = None,
        mixed_precision: bool = False,
        save_dir: str | Path = "checkpoints",
        checkpoint_name: str = "best_model.pt",
        max_epochs: int = 100,
        patience: int = 5,
        min_delta: float = 1e-6,
        early_stopping: bool = True,
        seed: Optional[int] = None,
        verbose: bool = True,
        train_generator: torch.Generator | None = None,
        val_generator: torch.Generator | None = None,
        val_scene_dataset: Optional[Any] = None,
        diag_every: int = 5,
    ) -> None:
        if seed is not None:
            set_seed(seed)

        if model is None:
            raise ValueError("A PyTorch model must be supplied to the Trainer.")
        if train_loader is None:
            raise ValueError("A train dataloader must be supplied to the Trainer.")

        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion if criterion is not None else InfoNCELoss()
        self.device = torch.device(device) if device is not None else self._auto_device()
        self.model.to(self.device)

        self.optimizer = optimizer or self._build_optimizer(
            optimizer_name=optimizer_name,
            lr=lr,
            weight_decay=weight_decay,
        )

        self.scheduler = self._build_scheduler(scheduler)
        self.use_mixed_precision = bool(mixed_precision)
        self.scaler = (
            torch.cuda.amp.GradScaler(enabled=self.use_mixed_precision and self.device.type == "cuda")
            if self.device.type == "cuda"
            else None
        )

        self.max_epochs = int(max_epochs)
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.early_stopping_enabled = bool(early_stopping)
        self.verbose = bool(verbose)

        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_path = self.save_dir / checkpoint_name

        self.current_epoch = 0
        self.best_val_loss = float("inf")
        self.best_epoch = -1
        self.epochs_without_improvement = 0
        self.epoch_metrics: list[dict[str, float | int]] = []
        self.training_history: dict[str, list[float]] = {
            "train_loss": [],
            "val_loss": [],
            "lr": [],
            "pos_sim_mean": [],
            "neg_sim_mean": [],
            "instance_top1_acc": [],
            "mean_dim_std": [],
            "min_dim_std": [],
            "effective_rank": [],
            "z_effective_rank": [],
            "p_effective_rank": [],
            "z_mean_dim_std": [],
            "z_min_dim_std": [],
            "p_mean_dim_std": [],
            "p_min_dim_std": [],
        }
        self._last_train_stats: dict[str, float] = {}
        self._last_val_stats: dict[str, float] = {}
        self._last_val_collapse: dict[str, float] = {}
        self.checkpoint_config: dict[str, Any] | None = None
        self.train_generator = train_generator
        self.val_generator = val_generator

        self.val_scene_dataset = val_scene_dataset
        self.diag_every = int(diag_every)

        if self.diag_every < 1:
            raise ValueError("diag_every must be at least 1.")
        
        self._log(f"Trainer initialized on device: {self.device}")
        self._log(f"Optimizer: {type(self.optimizer).__name__}")
        self._log(f"Criterion: {type(self.criterion).__name__}")

    @staticmethod
    def _auto_device() -> torch.device:
        """Select CUDA if available, otherwise fall back to CPU."""
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _build_optimizer(
        self,
        optimizer_name: str,
        lr: float,
        weight_decay: float,
    ) -> Optimizer:
        """Construct a supported optimizer for the model parameters."""
        optimizer_name = optimizer_name.lower()

        if optimizer_name == "adam":
            return Adam(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        if optimizer_name == "adamw":
            return AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)

        raise ValueError(
            f"Unsupported optimizer '{optimizer_name}'. Supported optimizers are: 'adam', 'adamw'."
        )

    def _build_scheduler(self, scheduler: Optional[Any]) -> Optional[Any]:
        """Accept either a scheduler instance or a configuration dict."""
        if scheduler is None:
            return None

        if isinstance(scheduler, dict):
            scheduler_name = str(scheduler.get("type") or scheduler.get("name") or "").lower()
            if scheduler_name == "step":
                return StepLR(
                    self.optimizer,
                    step_size=int(scheduler.get("step_size", 10)),
                    gamma=float(scheduler.get("gamma", 0.5)),
                )
            if scheduler_name in {"plateau", "reduce_on_plateau", "reduceonplateau"}:
                return ReduceLROnPlateau(
                    self.optimizer,
                    mode=str(scheduler.get("mode", "min")),
                    factor=float(scheduler.get("factor", 0.5)),
                    patience=int(scheduler.get("patience", 3)),
                    min_lr=float(scheduler.get("min_lr", 1e-6)),
                    threshold=float(scheduler.get("threshold", 1e-4)),
                )
            raise ValueError(
                "Unsupported scheduler configuration. Supported: 'step' and 'plateau'."
            )

        if not hasattr(scheduler, "step"):
            raise TypeError("The provided scheduler object does not implement a step method.")

        return scheduler

    def _log(self, message: str) -> None:
        """Emit human-readable training information."""
        if self.verbose:
            print(message)

    def _current_lr(self) -> float:
        """Return the current learning rate from the underlying optimizer."""
        for param_group in self.optimizer.param_groups:
            return float(param_group["lr"])
        return float("nan")

    def _autocast_context(self):
        """Create a mixed-precision context when enabled, otherwise a no-op."""
        if not self.use_mixed_precision:
            return nullcontext()

        if self.device.type == "cuda":
            return torch.autocast(device_type="cuda", dtype=torch.float16)
        if self.device.type == "cpu":
            return torch.autocast(device_type="cpu", dtype=torch.bfloat16)

        return nullcontext()

    def _prepare_batch(self, batch: Any) -> tuple[Any, Any, torch.Tensor]:
        """Move contrastive views and scene indices to the selected device."""
        if not isinstance(batch, dict):
            raise TypeError("Contrastive batches must be dictionaries.")
        missing = [key for key in ("view1", "view2", "scene_idx") if key not in batch]
        if missing:
            raise ValueError(f"Contrastive batch is missing required fields: {', '.join(missing)}.")

        view1 = batch["view1"]
        view2 = batch["view2"]
        scene_idx = batch["scene_idx"]
        if not hasattr(view1, "to") or not hasattr(view2, "to"):
            raise TypeError("view1 and view2 must be PyG Data or Batch objects with a .to() method.")
        if not isinstance(scene_idx, torch.Tensor):
            raise TypeError("scene_idx must be a torch.LongTensor.")
        if scene_idx.dtype != torch.long or scene_idx.ndim != 1:
            raise ValueError("scene_idx must be a 1D torch.LongTensor.")

        return view1.to(self.device), view2.to(self.device), scene_idx.to(self.device)

    def _compute_loss(
        self,
        p1: torch.Tensor,
        p2: torch.Tensor,
        scene_idx: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Apply the contrastive criterion and validate its loss/statistics output."""
        output = self.criterion(p1, p2, scene_idx)
        if not isinstance(output, (tuple, list)) or len(output) != 2:
            raise TypeError("Contrastive criterion must return a (loss, stats) pair.")
        loss, stats = output
        if not isinstance(loss, torch.Tensor) or loss.ndim != 0:
            raise TypeError("Contrastive criterion loss must be a scalar torch.Tensor.")
        if not isinstance(stats, dict):
            raise TypeError("Contrastive criterion stats must be a dictionary.")
        required_stats = ("pos_sim_mean", "neg_sim_mean", "instance_top1_acc")
        missing_stats = [key for key in required_stats if key not in stats]
        if missing_stats:
            raise ValueError(
                f"Contrastive criterion stats are missing: {', '.join(missing_stats)}."
            )
        return loss, {key: float(stats[key]) for key in required_stats}

    def _run_epoch(self, training: bool) -> tuple[float, dict[str, float], list[torch.Tensor]]:
        """Run one epoch and aggregate loss/InfoNCE statistics."""
        loader = self.train_loader if training else self.val_loader
        if loader is None:
            return float("nan"), {}, []
        if training:
            self.model.train()
        else:
            self.model.eval()

        total_loss = 0.0
        num_examples = 0
        stats_totals = {
            "pos_sim_mean": 0.0,
            "neg_sim_mean": 0.0,
            "instance_top1_acc": 0.0,
        }
        val_embeddings: list[torch.Tensor] = []

        gradient_context = torch.enable_grad() if training else torch.no_grad()
        with gradient_context:
            for batch_idx, batch in enumerate(loader):
                view1, view2, scene_idx = self._prepare_batch(batch)

                if training:
                    self.optimizer.zero_grad(set_to_none=True)

                with self._autocast_context():
                    output = self.model(view1, view2)
                    if not isinstance(output, dict) or not all(
                        key in output for key in ("z1", "z2", "p1", "p2")
                    ):
                        raise TypeError("Model output must contain z1, z2, p1, and p2.")
                    loss, stats = self._compute_loss(
                        output["p1"],
                        output["p2"],
                        scene_idx,
                    )

                if not torch.isfinite(loss):
                    phase = "training" if training else "validation"
                    raise FloatingPointError(
                        f"Non-finite loss encountered during {phase} at batch {batch_idx}. "
                        f"Loss value: {loss}"
                    )

                if training:
                    if self.scaler is not None:
                        self.scaler.scale(loss).backward()
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                    else:
                        loss.backward()
                        self.optimizer.step()
                else:
                    val_embeddings.extend(
                        (output["z1"].detach().float(), output["z2"].detach().float())
                    )

                batch_size = int(scene_idx.numel())
                if batch_size == 0:
                    raise ValueError(f"Batch {batch_idx} contains no scene indices.")
                total_loss += float(loss.detach().item()) * batch_size
                num_examples += batch_size
                for key in stats_totals:
                    stats_totals[key] += stats[key] * batch_size

        if num_examples == 0:
            raise ValueError("Dataloader produced no examples.")
        averaged_stats = {key: value / num_examples for key, value in stats_totals.items()}
        return total_loss / num_examples, averaged_stats, val_embeddings

    def train_epoch(self) -> float:
        """Run one training epoch and return mean InfoNCE loss."""
        train_loss, self._last_train_stats, _ = self._run_epoch(training=True)
        return train_loss

    def validate_epoch(self) -> float:
        """Run deterministic-seed validation without gradients and return InfoNCE loss."""
        if self.val_loader is None:
            self._last_val_stats = {}
            self._last_val_collapse = {}
            return float("nan")

        val_loss, self._last_val_stats, embeddings = self._run_epoch(training=False)
        if not embeddings:
            raise ValueError("Validation produced no pooled embeddings for collapse diagnostics.")
        self._last_val_collapse = collapse_stats(torch.cat(embeddings, dim=0))
        if self._last_val_collapse["mean_dim_std"] < 1e-3:
            warnings.warn(
                "Validation embeddings may have collapsed "
                f"(mean_dim_std={self._last_val_collapse['mean_dim_std']:.6g}).",
                RuntimeWarning,
                stacklevel=2,
            )
        return val_loss

    def _maybe_step_scheduler(self, val_loss: float) -> None:
        """Update schedulers after each epoch. Plateau schedulers use validation loss."""
        if self.scheduler is None:
            return

        if isinstance(self.scheduler, ReduceLROnPlateau):
            self.scheduler.step(val_loss)
        else:
            self.scheduler.step()

    def save_checkpoint(self, epoch: int, train_loss: float, val_loss: float, is_best: bool = False) -> None:
        """Persist model, optimizer, configuration, and global RNG state."""
        checkpoint = {
            "epoch": epoch,
            "best_val_loss": self.best_val_loss,
            "best_epoch": self.best_epoch,
            "epochs_without_improvement": self.epochs_without_improvement,
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "scaler_state": self.scaler.state_dict() if self.scaler is not None else None,
            "config": self.checkpoint_config,
            "rng_state": {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            },
            "scheduler_state": (
                self.scheduler.state_dict() if self.scheduler is not None else None
            ),
            "train_generator_state": (
                self.train_generator.get_state()
                if self.train_generator is not None
                else None
            ),
            "val_generator_state": (
                self.val_generator.get_state() if self.val_generator is not None else None
            ),
            "train_loss": train_loss,
            "val_loss": val_loss,
            "history": self.training_history,
        }

        if is_best:
            torch.save(checkpoint, self.checkpoint_path)
            self._log(f"Best checkpoint saved to {self.checkpoint_path} at epoch {epoch}.")

    def fit(self, max_epochs: Optional[int] = None) -> dict[str, list[float]]:
        """Train the model for the requested number of epochs."""
        epochs_to_run = self.max_epochs if max_epochs is None else int(max_epochs)

        for epoch in range(self.current_epoch, epochs_to_run):
            train_loss = self.train_epoch()
            val_loss = self.validate_epoch()

            # Representation diagnostics on unaugmented validation graphs.
            representation_stats = {}

            if self.val_scene_dataset is not None and (
                (epoch + 1) % self.diag_every == 0 or epoch == 0
            ):
                z, p = collect_scene_embeddings(
                    self.model,
                    self.val_scene_dataset,
                    self.device,
                )

                representation_stats = representation_report(z, p)

                if representation_stats["z_mean_dim_std"] < 1e-3:
                    warnings.warn(
                        "Encoder representation z may have collapsed.",
                        RuntimeWarning,
                        stacklevel=2,
                    )

                # Restore training mode after diagnostic evaluation.
                self.model.train()

            self.current_epoch = epoch + 1
            epoch_stats = {
                **self._last_val_stats,
                **self._last_val_collapse,
                **representation_stats,
            }
            self.training_history["train_loss"].append(train_loss)
            self.training_history["val_loss"].append(val_loss)
            self.training_history["lr"].append(self._current_lr())
            
            for key in (
                "pos_sim_mean",
                "neg_sim_mean",
                "instance_top1_acc",
                "mean_dim_std",
                "min_dim_std",
                "effective_rank",
            ):
                self.training_history[key].append(epoch_stats.get(key, float("nan")))

            for key in (
                "z_effective_rank",
                "p_effective_rank",
                "z_mean_dim_std",
                "z_min_dim_std",
                "p_mean_dim_std",
                "p_min_dim_std",
            ):
                self.training_history[key].append(
                    epoch_stats.get(key, float("nan"))
                )

            epoch_metrics = {
                "epoch": self.current_epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "lr": self._current_lr(),
                **epoch_stats,
            }
            self.epoch_metrics.append(epoch_metrics)

            is_best = val_loss < self.best_val_loss - self.min_delta
            if is_best:
                self.best_val_loss = val_loss
                self.best_epoch = self.current_epoch
                self.epochs_without_improvement = 0
                self.save_checkpoint(epoch=self.current_epoch, train_loss=train_loss, val_loss=val_loss, is_best=True)
            else:
                self.epochs_without_improvement += 1

            self._maybe_step_scheduler(val_loss)

            self._log(
                "Epoch {epoch:03d} | train_loss={train_loss:.6f} | val_loss={val_loss:.6f} | "
                "pos_sim_mean={pos_sim_mean:.4f} | neg_sim_mean={neg_sim_mean:.4f} | "
                "instance_top1_acc={instance_top1_acc:.4f} | "
                "mean_dim_std={mean_dim_std:.6g} | min_dim_std={min_dim_std:.6g} | "
                "effective_rank={effective_rank:.4f} | lr={lr:.6e} | "
                "best_val_loss={best_val_loss:.6f}".format(
                    epoch=self.current_epoch,
                    train_loss=train_loss,
                    val_loss=val_loss,
                    pos_sim_mean=epoch_stats.get("pos_sim_mean", float("nan")),
                    neg_sim_mean=epoch_stats.get("neg_sim_mean", float("nan")),
                    instance_top1_acc=epoch_stats.get("instance_top1_acc", float("nan")),
                    mean_dim_std=epoch_stats.get("mean_dim_std", float("nan")),
                    min_dim_std=epoch_stats.get("min_dim_std", float("nan")),
                    effective_rank=epoch_stats.get("effective_rank", float("nan")),
                    lr=self._current_lr(),
                    best_val_loss=self.best_val_loss,
                )
            )

            if self.early_stopping_enabled and self.epochs_without_improvement >= self.patience:
                self._log(
                    f"Early stopping triggered after {self.current_epoch} epochs with no improvement "
                    f"for {self.patience} validation epochs."
                )
                break

        return self.training_history


__all__ = ["Trainer", "set_seed"]

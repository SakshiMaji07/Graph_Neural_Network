"""Reproducible random ranking and selection reference baselines."""

from __future__ import annotations

import hashlib

import numpy as np
import torch
from torch import Tensor

from src.selection.consensus import ConsensusResult, result_from_scores


def _validate_positive_integer(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")


def _validate_seed(value: int, name: str, *, nonnegative: bool = False) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}.")
    if nonnegative and value < 0:
        raise ValueError(f"{name} must be non-negative, got {value!r}.")


def _scene_seed(base_seed: int, run_idx: int, scene_index: int) -> int:
    """Derive a stable per-run, per-scene seed independent of Python hash salt."""
    payload = f"{base_seed}:{run_idx}:{scene_index}".encode("ascii")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, byteorder="little", signed=False)


def random_scores(
    num_scenes: int,
    K: int,
    base_seed: int,
    run_idx: int = 0,
) -> Tensor:
    """Return independent ``U(0, 1)`` scores with lower values ranked better.

    Each scene gets its own generator seeded from ``(base_seed, run_idx,
    scene_index)``. Scores therefore remain reproducible without resetting an
    identical random stream for every scene.
    """
    _validate_positive_integer(num_scenes, "num_scenes")
    _validate_positive_integer(K, "K")
    _validate_seed(base_seed, "base_seed")
    _validate_seed(run_idx, "run_idx", nonnegative=True)

    scores = []
    for scene_index in range(num_scenes):
        generator = torch.Generator(device="cpu")
        generator.manual_seed(_scene_seed(base_seed, run_idx, scene_index))
        scores.append(torch.rand(K, dtype=torch.float32, generator=generator))
    result = torch.stack(scores)
    if not bool(torch.isfinite(result).all()):
        raise RuntimeError("Random score generation produced non-finite values.")
    return result


def random_select(
    num_scenes: int,
    K: int,
    base_seed: int,
    run_idx: int = 0,
) -> ConsensusResult:
    """Return random selections and complete per-scene hypothesis rankings."""
    return result_from_scores(
        random_scores(num_scenes, K, base_seed=base_seed, run_idx=run_idx)
    )


def expected_random_metrics(K: int) -> dict[str, float]:
    """Return analytic top-1, top-2, and mean-best-rank random metrics."""
    _validate_positive_integer(K, "K")
    if K < 2:
        raise ValueError("K must be at least 2 to define top-2 accuracy.")
    return {
        "top1": 1.0 / K,
        "top2": 2.0 / K,
        "mean_rank_of_best": (K + 1.0) / 2.0,
    }


def expected_random_top1(K: int) -> float:
    """Return analytic top-1 accuracy, retained for existing callers."""
    _validate_positive_integer(K, "K")
    return 1.0 / K


def empirical_random_runs(
    num_scenes: int,
    K: int,
    base_seed: int,
    n_runs: int,
    target_best: np.ndarray,
) -> dict[str, float]:
    """Measure top-1 accuracy over random runs against evaluation targets."""
    _validate_positive_integer(num_scenes, "num_scenes")
    _validate_positive_integer(K, "K")
    _validate_positive_integer(n_runs, "n_runs")
    _validate_seed(base_seed, "base_seed")
    targets = np.asarray(target_best)
    if targets.shape != (num_scenes,):
        raise ValueError(
            f"target_best must have shape ({num_scenes},), got {targets.shape}."
        )
    if not np.issubdtype(targets.dtype, np.integer):
        raise TypeError("target_best must contain integer hypothesis indices.")
    if np.any((targets < 0) | (targets >= K)):
        raise ValueError(f"target_best indices must be in [0, {K}).")

    correct_per_run = np.empty(n_runs, dtype=np.float64)
    for run_idx in range(n_runs):
        selected = random_select(
            num_scenes,
            K,
            base_seed=base_seed,
            run_idx=run_idx,
        ).selected.numpy()
        correct_per_run[run_idx] = np.mean(selected == targets)
    return {
        "top1_mean": float(correct_per_run.mean()),
        "top1_std": float(correct_per_run.std()),
    }


__all__ = [
    "random_scores",
    "random_select",
    "expected_random_metrics",
    "expected_random_top1",
    "empirical_random_runs",
]

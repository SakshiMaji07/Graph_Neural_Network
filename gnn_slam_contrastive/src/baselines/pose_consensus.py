"""Consensus selection from the hypotheses' own estimated poses."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import torch
from torch import Tensor

from src.selection.consensus import ConsensusResult, consensus_from_distance

PoseCombine = Literal["weighted_sum", "normalized_quadrature"]
_DEFAULT_HYPOTHESIS_KEYS = tuple(f"h{index}" for index in range(1, 6))


def load_hypothesis_poses(
    scene_dir: Path,
    hypothesis_keys: Sequence[str] = _DEFAULT_HYPOTHESIS_KEYS,
) -> Tensor:
    """Load hypothesis pose entries in the same order as the requested keys.

    Only the ``hypotheses`` metadata field is inspected. The GT pose field is
    intentionally never accessed. Mapping layouts use the supplied h1-h5 keys;
    legacy five-element pose lists retain their positional order.
    """
    keys = list(hypothesis_keys)
    if len(keys) != 5:
        raise ValueError(f"hypothesis_keys must contain exactly five keys, got {len(keys)}.")

    metadata_path = Path(scene_dir) / "metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Scene metadata file not found: {metadata_path}")
    with metadata_path.open("r", encoding="utf-8") as handle:
        metadata: Any = json.load(handle)
    if not isinstance(metadata, Mapping):
        raise ValueError(f"Scene metadata must be a JSON object: {metadata_path}")

    hypotheses = metadata.get("hypotheses")
    if isinstance(hypotheses, Mapping):
        missing_keys = [key for key in keys if key not in hypotheses]
        if missing_keys:
            available_keys = sorted(str(key) for key in hypotheses.keys())
            raise KeyError(
                f"Missing hypothesis key(s) {missing_keys} in {metadata_path}; "
                f"available hypothesis keys: {available_keys}."
            )
        pose_entries = []
        for key in keys:
            hypothesis = hypotheses[key]
            if not isinstance(hypothesis, Mapping):
                raise ValueError(f"Hypothesis '{key}' metadata must be an object.")
            if "pose" not in hypothesis:
                available = sorted(str(field) for field in hypothesis.keys())
                raise KeyError(
                    f"Hypothesis '{key}' has no 'pose' entry; available keys: {available}."
                )
            pose_entries.append(hypothesis["pose"])
    elif isinstance(hypotheses, list) and len(hypotheses) == 5:
        pose_entries = [
            entry["pose"]
            if isinstance(entry, Mapping) and "pose" in entry
            else entry
            for entry in hypotheses
        ]
    else:
        available = (
            sorted(str(key) for key in hypotheses.keys())
            if isinstance(hypotheses, Mapping)
            else []
        )
        raise KeyError(
            "Missing or invalid 'hypotheses' entries in scene metadata; "
            f"available hypothesis keys: {available}."
        )

    rows: list[list[float]] = []
    for key, pose in zip(keys, pose_entries):
        if not isinstance(pose, Mapping):
            raise ValueError(f"Hypothesis '{key}' pose must be an object.")
        if "position" not in pose or "rotation" not in pose:
            available_pose_keys = sorted(str(field) for field in pose.keys())
            missing = [
                field for field in ("position", "rotation") if field not in pose
            ]
            raise KeyError(
                f"Hypothesis '{key}' pose is missing {missing}; "
                f"available pose keys: {available_pose_keys}."
            )
        position = pose["position"]
        if not isinstance(position, (list, tuple)) or len(position) < 2:
            raise ValueError(
                f"Hypothesis '{key}' position must contain at least x and y."
            )
        try:
            rows.append(
                [float(position[0]), float(position[1]), float(pose["rotation"])]
            )
        except (TypeError, ValueError) as error:
            raise ValueError(f"Hypothesis '{key}' pose values must be numeric.") from error

    result = torch.tensor(rows, dtype=torch.float32)
    if not bool(torch.isfinite(result).all()):
        raise ValueError("Hypothesis poses must contain only finite values.")
    return result


def wrap_angle(a: Tensor) -> Tensor:
    """Wrap angles in radians to ``(-pi, pi]``, including 0/2pi equivalence."""
    if not isinstance(a, Tensor):
        raise TypeError(f"a must be a torch.Tensor, got {type(a).__name__}.")
    if not a.is_floating_point():
        raise TypeError("a must have a floating-point dtype.")
    if not bool(torch.isfinite(a).all()):
        raise ValueError("a must contain only finite angles.")
    pi = torch.as_tensor(math.pi, dtype=a.dtype, device=a.device)
    two_pi = 2 * pi
    wrapped = torch.remainder(a + pi, two_pi) - pi
    return torch.where(wrapped <= -pi, wrapped + two_pi, wrapped)


def _validate_positive(value: float, name: str) -> None:
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive, got {value!r}.")


def _validate_nonnegative(value: float, name: str) -> None:
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and non-negative, got {value!r}.")


def pairwise_pose_distance(
    poses: Tensor,
    combine: PoseCombine = "normalized_quadrature",
    alpha: float = 1.0,
    beta: float = 1.0,
    sigma_t: float = 1.0,
    sigma_r: float = 1.0,
) -> Tensor:
    """Compute symmetric pose distances for ``poses[B, K, (x, y, theta)]``.

    ``weighted_sum`` uses ``alpha*d_trans + beta*|d_theta|``; ``d_trans`` is
    measured in metres and ``d_theta`` in radians, so alpha and beta define
    their relative weighting. ``normalized_quadrature`` combines distances
    scaled by the frozen ``sigma_t`` (metres) and ``sigma_r`` (radians).
    """
    if not isinstance(poses, Tensor):
        raise TypeError("poses must be a torch.Tensor with shape [B, K, 3].")
    if poses.ndim != 3 or poses.size(0) == 0 or poses.size(1) == 0 or poses.size(2) != 3:
        raise ValueError(f"poses must have shape [B, K, 3], got {tuple(poses.shape)}.")
    if not poses.is_floating_point():
        raise TypeError("poses must have a floating-point dtype.")
    if not bool(torch.isfinite(poses).all()):
        raise ValueError("poses must contain only finite values.")
    if combine not in {"weighted_sum", "normalized_quadrature"}:
        raise ValueError(
            "combine must be 'weighted_sum' or 'normalized_quadrature', "
            f"got {combine!r}."
        )

    if combine == "weighted_sum":
        _validate_nonnegative(alpha, "alpha")
        _validate_nonnegative(beta, "beta")
    else:
        _validate_positive(sigma_t, "sigma_t")
        _validate_positive(sigma_r, "sigma_r")

    values = poses.to(dtype=torch.float64)
    translation = torch.cdist(values[..., :2], values[..., :2], p=2)
    angle_delta = values[..., 2].unsqueeze(-1) - values[..., 2].unsqueeze(-2)
    rotation = wrap_angle(angle_delta).abs()
    if combine == "weighted_sum":
        distances = alpha * translation + beta * rotation
    else:
        distances = torch.sqrt(
            (translation / sigma_t).square()
            + (rotation / sigma_r).square()
        )
    distances = 0.5 * (distances + distances.transpose(-1, -2))
    diagonal = torch.eye(
        poses.size(1),
        dtype=torch.bool,
        device=poses.device,
    ).unsqueeze(0)
    return distances.masked_fill(diagonal, 0.0)


def pose_consensus(poses: Tensor, **cfg: Any) -> ConsensusResult:
    """Select the pose medoid using frozen distance parameters from ``cfg``."""
    allowed_keys = {
        "combine",
        "alpha",
        "beta",
        "sigma_t",
        "sigma_r",
        "aggregation",
    }
    unknown_keys = sorted(set(cfg) - allowed_keys)
    if unknown_keys:
        raise TypeError(f"Unexpected pose consensus configuration keys: {unknown_keys}.")
    aggregation = cfg.pop("aggregation", "mean")
    distances = pairwise_pose_distance(poses, **cfg)
    return consensus_from_distance(distances, aggregation=aggregation)


def pose_consensus_from_scene_dirs(
    scene_dirs: Sequence[Path],
    cfg: Mapping[str, Any],
) -> ConsensusResult:
    """Load hypothesis-only poses for multiple scenes and select each medoid."""
    directories = list(scene_dirs)
    if not directories:
        raise ValueError("scene_dirs must contain at least one scene directory.")
    hypothesis_keys = cfg.get("hypothesis_keys", _DEFAULT_HYPOTHESIS_KEYS)
    poses = torch.stack(
        [
            load_hypothesis_poses(Path(scene_dir), hypothesis_keys)
            for scene_dir in directories
        ],
        dim=0,
    )
    options = {key: value for key, value in cfg.items() if key != "hypothesis_keys"}
    return pose_consensus(poses, **options)


__all__ = [
    "load_hypothesis_poses",
    "wrap_angle",
    "pairwise_pose_distance",
    "pose_consensus",
    "pose_consensus_from_scene_dirs",
]

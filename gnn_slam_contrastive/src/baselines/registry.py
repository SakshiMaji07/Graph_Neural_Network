"""Registry and configuration adapters for hypothesis-only baselines."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Callable

import torch
from torch import Tensor

from src.baselines.feature_stats_consensus import (
    FeatureScaler,
    feature_stats_consensus,
)
from src.baselines.pose_consensus import pose_consensus
from src.baselines.random_selection import random_select
from src.data.graph_schema import GraphData
from src.selection.consensus import ConsensusResult

BaselineCallable = Callable[
    [Any, Mapping[str, Any] | None, Mapping[str, Any] | None],
    ConsensusResult,
]


def _reject_ground_truth(value: Any, seen: set[int] | None = None) -> None:
    """Reject GT paths or mappings anywhere in nested call arguments."""
    if isinstance(value, Path):
        if value.name.lower() == "gt.npz":
            raise ValueError(f"Ground-truth path is not a valid baseline input: {value}")
        return
    if isinstance(value, Mapping):
        if any(isinstance(key, str) and key.lower() == "gt" for key in value):
            raise ValueError("Ground-truth data ('gt' key) is not a valid baseline input.")
        visited = set() if seen is None else seen
        identity = id(value)
        if identity in visited:
            return
        visited.add(identity)
        for key, item in value.items():
            _reject_ground_truth(key, visited)
            _reject_ground_truth(item, visited)
        return
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        visited = set() if seen is None else seen
        identity = id(value)
        if identity in visited:
            return
        visited.add(identity)
        for item in value:
            _reject_ground_truth(item, visited)


def _call_config(cfg: Mapping[str, Any] | None, method: str) -> dict[str, Any]:
    config = {} if cfg is None else dict(cfg)
    baselines = config.get("baselines", config)
    if not isinstance(baselines, Mapping):
        raise TypeError("cfg['baselines'] must be a mapping.")
    options = dict(baselines)
    named_options = baselines.get(method)
    if isinstance(named_options, Mapping):
        options.update(named_options)
    consensus = config.get("consensus")
    if isinstance(consensus, Mapping):
        for key in ("metric", "aggregation"):
            if key not in options and key in consensus:
                options[key] = consensus[key]
    experiment = config.get("experiment")
    reproducibility = config.get("reproducibility")
    if "base_seed" not in options:
        if isinstance(reproducibility, Mapping) and "seed" in reproducibility:
            options["base_seed"] = reproducibility["seed"]
        elif isinstance(experiment, Mapping) and "seed" in experiment:
            options["base_seed"] = experiment["seed"]
    return options


def _graph_scenes(value: Any) -> list[list[GraphData]]:
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        items = list(value)
        if items and all(isinstance(item, GraphData) for item in items):
            return [items]
        scenes: list[list[GraphData]] = []
        for scene in items:
            if not isinstance(scene, Sequence) or isinstance(scene, (str, bytes)):
                raise TypeError("Graph batches must be sequences of hypothesis graphs.")
            hypotheses = list(scene)
            if not hypotheses or not all(isinstance(item, GraphData) for item in hypotheses):
                raise TypeError("Each graph scene must contain GraphData hypotheses.")
            scenes.append(hypotheses)
        if scenes:
            return scenes
    raise TypeError(
        "Expected a GraphData hypothesis sequence or a batch of such sequences."
    )


def _merge_results(results: Sequence[ConsensusResult]) -> ConsensusResult:
    if not results:
        raise ValueError("Cannot combine an empty set of baseline results.")
    hypothesis_counts = {int(result.scores.size(1)) for result in results}
    if len(hypothesis_counts) != 1:
        raise ValueError("All scenes in a baseline batch must have the same K.")
    return ConsensusResult(
        distances=torch.cat([result.distances for result in results], dim=0),
        scores=torch.cat([result.scores for result in results], dim=0),
        selected=torch.cat([result.selected for result in results], dim=0),
        ranking=torch.cat([result.ranking for result in results], dim=0),
        margin=torch.cat([result.margin for result in results], dim=0),
        tie_mask=torch.cat([result.tie_mask for result in results], dim=0),
    )


def _feature_stats(
    scene_batch_or_poses: Any,
    cfg: Mapping[str, Any] | None,
    context: Mapping[str, Any] | None,
    *,
    mode: str,
) -> ConsensusResult:
    _reject_ground_truth((scene_batch_or_poses, cfg, context))
    options = _call_config(cfg, f"feature_stats_{mode}")
    scaler = options.get(
        "_feature_scaler",
        options.get(
            "scaler",
            cfg.get("_feature_scaler") if isinstance(cfg, Mapping) else None,
        ),
    )
    if mode == "global" and not isinstance(scaler, FeatureScaler):
        raise ValueError("feature_stats_global requires a train-fitted FeatureScaler.")
    if isinstance(scene_batch_or_poses, Tensor):
        return feature_stats_consensus(
            scene_batch_or_poses,
            scaler=scaler,
            mode=mode,  # type: ignore[arg-type]
            metric=options.get("metric", "euclidean"),
            aggregation=options.get("aggregation", "mean"),
        )
    scenes = _graph_scenes(scene_batch_or_poses)
    return _merge_results(
        [
            feature_stats_consensus(
                hypotheses,
                scaler=scaler,
                mode=mode,  # type: ignore[arg-type]
                metric=options.get("metric", "euclidean"),
                aggregation=options.get("aggregation", "mean"),
            )
            for hypotheses in scenes
        ]
    )


def _feature_stats_global(
    scene_batch_or_poses: Any,
    cfg: Mapping[str, Any] | None = None,
    context: Mapping[str, Any] | None = None,
) -> ConsensusResult:
    """Run structural consensus with the training-fitted global scaler."""
    return _feature_stats(
        scene_batch_or_poses,
        cfg,
        context,
        mode="global",
    )


def _feature_stats_scene(
    scene_batch_or_poses: Any,
    cfg: Mapping[str, Any] | None = None,
    context: Mapping[str, Any] | None = None,
) -> ConsensusResult:
    """Run structural consensus with per-scene descriptor standardization."""
    return _feature_stats(
        scene_batch_or_poses,
        cfg,
        context,
        mode="per_scene",
    )


def _pose_consensus(
    scene_batch_or_poses: Any,
    cfg: Mapping[str, Any] | None = None,
    context: Mapping[str, Any] | None = None,
) -> ConsensusResult:
    """Run pose consensus on a single or batched ``(x, y, theta)`` tensor."""
    _reject_ground_truth((scene_batch_or_poses, cfg, context))
    options = _call_config(cfg, "pose_consensus")
    if not isinstance(scene_batch_or_poses, Tensor):
        if (
            isinstance(scene_batch_or_poses, Sequence)
            and scene_batch_or_poses
            and all(isinstance(item, Tensor) for item in scene_batch_or_poses)
        ):
            scene_batch_or_poses = torch.stack(list(scene_batch_or_poses))
        else:
            try:
                scene_batch_or_poses = torch.as_tensor(scene_batch_or_poses)
            except (TypeError, ValueError) as error:
                raise TypeError("Pose inputs must be a tensor shaped [K, 3] or [B, K, 3].") from error
    poses = scene_batch_or_poses
    if poses.ndim == 2:
        poses = poses.unsqueeze(0)
    if poses.ndim != 3 or poses.size(-1) != 3:
        raise ValueError(f"Pose inputs must have shape [K, 3] or [B, K, 3], got {tuple(poses.shape)}.")

    pose_options = {
        "combine": options.get(
            "pose_combine",
            options.get("combine", "normalized_quadrature"),
        ),
        "alpha": options.get("pose_alpha", options.get("alpha", 1.0)),
        "beta": options.get("pose_beta", options.get("beta", 1.0)),
        "sigma_t": options.get("pose_sigma_t", options.get("sigma_t", 1.0)),
        "sigma_r": options.get("pose_sigma_r", options.get("sigma_r", 1.0)),
        "aggregation": options.get("aggregation", "mean"),
    }
    return pose_consensus(poses, **pose_options)


def _random(
    scene_batch_or_poses: Any,
    cfg: Mapping[str, Any] | None = None,
    context: Mapping[str, Any] | None = None,
) -> ConsensusResult:
    """Return seeded random scores for the scene/hypothesis dimensions."""
    _reject_ground_truth((scene_batch_or_poses, cfg, context))
    options = _call_config(cfg, "random")
    call_context = {} if context is None else context
    if isinstance(scene_batch_or_poses, Tensor):
        if scene_batch_or_poses.ndim == 2:
            num_scenes, K = 1, int(scene_batch_or_poses.size(0))
        elif scene_batch_or_poses.ndim >= 3:
            num_scenes, K = (
                int(scene_batch_or_poses.size(0)),
                int(scene_batch_or_poses.size(1)),
            )
        else:
            raise ValueError("Tensor input must have shape [K, D] or [B, K, D].")
    else:
        scenes = _graph_scenes(scene_batch_or_poses)
        num_scenes = len(scenes)
        counts = {len(scene) for scene in scenes}
        if len(counts) != 1:
            raise ValueError("All scenes in a random baseline batch must have the same K.")
        K = counts.pop()
    base_seed = int(options.get("base_seed", options.get("seed", 0)))
    run_idx = int(call_context.get("run_idx", options.get("run_idx", 0)))
    return random_select(
        num_scenes,
        K,
        base_seed=base_seed,
        run_idx=run_idx,
    )


BASELINES: dict[str, BaselineCallable] = {
    "random": _random,
    "feature_stats_global": _feature_stats_global,
    "feature_stats_scene": _feature_stats_scene,
    "pose_consensus": _pose_consensus,
}


def build_baselines(
    cfg: Mapping[str, Any],
    scaler: FeatureScaler | None,
) -> dict[str, BaselineCallable]:
    """Build baseline callables with the configuration and scaler captured."""
    if not isinstance(cfg, Mapping):
        raise TypeError("cfg must be a mapping.")
    _reject_ground_truth(cfg)
    defaults = dict(cfg)
    if scaler is not None:
        defaults["_feature_scaler"] = scaler
    configured: dict[str, BaselineCallable] = {}
    for name, baseline in BASELINES.items():
        configured[name] = _configured_callable(baseline, defaults)
    return configured


def _configured_callable(
    baseline: BaselineCallable,
    defaults: Mapping[str, Any],
) -> BaselineCallable:
    """Capture defaults while retaining the public three-argument signature."""
    def run(
        scene_batch_or_poses: Any,
        call_cfg: Mapping[str, Any] | None = None,
        context: Mapping[str, Any] | None = None,
    ) -> ConsensusResult:
        merged = dict(defaults)
        if call_cfg is not None:
            for key, value in call_cfg.items():
                if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
                    merged[key] = {**merged[key], **value}
                else:
                    merged[key] = value
        _reject_ground_truth((scene_batch_or_poses, merged, context))
        return baseline(scene_batch_or_poses, merged, context)

    return run


__all__ = ["BASELINES", "build_baselines", "BaselineCallable"]

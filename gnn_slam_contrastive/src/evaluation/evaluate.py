"""Evaluate contrastive graph embeddings with multi-hypothesis consensus."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch_geometric.data import Batch

from src.baselines.feature_stats_consensus import FeatureScaler, feature_stats_consensus
from src.baselines.pose_consensus import load_hypothesis_poses, pose_consensus
from src.baselines.random_selection import (
    empirical_random_runs,
    expected_random_metrics,
    random_select,
)
from src.data.hypothesis_dataset import SceneDataset, discover_scenes
from src.data.preprocessing import similarity_targets_from_metadata
from src.evaluation.diagnostics import (
    collapse_stats,
    dispersion_vs_spread_corr,
    failure_cases,
    medoid_vs_best_confusion,
)
from src.evaluation.metrics import (
    bootstrap_ci,
    per_scene_correct,
    per_position_selection_counts,
    rank_of_best,
    spearman_rank_correlation,
    top_k_accuracy,
)
from src.models.contrastive_gnn import GraphContrastiveModel
from src.selection.consensus import (
    ConsensusResult,
    consensus_select,
    result_from_scores,
)

K_HYPOTHESES = 5
METHODS = (
    "gnn",
    "random",
    "feature_stats_global",
    "feature_stats_scene",
    "pose_consensus",
)
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def set_deterministic(seed: int = 0) -> None:
    """Set random seeds used by evaluation and deterministic backend options."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a JSON or YAML configuration mapping."""
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    if config_path.suffix.lower() == ".json":
        with config_path.open("r", encoding="utf-8") as handle:
            config = json.load(handle)
    else:
        try:
            import yaml
        except ImportError as error:  # pragma: no cover - environment dependent
            raise ImportError("PyYAML is required to read YAML config files.") from error
        with config_path.open("r", encoding="utf-8") as handle:
            config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Configuration must contain a mapping: {config_path}")
    return config


def _mapping(config: dict[str, Any], key: str) -> dict[str, Any]:
    value = config.get(key, {})
    if not isinstance(value, dict):
        raise ValueError(f"Configuration section '{key}' must be a mapping.")
    return value


def _resolve_path(path: str | Path) -> Path:
    """Resolve paths relative to the project root unless already absolute."""
    candidate = Path(path).expanduser()
    return candidate.resolve() if candidate.is_absolute() else (PROJECT_ROOT / candidate).resolve()


def load_model(
    checkpoint_path: str | Path,
    config: dict[str, Any],
    device: torch.device,
) -> GraphContrastiveModel:
    """Load the pooled-representation model from a trainer checkpoint."""
    checkpoint_file = Path(checkpoint_path)
    if not checkpoint_file.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_file}")
    checkpoint = torch.load(
        checkpoint_file,
        map_location=device,
        weights_only=False,
    )
    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint must contain a mapping.")
    state_dict = checkpoint.get("model_state", checkpoint.get("model_state_dict"))
    if state_dict is None:
        raise ValueError("Checkpoint does not contain model_state.")
    checkpoint_config = checkpoint.get("config")
    effective_config = checkpoint_config if isinstance(checkpoint_config, dict) else config
    model = GraphContrastiveModel(effective_config)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def _read_test_targets(
    scene_dir: Path,
    sigma_translation: float,
    sigma_rotation: float,
) -> np.ndarray:
    """Read test-only pose metadata and derive five GT similarity targets."""
    metadata_path = scene_dir / "metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Scene metadata file not found: {metadata_path}")
    with metadata_path.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    if not isinstance(metadata, dict):
        raise ValueError(f"Scene metadata must be a JSON object: {metadata_path}")
    targets = np.asarray(
        similarity_targets_from_metadata(
            metadata,
            sigma_translation=sigma_translation,
            sigma_rotation=sigma_rotation,
        ),
        dtype=np.float64,
    )
    if targets.shape != (K_HYPOTHESES,):
        raise ValueError(
            f"Expected {K_HYPOTHESES} targets for {scene_dir.name}, got {targets.shape}."
        )
    if not np.isfinite(targets).all() or np.any((targets < 0.0) | (targets > 1.0)):
        raise ValueError(f"Targets for {scene_dir.name} must be finite values in [0, 1].")
    return targets


def _per_scene_spearman(targets: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Compute one higher-is-better Spearman correlation per scene."""
    if targets.shape != scores.shape or targets.ndim != 2:
        raise ValueError("targets and scores must have matching [scenes, hypotheses] shapes.")
    return np.asarray(
        [
            spearman_rank_correlation(target_row, score_row)
            for target_row, score_row in zip(targets, scores)
        ],
        dtype=np.float64,
    )


def _mean_defined(values: np.ndarray) -> float:
    """Average finite metric values, returning NaN if all are undefined."""
    finite_values = values[np.isfinite(values)]
    return float(finite_values.mean()) if finite_values.size else float("nan")


@dataclass
class SelectionLayerOutput:
    """Selections and per-scene selection-stage timings in scene order."""

    results: dict[str, ConsensusResult]
    timing_ms: dict[str, dict[str, np.ndarray]]
    embeddings: torch.Tensor | None


def _stack_results(results: Sequence[ConsensusResult]) -> ConsensusResult:
    """Combine one-scene results without changing their order."""
    if not results:
        raise ValueError("Cannot combine an empty selection result list.")
    return ConsensusResult(
        distances=torch.cat([result.distances for result in results], dim=0),
        scores=torch.cat([result.scores for result in results], dim=0),
        selected=torch.cat([result.selected for result in results], dim=0),
        ranking=torch.cat([result.ranking for result in results], dim=0),
        margin=torch.cat([result.margin for result in results], dim=0),
        tie_mask=torch.cat([result.tie_mask for result in results], dim=0),
    )


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def run_selection_layer(
    scene_ids: Sequence[str],
    hypotheses_by_scene: Sequence[Sequence[Any]],
    methods: Sequence[str],
    *,
    model: GraphContrastiveModel | None,
    device: torch.device,
    seed: int,
    feature_scaler: FeatureScaler | None,
    pose_inputs: Sequence[torch.Tensor] | None,
    consensus_metric: str,
    aggregation: str,
    pose_combine: str,
    pose_sigma_t: float,
    pose_sigma_r: float,
    pose_alpha: float,
    pose_beta: float,
    feature_metric: str = "euclidean",
    feature_aggregation: str = "mean",
) -> SelectionLayerOutput:
    """Select hypotheses without accessing targets or ground-truth values."""
    scene_count = len(scene_ids)
    if scene_count == 0 or len(hypotheses_by_scene) != scene_count:
        raise ValueError("scene_ids and hypotheses_by_scene must be non-empty and aligned.")
    method_names = list(methods)
    if not method_names or len(set(method_names)) != len(method_names):
        raise ValueError("methods must be a non-empty sequence without duplicates.")
    unknown_methods = sorted(set(method_names) - set(METHODS))
    if unknown_methods:
        raise ValueError(f"Unknown evaluation method(s): {unknown_methods}.")
    if "gnn" in method_names and model is None:
        raise ValueError("The gnn method requires a loaded model.")
    if "feature_stats_global" in method_names and feature_scaler is None:
        raise ValueError("feature_stats_global requires a train-fitted feature scaler.")
    if "pose_consensus" in method_names and (
        pose_inputs is None or len(pose_inputs) != scene_count
    ):
        raise ValueError("pose_consensus requires one preloaded pose tensor per scene.")
    for scene_id, hypotheses in zip(scene_ids, hypotheses_by_scene):
        if len(hypotheses) != K_HYPOTHESES:
            raise ValueError(
                f"Scene {scene_id!r} must contain {K_HYPOTHESES} hypotheses."
            )

    results: dict[str, ConsensusResult] = {}
    timings: dict[str, dict[str, np.ndarray]] = {}
    all_embeddings: list[torch.Tensor] = []

    for method in method_names:
        scene_results: list[ConsensusResult] = []
        if method == "gnn":
            assert model is not None
            embedding_times = np.empty(scene_count, dtype=np.float64)
            consensus_times = np.empty(scene_count, dtype=np.float64)
            model.eval()
            with torch.no_grad():
                for scene_index, hypotheses in enumerate(hypotheses_by_scene):
                    graph_batch = Batch.from_data_list(list(hypotheses))
                    _synchronize(device)
                    start = time.perf_counter()
                    graph_batch = graph_batch.to(device)
                    embedding = model.embed(graph_batch)
                    _synchronize(device)
                    embedding_times[scene_index] = (
                        time.perf_counter() - start
                    ) * 1000.0
                    all_embeddings.append(embedding.detach().cpu().unsqueeze(0))

                    start = time.perf_counter()
                    result = consensus_select(
                        embedding.unsqueeze(0),
                        metric=consensus_metric,  # type: ignore[arg-type]
                        aggregation=aggregation,  # type: ignore[arg-type]
                    )
                    _synchronize(device)
                    consensus_times[scene_index] = (
                        time.perf_counter() - start
                    ) * 1000.0
                    scene_results.append(result)
            total_times = embedding_times + consensus_times
            timings[method] = {
                "ms_per_scene": total_times,
                "embedding_ms_per_scene": embedding_times,
                "consensus_ms_per_scene": consensus_times,
            }
        elif method == "random":
            start = time.perf_counter()
            random_result = random_select(
                scene_count,
                K_HYPOTHESES,
                base_seed=seed,
                run_idx=0,
            )
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            random_times = np.full(scene_count, elapsed_ms / scene_count)
            for scene_index in range(scene_count):
                scene_results.append(
                    ConsensusResult(
                        distances=random_result.distances[scene_index : scene_index + 1],
                        scores=random_result.scores[scene_index : scene_index + 1],
                        selected=random_result.selected[scene_index : scene_index + 1],
                        ranking=random_result.ranking[scene_index : scene_index + 1],
                        margin=random_result.margin[scene_index : scene_index + 1],
                        tie_mask=random_result.tie_mask[scene_index : scene_index + 1],
                    )
                )
            timings[method] = {"ms_per_scene": random_times}
        elif method in {"feature_stats_global", "feature_stats_scene"}:
            mode = "global" if method == "feature_stats_global" else "per_scene"
            feature_times = np.empty(scene_count, dtype=np.float64)
            for scene_index, hypotheses in enumerate(hypotheses_by_scene):
                start = time.perf_counter()
                result = feature_stats_consensus(
                    hypotheses,
                    scaler=feature_scaler,
                    mode=mode,  # type: ignore[arg-type]
                    metric=feature_metric,  # type: ignore[arg-type]
                    aggregation=feature_aggregation,  # type: ignore[arg-type]
                )
                feature_times[scene_index] = (time.perf_counter() - start) * 1000.0
                scene_results.append(result)
            timings[method] = {"ms_per_scene": feature_times}
        else:
            assert pose_inputs is not None
            pose_times = np.empty(scene_count, dtype=np.float64)
            for scene_index, poses in enumerate(pose_inputs):
                start = time.perf_counter()
                result = pose_consensus(
                    poses.unsqueeze(0),
                    combine=pose_combine,
                    sigma_t=pose_sigma_t,
                    sigma_r=pose_sigma_r,
                    alpha=pose_alpha,
                    beta=pose_beta,
                    aggregation=aggregation,  # type: ignore[arg-type]
                )
                pose_times[scene_index] = (time.perf_counter() - start) * 1000.0
                scene_results.append(result)
            timings[method] = {"ms_per_scene": pose_times}
        results[method] = _stack_results(scene_results)

    for method, result in results.items():
        expected_shape = (scene_count, K_HYPOTHESES)
        if tuple(result.scores.shape) != expected_shape:
            raise RuntimeError(
                f"Method {method!r} returned scores with shape "
                f"{tuple(result.scores.shape)}, expected {expected_shape}."
            )
    embeddings = torch.cat(all_embeddings, dim=0) if all_embeddings else None
    return SelectionLayerOutput(results, timings, embeddings)


def _bootstrap_scene_means(
    per_scene_values: np.ndarray,
    n_boot: int,
    alpha: float,
    seed: int,
) -> tuple[float, float, float]:
    """Bootstrap bounded per-scene averages, including random-run fractions."""
    values = np.asarray(per_scene_values, dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("per_scene_values must be a non-empty one-dimensional array.")
    if not np.isfinite(values).all() or np.any((values < 0.0) | (values > 1.0)):
        raise ValueError("per_scene_values must be finite and in [0, 1].")
    if np.all(np.isin(values, (0.0, 1.0))):
        return bootstrap_ci(values, n_boot=n_boot, alpha=alpha, seed=seed)

    generator = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=np.float64)
    for iteration in range(n_boot):
        sample = generator.integers(0, values.size, size=values.size)
        means[iteration] = values[sample].mean()
    low, high = np.quantile(means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(values.mean()), float(low), float(high)


def _metric_summary(
    targets: np.ndarray,
    selected: np.ndarray,
    higher_is_better_scores: np.ndarray,
    tie_mask: np.ndarray,
    n_boot: int,
    alpha: float,
    seed: int,
    *,
    selection_runs: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute scene-level selection, rank, tie, and position metrics."""
    target_best = np.argmax(targets, axis=1)
    if selection_runs is None:
        correct_fraction = per_scene_correct(selected, target_best).astype(np.float64)
        accuracy, ci_low, ci_high = _bootstrap_scene_means(
            correct_fraction,
            n_boot=n_boot,
            alpha=alpha,
            seed=seed,
        )
    else:
        if selection_runs.ndim != 2 or selection_runs.shape[1] != targets.shape[0]:
            raise ValueError("selection_runs must have shape [runs, scenes].")
        run_correct = selection_runs == target_best[None, :]
        correct_fraction = run_correct.mean(axis=0)
        accuracy, ci_low, ci_high = _bootstrap_scene_means(
            correct_fraction,
            n_boot=n_boot,
            alpha=alpha,
            seed=seed,
        )

    ranks = rank_of_best(higher_is_better_scores, target_best)
    spearman = _mean_defined(
        _per_scene_spearman(targets, higher_is_better_scores)
    )
    if selection_runs is None:
        counts = per_position_selection_counts(selected, K_HYPOTHESES)
    else:
        counts = per_position_selection_counts(
            selection_runs.reshape(-1),
            K_HYPOTHESES,
        )
    return {
        "top1_accuracy": accuracy,
        "top1_ci": [ci_low, ci_high],
        "top2_accuracy": top_k_accuracy(higher_is_better_scores, target_best, 2),
        "mean_rank_of_target_best": float(ranks.mean()),
        "mean_per_scene_spearman": spearman,
        "tie_rate": float(np.asarray(tie_mask, dtype=np.float64).mean()),
        "per_position_selection_counts": counts.tolist(),
        "per_scene_correct": correct_fraction,
    }


def _target_tie_details(targets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return lowest-index best targets and a mask of every tied maximum."""
    if targets.ndim != 2 or targets.shape[1] != K_HYPOTHESES:
        raise ValueError(f"targets must have shape [scenes, {K_HYPOTHESES}].")
    target_best = np.argmax(targets, axis=1)
    maxima = targets.max(axis=1, keepdims=True)
    tied_best = np.isclose(targets, maxima, rtol=1e-9, atol=1e-12)
    return target_best, tied_best


def _scaler_sha256(path: str | Path | None) -> str | None:
    """Hash the exact scaler file used for global feature standardization."""
    if path is None:
        return None
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def evaluate_selection_layer(
    scene_ids: Sequence[str],
    scene_dirs: Sequence[Path],
    selection: SelectionLayerOutput,
    output_dir: str | Path,
    *,
    sigma_translation: float,
    sigma_rotation: float,
    seed: int,
    random_runs: int,
    n_boot: int,
    alpha: float,
    methods: Sequence[str],
    config_snapshot: dict[str, Any] | None,
    feature_scaler: FeatureScaler | None,
    scaler_path: str | Path | None,
) -> dict[str, Any]:
    """Evaluate precomputed selections against test-only targets and write outputs."""
    if len(scene_ids) == 0 or len(scene_ids) != len(scene_dirs):
        raise ValueError("scene_ids and scene_dirs must be non-empty and aligned.")
    if random_runs <= 0 or n_boot <= 0 or not 0.0 < alpha < 1.0:
        raise ValueError("random_runs and n_boot must be positive; alpha must be in (0, 1).")
    if set(selection.results) != set(methods):
        raise ValueError("Selection results do not match the requested methods.")

    targets = np.stack(
        [
            _read_test_targets(
                scene_dir,
                sigma_translation=sigma_translation,
                sigma_rotation=sigma_rotation,
            )
            for scene_dir in scene_dirs
        ]
    )
    target_best, tied_best_mask = _target_tie_details(targets)
    target_tie_count = tied_best_mask.sum(axis=1)

    results = dict(selection.results)
    random_run_selections: np.ndarray | None = None
    random_run_scores: list[np.ndarray] = []
    if "random" in results:
        random_run_selections = np.empty((random_runs, len(scene_ids)), dtype=np.int64)
        for run_index in range(random_runs):
            random_result = random_select(
                len(scene_ids),
                K_HYPOTHESES,
                base_seed=seed,
                run_idx=run_index,
            )
            random_run_selections[run_index] = random_result.selected.cpu().numpy()
            random_run_scores.append(random_result.scores.cpu().numpy())

    oracle = result_from_scores(torch.as_tensor(-targets, dtype=torch.float32))
    results["oracle"] = oracle
    anti_source = "gnn" if "gnn" in methods else methods[0]
    anti_selector = result_from_scores(-selection.results[anti_source].scores.detach().cpu())
    results["anti_selector"] = anti_selector

    timings = {
        method: {
            key: np.asarray(values, dtype=np.float64)
            for key, values in method_timings.items()
        }
        for method, method_timings in selection.timing_ms.items()
    }
    timings["oracle"] = {"ms_per_scene": np.zeros(len(scene_ids), dtype=np.float64)}
    timings["anti_selector"] = {
        "ms_per_scene": np.zeros(len(scene_ids), dtype=np.float64)
    }

    summaries: dict[str, Any] = {}
    details: dict[str, dict[str, np.ndarray]] = {}
    for method, result in results.items():
        selected = result.selected.detach().cpu().numpy().astype(np.int64)
        lower_is_better = result.scores.detach().cpu().numpy()
        higher_is_better = -lower_is_better
        exact_correct = per_scene_correct(selected, target_best)
        correct_any_tied = tied_best_mask[
            np.arange(len(scene_ids)), selected
        ]
        ranks = rank_of_best(higher_is_better, target_best)
        summary = _metric_summary(
            targets,
            selected,
            higher_is_better,
            result.tie_mask.detach().cpu().numpy(),
            n_boot=n_boot,
            alpha=alpha,
            seed=seed,
            selection_runs=(
                random_run_selections if method == "random" else None
            ),
        )
        any_tied_fraction = correct_any_tied.astype(np.float64)
        if method == "random" and random_run_selections is not None:
            any_tied_fraction = tied_best_mask[
                np.arange(len(scene_ids))[None, :],
                random_run_selections,
            ].mean(axis=0)
        any_tied_mean, any_tied_low, any_tied_high = _bootstrap_scene_means(
            any_tied_fraction,
            n_boot=n_boot,
            alpha=alpha,
            seed=seed + 1,
        )
        summary["top1_any_tied_accuracy"] = any_tied_mean
        summary["top1_any_tied_ci"] = [any_tied_low, any_tied_high]
        summary["target_best_tie_scene_count"] = int(
            np.count_nonzero(target_tie_count > 1)
        )
        summary["mean_ms_per_scene"] = float(
            timings[method]["ms_per_scene"].mean()
        )

        if method == "random":
            run_rank_values: list[np.ndarray] = []
            run_top2: list[float] = []
            run_spearman: list[float] = []
            for scores in random_run_scores:
                higher_scores = -scores
                run_rank_values.append(rank_of_best(higher_scores, target_best))
                run_top2.append(top_k_accuracy(higher_scores, target_best, 2))
                run_spearman.extend(
                    _per_scene_spearman(targets, higher_scores).tolist()
                )
            summary["top1_accuracy"] = float(
                (random_run_selections == target_best[None, :]).mean()
            )
            summary["top2_accuracy"] = float(np.mean(run_top2))
            summary["mean_rank_of_target_best"] = float(
                np.concatenate(run_rank_values).mean()
            )
            summary["mean_per_scene_spearman"] = _mean_defined(
                np.asarray(run_spearman, dtype=np.float64)
            )
            summary["analytic_random_metrics"] = expected_random_metrics(K_HYPOTHESES)
            summary["empirical_random_runs"] = empirical_random_runs(
                len(scene_ids),
                K_HYPOTHESES,
                base_seed=seed,
                n_runs=random_runs,
                target_best=target_best,
            )
        summaries[method] = summary
        details[method] = {
            "correct": exact_correct,
            "correct_any_tied": correct_any_tied,
            "rank_of_best": ranks,
        }

    output_directory = Path(output_dir)
    output_directory.mkdir(parents=True, exist_ok=True)
    _write_per_scene_csv(
        output_directory / "per_scene_results.csv",
        scene_ids,
        targets,
        target_best,
        target_tie_count,
        results,
        details,
        timings,
    )

    diagnostics: dict[str, Any] = {}
    if selection.embeddings is not None:
        embeddings = selection.embeddings
        diagnostics["collapse_stats"] = collapse_stats(embeddings)
        diagnostics["dispersion_vs_spread_corr"] = dispersion_vs_spread_corr(
            embeddings,
            torch.as_tensor(targets, dtype=torch.float32),
        )
        diagnostics["confusion_matrices"] = {
            method: medoid_vs_best_confusion(
                result.selected.cpu().numpy(),
                target_best,
                K_HYPOTHESES,
            ).tolist()
            for method, result in selection.results.items()
        }
        diagnostics["high_margin_failures"] = {
            method: failure_cases(
                scene_ids,
                result.selected.cpu().numpy(),
                target_best,
                result.margin.cpu().numpy(),
            )
            for method, result in selection.results.items()
        }

    feature_names = feature_scaler.feature_names if feature_scaler is not None else []
    metrics_payload = {
        "num_scenes": len(scene_ids),
        "num_hypotheses": K_HYPOTHESES,
        "methods": list(methods),
        "anti_selector_source": anti_source,
        "target_ties": {
            "scenes_with_ties": int(np.count_nonzero(target_tie_count > 1)),
            "additional_best_hypotheses": int(np.maximum(target_tie_count - 1, 0).sum()),
        },
        "seed": seed,
        "random_runs": random_runs,
        "bootstrap": {"n_boot": n_boot, "alpha": alpha, "seed": seed},
        "scaler_sha256": _scaler_sha256(scaler_path),
        "feature_names": feature_names,
        "config": config_snapshot or {},
        "metrics": summaries,
        "diagnostics": diagnostics,
        "timing_ms_per_scene": timings,
    }
    with (output_directory / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(_json_safe(metrics_payload), handle, indent=2, allow_nan=False)

    status_method = "gnn" if "gnn" in methods else methods[0]
    selected_for_print = results[status_method].selected.cpu().numpy()
    for scene_index, scene_id in enumerate(scene_ids):
        status = "CORRECT" if selected_for_print[scene_index] == target_best[scene_index] else "WRONG"
        print(
            f"{status} | scene_id={scene_id} | "
            f"selected=h{selected_for_print[scene_index] + 1} | "
            f"target_best=h{target_best[scene_index] + 1}"
        )
    _print_summary(summaries, [*methods, "oracle", "anti_selector"])
    print(f"Per-scene results: {output_directory / 'per_scene_results.csv'}")
    print(f"Metrics: {output_directory / 'metrics.json'}")
    return _json_safe(metrics_payload)


def _write_per_scene_csv(
    output_path: Path,
    scene_ids: Sequence[str],
    targets: np.ndarray,
    target_best: np.ndarray,
    target_tie_count: np.ndarray,
    results: dict[str, ConsensusResult],
    details: dict[str, dict[str, np.ndarray]],
    timing_ms: dict[str, dict[str, np.ndarray]],
) -> None:
    """Write target values and selection outputs for every method."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["scene_id"]
    fieldnames.extend(f"target_h{index}" for index in range(1, K_HYPOTHESES + 1))
    fieldnames.extend(("target_best", "target_tie_count"))
    for method in results:
        fieldnames.append(f"selected_{method}")
        fieldnames.extend(
            f"score_{method}_{index}" for index in range(1, K_HYPOTHESES + 1)
        )
        fieldnames.extend(
            (
                f"correct_{method}",
                f"correct_any_tied_{method}",
                f"rank_of_best_{method}",
                f"ms_per_scene_{method}",
            )
        )
        if method == "gnn":
            fieldnames.extend(
                ("embedding_ms_per_scene_gnn", "consensus_ms_per_scene_gnn")
            )

    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for scene_index, scene_id in enumerate(scene_ids):
            row: dict[str, Any] = {
                "scene_id": scene_id,
                "target_best": int(target_best[scene_index]),
                "target_tie_count": int(target_tie_count[scene_index]),
            }
            for hypothesis_index in range(K_HYPOTHESES):
                row[f"target_h{hypothesis_index + 1}"] = float(
                    targets[scene_index, hypothesis_index]
                )
            for method, result in results.items():
                scores = result.scores[scene_index].detach().cpu().numpy()
                row[f"selected_{method}"] = int(
                    result.selected[scene_index].detach().cpu().item()
                )
                for hypothesis_index in range(K_HYPOTHESES):
                    row[f"score_{method}_{hypothesis_index + 1}"] = float(
                        scores[hypothesis_index]
                    )
                row[f"correct_{method}"] = int(
                    details[method]["correct"][scene_index]
                )
                row[f"correct_any_tied_{method}"] = int(
                    details[method]["correct_any_tied"][scene_index]
                )
                row[f"rank_of_best_{method}"] = float(
                    details[method]["rank_of_best"][scene_index]
                )
                row[f"ms_per_scene_{method}"] = float(
                    timing_ms[method]["ms_per_scene"][scene_index]
                )
                if method == "gnn":
                    row["embedding_ms_per_scene_gnn"] = float(
                        timing_ms[method]["embedding_ms_per_scene"][scene_index]
                    )
                    row["consensus_ms_per_scene_gnn"] = float(
                        timing_ms[method]["consensus_ms_per_scene"][scene_index]
                    )
            writer.writerow(row)


def _json_safe(value: Any) -> Any:
    """Convert NumPy values and non-finite floats to strict JSON-compatible values."""
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def evaluate_dataset(
    model: GraphContrastiveModel | None,
    data_dir: str | Path,
    output_dir: str | Path,
    device: torch.device,
    *,
    methods: Sequence[str] = METHODS,
    seed: int = 0,
    random_runs: int = 100,
    n_boot: int = 2000,
    alpha: float = 0.05,
    consensus_metric: str = "cosine",
    aggregation: str = "mean",
    feature_metric: str = "euclidean",
    feature_aggregation: str = "mean",
    sigma_translation: float = 1.0,
    sigma_rotation: float = 1.0,
    pose_combine: str = "normalized_quadrature",
    pose_sigma_t: float | None = None,
    pose_sigma_r: float | None = None,
    pose_alpha: float = 1.0,
    pose_beta: float = 1.0,
    feature_scaler: FeatureScaler | None = None,
    scaler_path: str | Path | None = None,
    config_snapshot: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run hypothesis-only selection first, then evaluate its results against GT."""
    if random_runs <= 0 or n_boot <= 0 or not 0.0 < alpha < 1.0:
        raise ValueError("random_runs and n_boot must be positive; alpha must be in (0, 1).")
    method_names = list(methods)
    if not method_names or len(set(method_names)) != len(method_names):
        raise ValueError("methods must be a non-empty sequence without duplicates.")
    unknown_methods = sorted(set(method_names) - set(METHODS))
    if unknown_methods:
        raise ValueError(f"Unknown evaluation method(s): {unknown_methods}.")
    if "gnn" in method_names and model is None:
        raise ValueError("The gnn method requires a model.")
    if pose_sigma_t is None:
        pose_sigma_t = sigma_translation
    if pose_sigma_r is None:
        pose_sigma_r = sigma_rotation

    set_deterministic(seed)
    records = discover_scenes(Path(data_dir))
    if not records:
        raise ValueError(f"No test scenes found under {data_dir}.")
    scene_ids = [record.scene_id for record in records]
    scene_dirs = [record.scene_dir for record in records]

    # Finish graph loading and hypothesis-pose parsing before measuring selection.
    dataset = SceneDataset(records)
    hypotheses_by_scene = [
        dataset[index]["hypotheses"] for index in range(len(dataset))
    ]
    pose_inputs = (
        [load_hypothesis_poses(scene_dir) for scene_dir in scene_dirs]
        if "pose_consensus" in method_names
        else None
    )
    selection = run_selection_layer(
        scene_ids,
        hypotheses_by_scene,
        method_names,
        model=model,
        device=device,
        seed=seed,
        feature_scaler=feature_scaler,
        pose_inputs=pose_inputs,
        consensus_metric=consensus_metric,
        aggregation=aggregation,
        pose_combine=pose_combine,
        pose_sigma_t=pose_sigma_t,
        pose_sigma_r=pose_sigma_r,
        pose_alpha=pose_alpha,
        pose_beta=pose_beta,
        feature_metric=feature_metric,
        feature_aggregation=feature_aggregation,
    )
    return evaluate_selection_layer(
        scene_ids,
        scene_dirs,
        selection,
        output_dir,
        sigma_translation=sigma_translation,
        sigma_rotation=sigma_rotation,
        seed=seed,
        random_runs=random_runs,
        n_boot=n_boot,
        alpha=alpha,
        methods=method_names,
        config_snapshot=config_snapshot,
        feature_scaler=feature_scaler,
        scaler_path=scaler_path,
    )


def _print_summary(summaries: dict[str, Any], methods: Sequence[str]) -> None:
    """Print a compact comparison table for available methods and sanity rows."""
    print("\nMethod                 Top-1 [95% CI]          Top-2   Mean rank   Spearman   Tie   ms/scene")
    for method in methods:
        result = summaries[method]
        low, high = result["top1_ci"]
        print(
            f"{method:22s} "
            f"{result['top1_accuracy']:.3f} [{low:.3f}, {high:.3f}]   "
            f"{result['top2_accuracy']:.3f}   "
            f"{result['mean_rank_of_target_best']:.3f}      "
            f"{result['mean_per_scene_spearman']:.3f}      "
            f"{result['tie_rate']:.3f}   "
            f"{result['mean_ms_per_scene']:.3f}"
        )
        print(
            f"  any tied target best: {result['top1_any_tied_accuracy']:.3f}; "
            f"95% CI [{result['top1_any_tied_ci'][0]:.3f}, "
            f"{result['top1_any_tied_ci'][1]:.3f}]"
        )
        if "analytic_random_metrics" in result:
            analytic = result["analytic_random_metrics"]
            empirical = result["empirical_random_runs"]
            print(
                f"  random analytic top1/top2="
                f"{analytic['top1']:.3f}/{analytic['top2']:.3f}; "
                f"empirical top1={empirical['top1_mean']:.3f}"
                f"+/-{empirical['top1_std']:.3f}"
            )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse evaluation CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Evaluate contrastive embeddings for hypothesis consensus."
    )
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--out", "--output", dest="output", type=Path, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--methods", nargs="+", default=["all"])
    parser.add_argument("--baselines-only", action="store_true")
    parser.add_argument(
        "--scaler",
        "--feature-scaler",
        dest="feature_scaler",
        type=Path,
        default=None,
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Load model/configuration and run the test evaluation pipeline."""
    arguments = parse_args(argv)
    config = load_config(arguments.config)
    evaluation_config = _mapping(config, "evaluation")
    data_config = _mapping(config, "data")
    paths_config = _mapping(config, "paths")
    consensus_config = _mapping(config, "consensus")
    baselines_config = _mapping(config, "baselines")
    if int(data_config.get("num_hypotheses", K_HYPOTHESES)) != K_HYPOTHESES:
        raise ValueError(
            f"data.num_hypotheses must be {K_HYPOTHESES} for this evaluator."
        )
    requested_methods = [
        method
        for value in arguments.methods
        for method in str(value).split(",")
        if method
    ]
    if requested_methods == ["all"]:
        methods = list(METHODS)
    else:
        methods = requested_methods
    if arguments.baselines_only:
        methods = [method for method in methods if method != "gnn"]
    if not methods:
        raise ValueError("No evaluation methods remain after applying --baselines-only.")
    unknown_methods = sorted(set(methods) - set(METHODS))
    if unknown_methods:
        raise ValueError(f"Unknown evaluation method(s): {unknown_methods}.")

    data_dir = arguments.data or data_config.get("test_dir")
    if data_dir is None:
        raise ValueError("Provide --data or configure data.test_dir.")
    output_dir = arguments.output or paths_config.get("results_dir", "results")
    output_dir = _resolve_path(output_dir)
    scaler_path = arguments.feature_scaler or paths_config.get("feature_scaler")
    hardware_config = _mapping(config, "hardware")
    configured_device = arguments.device or hardware_config.get("device", "auto")
    if configured_device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(configured_device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA evaluation was requested, but CUDA is unavailable.")

    reproducibility = _mapping(config, "reproducibility")
    experiment = _mapping(config, "experiment")
    seed = arguments.seed
    if seed is None:
        seed = int(reproducibility.get("seed", experiment.get("seed", 0)))
    model: GraphContrastiveModel | None = None
    if "gnn" in methods:
        checkpoint_path = arguments.checkpoint
        if checkpoint_path is None:
            checkpoint_dir = paths_config.get("checkpoint_dir", "checkpoints")
            checkpoint_path = _resolve_path(checkpoint_dir) / "contrastive_best.pt"
        model = load_model(_resolve_path(checkpoint_path), config, device)

    feature_scaler: FeatureScaler | None = None
    if "feature_stats_global" in methods:
        if scaler_path is None:
            raise ValueError(
                "feature_stats_global requires a train-fitted scaler. "
                "Provide --scaler or configure paths.feature_scaler."
            )
        scaler_path = _resolve_path(scaler_path)
        feature_scaler = FeatureScaler.from_json(scaler_path)
    else:
        scaler_path = None
    target_config = _mapping(config, "similarity_target")
    target_sigma_t = float(target_config.get("sigma_translation", 1.0))
    target_sigma_r = float(target_config.get("sigma_rotation", 1.0))
    metric = str(consensus_config.get("metric", evaluation_config.get("metric", "cosine")))
    aggregation = str(
        consensus_config.get("aggregation", evaluation_config.get("aggregation", "mean"))
    )
    evaluate_dataset(
        model=model,
        data_dir=_resolve_path(data_dir),
        output_dir=output_dir,
        device=device,
        methods=methods,
        seed=seed,
        random_runs=int(
            baselines_config.get(
                "random_runs",
                evaluation_config.get("random_runs", 100),
            )
        ),
        n_boot=int(evaluation_config.get("n_boot", 2000)),
        alpha=float(evaluation_config.get("alpha", 0.05)),
        consensus_metric=metric,
        aggregation=aggregation,
        feature_metric=str(baselines_config.get("feature_metric", "euclidean")),
        feature_aggregation=str(
            baselines_config.get("feature_aggregation", aggregation)
        ),
        sigma_translation=target_sigma_t,
        sigma_rotation=target_sigma_r,
        pose_combine=str(baselines_config.get("pose_combine", "normalized_quadrature")),
        pose_sigma_t=float(
            baselines_config.get(
                "pose_sigma_t",
                evaluation_config.get("pose_sigma_t", target_sigma_t),
            )
        ),
        pose_sigma_r=float(
            baselines_config.get(
                "pose_sigma_r",
                evaluation_config.get("pose_sigma_r", target_sigma_r),
            )
        ),
        pose_alpha=float(baselines_config.get("pose_alpha", 1.0)),
        pose_beta=float(baselines_config.get("pose_beta", 1.0)),
        feature_scaler=feature_scaler,
        scaler_path=scaler_path,
        config_snapshot=config,
    )


if __name__ == "__main__":
    main()

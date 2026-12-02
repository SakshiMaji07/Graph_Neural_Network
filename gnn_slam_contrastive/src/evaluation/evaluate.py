"""Evaluate contrastive graph embeddings with multi-hypothesis consensus."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.baselines.geometric_consensus import (
    feature_stats_consensus,
    load_hypothesis_poses,
    pose_consensus,
)
from src.baselines.random_selection import (
    expected_random_top1,
    random_scores,
    random_select,
)
from src.data.contrastive_collate import collate_scenes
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
    mean_rank_of_best_hypothesis,
    per_position_selection_counts,
    spearman_rank_correlation,
)
from src.models.contrastive_gnn import GraphContrastiveModel
from src.selection.consensus import ConsensusResult, consensus_select

K_HYPOTHESES = 5
METHODS = ("learned", "random", "feature_stats", "pose")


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


def _result_arrays(result: ConsensusResult) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert a one-scene consensus result to CPU NumPy arrays."""
    if result.scores.shape != (1, K_HYPOTHESES):
        raise ValueError(
            "Expected one five-hypothesis consensus result, "
            f"got scores with shape {tuple(result.scores.shape)}."
        )
    return (
        result.scores[0].detach().cpu().numpy(),
        result.selected[0].detach().cpu().numpy(),
        result.margin[0].detach().cpu().numpy(),
        result.tie_mask[0].detach().cpu().numpy(),
    )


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
        per_scene_correct = (selected == target_best).astype(np.float64)
        accuracy, ci_low, ci_high = _bootstrap_scene_means(
            per_scene_correct,
            n_boot=n_boot,
            alpha=alpha,
            seed=seed,
        )
    else:
        if selection_runs.ndim != 2 or selection_runs.shape[1] != targets.shape[0]:
            raise ValueError("selection_runs must have shape [runs, scenes].")
        run_correct = selection_runs == target_best[None, :]
        per_scene_correct = run_correct.mean(axis=0)
        accuracy, ci_low, ci_high = _bootstrap_scene_means(
            per_scene_correct,
            n_boot=n_boot,
            alpha=alpha,
            seed=seed,
        )

    rank = mean_rank_of_best_hypothesis(targets, higher_is_better_scores)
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
        "top1_bootstrap_ci": [ci_low, ci_high],
        "mean_rank_of_target_best": rank,
        "mean_per_scene_spearman": spearman,
        "tie_rate": float(np.asarray(tie_mask, dtype=np.float64).mean()),
        "per_position_selection_counts": counts.tolist(),
        "per_scene_correct": per_scene_correct,
    }


def _write_per_scene_csv(
    output_path: Path,
    scene_ids: list[str],
    targets: np.ndarray,
    target_best: np.ndarray,
    method_scores: dict[str, np.ndarray],
    selections: dict[str, np.ndarray],
    margins: dict[str, np.ndarray],
    tie_masks: dict[str, np.ndarray],
) -> None:
    """Write targets, learned consensus values, and all baseline selections."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["scene_id"]
    fieldnames.extend(f"target_h{index}" for index in range(1, K_HYPOTHESES + 1))
    fieldnames.extend(
        f"consensus_score_h{index}" for index in range(1, K_HYPOTHESES + 1)
    )
    fieldnames.extend(
        ["selected", "target_best", "correct", "margin", "tie"]
    )
    fieldnames.extend(f"selected_{name}" for name in METHODS[1:])

    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for scene_index, scene_id in enumerate(scene_ids):
            learned_selected = int(selections["learned"][scene_index])
            row: dict[str, Any] = {
                "scene_id": scene_id,
                "selected": learned_selected,
                "target_best": int(target_best[scene_index]),
                "correct": int(learned_selected == target_best[scene_index]),
                "margin": float(margins["learned"][scene_index]),
                "tie": int(tie_masks["learned"][scene_index]),
            }
            for hypothesis_index in range(K_HYPOTHESES):
                row[f"target_h{hypothesis_index + 1}"] = float(
                    targets[scene_index, hypothesis_index]
                )
                row[f"consensus_score_h{hypothesis_index + 1}"] = float(
                    method_scores["learned"][scene_index, hypothesis_index]
                )
            for method in METHODS[1:]:
                row[f"selected_{method}"] = int(selections[method][scene_index])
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
    model: GraphContrastiveModel,
    data_dir: str | Path,
    output_dir: str | Path,
    device: torch.device,
    *,
    seed: int = 0,
    batch_size: int = 16,
    num_workers: int = 0,
    random_runs: int = 1000,
    n_boot: int = 2000,
    alpha: float = 0.05,
    consensus_metric: str = "cosine",
    aggregation: str = "mean",
    sigma_translation: float = 1.0,
    sigma_rotation: float = 1.0,
    pose_sigma_t: float | None = None,
    pose_sigma_r: float | None = None,
) -> dict[str, Any]:
    """Evaluate learned and non-learned consensus methods on test scenes.

    Ground-truth-derived values are read here only to compute test targets and
    evaluation diagnostics. Model inputs and all non-learned predictions use
    only hypothesis graphs; the pose baseline reads only hypothesis pose fields.
    """
    if batch_size <= 0 or num_workers < 0 or random_runs <= 0:
        raise ValueError("batch_size and random_runs must be positive; num_workers non-negative.")
    if n_boot <= 0 or not 0.0 < alpha < 1.0:
        raise ValueError("n_boot must be positive and alpha must be in (0, 1).")
    set_deterministic(seed)
    model.eval()

    records = discover_scenes(Path(data_dir))
    if not records:
        raise ValueError(f"No test scenes found under {data_dir}.")
    dataset = SceneDataset(records)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_scenes,
    )

    scene_ids: list[str] = []
    scene_dirs = {record.scene_id: record.scene_dir for record in records}
    learned_score_rows: list[np.ndarray] = []
    learned_selection_rows: list[int] = []
    learned_margins: list[float] = []
    learned_ties: list[bool] = []
    feature_score_rows: list[np.ndarray] = []
    feature_selection_rows: list[int] = []
    feature_margins: list[float] = []
    feature_ties: list[bool] = []
    pose_score_rows: list[np.ndarray] = []
    pose_selection_rows: list[int] = []
    pose_margins: list[float] = []
    pose_ties: list[bool] = []
    target_rows: list[np.ndarray] = []
    embedding_batches: list[torch.Tensor] = []

    actual_pose_sigma_t = sigma_translation if pose_sigma_t is None else pose_sigma_t
    actual_pose_sigma_r = sigma_rotation if pose_sigma_r is None else pose_sigma_r

    with torch.no_grad():
        for batch in loader:
            hypotheses_batch = batch["hypotheses"].to(device)
            hypothesis_count = int(batch["num_hypotheses"])
            if hypothesis_count != K_HYPOTHESES:
                raise ValueError(
                    f"Expected {K_HYPOTHESES} hypotheses per scene, got {hypothesis_count}."
                )
            embeddings = model.embed_scenes(hypotheses_batch, hypothesis_count)
            learned_result = consensus_select(
                embeddings,
                metric=consensus_metric,  # type: ignore[arg-type]
                aggregation=aggregation,  # type: ignore[arg-type]
            )
            graphs = hypotheses_batch.to_data_list()
            scene_batch_ids = batch["scene_ids"]
            if len(graphs) != len(scene_batch_ids) * K_HYPOTHESES:
                raise RuntimeError("Collated graph count does not match scene-major batches.")

            embedding_batches.append(embeddings.detach().cpu())
            for local_index, scene_id in enumerate(scene_batch_ids):
                start = local_index * K_HYPOTHESES
                hypotheses = graphs[start : start + K_HYPOTHESES]
                scene_dir = scene_dirs[scene_id]
                scene_ids.append(scene_id)

                learned_scene = ConsensusResult(
                    distances=learned_result.distances[local_index : local_index + 1],
                    scores=learned_result.scores[local_index : local_index + 1],
                    selected=learned_result.selected[local_index : local_index + 1],
                    ranking=learned_result.ranking[local_index : local_index + 1],
                    margin=learned_result.margin[local_index : local_index + 1],
                    tie_mask=learned_result.tie_mask[local_index : local_index + 1],
                )
                scores, selected, margin, tied = _result_arrays(learned_scene)
                learned_score_rows.append(scores)
                learned_selection_rows.append(int(selected))
                learned_margins.append(float(margin))
                learned_ties.append(bool(tied))

                feature_result = feature_stats_consensus(hypotheses)
                scores, selected, margin, tied = _result_arrays(feature_result)
                feature_score_rows.append(scores)
                feature_selection_rows.append(int(selected))
                feature_margins.append(float(margin))
                feature_ties.append(bool(tied))

                poses = load_hypothesis_poses(scene_dir)
                pose_result = pose_consensus(
                    poses,
                    sigma_t=actual_pose_sigma_t,
                    sigma_r=actual_pose_sigma_r,
                )
                scores, selected, margin, tied = _result_arrays(pose_result)
                pose_score_rows.append(scores)
                pose_selection_rows.append(int(selected))
                pose_margins.append(float(margin))
                pose_ties.append(bool(tied))

                target_rows.append(
                    _read_test_targets(
                        scene_dir,
                        sigma_translation=sigma_translation,
                        sigma_rotation=sigma_rotation,
                    )
                )

    targets = np.stack(target_rows)
    target_best = np.argmax(targets, axis=1)
    learned_scores = np.stack(learned_score_rows)
    feature_scores = np.stack(feature_score_rows)
    pose_scores = np.stack(pose_score_rows)
    learned_selected = np.asarray(learned_selection_rows, dtype=np.int64)
    feature_selected = np.asarray(feature_selection_rows, dtype=np.int64)
    pose_selected = np.asarray(pose_selection_rows, dtype=np.int64)
    learned_margin_array = np.asarray(learned_margins, dtype=np.float64)
    feature_margin_array = np.asarray(feature_margins, dtype=np.float64)
    pose_margin_array = np.asarray(pose_margins, dtype=np.float64)
    learned_tie_array = np.asarray(learned_ties, dtype=bool)
    feature_tie_array = np.asarray(feature_ties, dtype=bool)
    pose_tie_array = np.asarray(pose_ties, dtype=bool)

    random_selected_runs = np.empty((random_runs, len(scene_ids)), dtype=np.int64)
    random_score_runs = np.empty(
        (random_runs, len(scene_ids), K_HYPOTHESES),
        dtype=np.float64,
    )
    for run_index in range(random_runs):
        generator = torch.Generator(device="cpu").manual_seed(seed + run_index)
        random_selected_runs[run_index] = random_select(
            len(scene_ids),
            K_HYPOTHESES,
            generator,
        ).numpy()
        random_score_runs[run_index] = random_scores(
            len(scene_ids),
            K_HYPOTHESES,
            generator,
        ).numpy()
    random_scores_mean = random_score_runs.mean(axis=0)
    random_selected = random_selected_runs[0]
    random_margins = np.sort(random_score_runs[0], axis=1)[:, -1] - np.sort(
        random_score_runs[0], axis=1
    )[:, -2]
    random_ties = np.zeros(len(scene_ids), dtype=bool)

    targets_by_method = {
        "learned": learned_scores,
        "random": random_scores_mean,
        "feature_stats": feature_scores,
        "pose": pose_scores,
    }
    selections_by_method = {
        "learned": learned_selected,
        "random": random_selected,
        "feature_stats": feature_selected,
        "pose": pose_selected,
    }
    margins_by_method = {
        "learned": learned_margin_array,
        "random": random_margins,
        "feature_stats": feature_margin_array,
        "pose": pose_margin_array,
    }
    ties_by_method = {
        "learned": learned_tie_array,
        "random": random_ties,
        "feature_stats": feature_tie_array,
        "pose": pose_tie_array,
    }

    summaries: dict[str, Any] = {}
    for method in METHODS:
        if method == "random":
            # Ranking metrics average independent random rankings over all runs.
            rank_values = [
                mean_rank_of_best_hypothesis(targets, scores)
                for scores in random_score_runs
            ]
            spearman_values = [
                _mean_defined(_per_scene_spearman(targets, scores))
                for scores in random_score_runs
            ]
            summary = _metric_summary(
                targets,
                random_selected,
                random_scores_mean,
                random_ties,
                n_boot,
                alpha,
                seed,
                selection_runs=random_selected_runs,
            )
            summary["mean_rank_of_target_best"] = float(np.mean(rank_values))
            summary["mean_per_scene_spearman"] = _mean_defined(
                np.asarray(spearman_values, dtype=np.float64)
            )
            summary["analytic_top1_accuracy"] = expected_random_top1(K_HYPOTHESES)
            summary["empirical_runs"] = random_runs
        else:
            # Consensus distances are lower-is-better, so metrics receive their negation.
            higher_is_better = -targets_by_method[method]
            summary = _metric_summary(
                targets,
                selections_by_method[method],
                higher_is_better,
                ties_by_method[method],
                n_boot,
                alpha,
                seed,
            )
        summary.pop("per_scene_correct")
        summaries[method] = summary

    embedding_tensor = torch.cat(embedding_batches, dim=0)
    target_tensor = torch.as_tensor(targets, dtype=torch.float32)
    diagnostics = {
        "collapse_stats": collapse_stats(embedding_tensor),
        "dispersion_vs_spread_corr": dispersion_vs_spread_corr(
            embedding_tensor,
            target_tensor,
        ),
        "confusion_matrices": {
            method: medoid_vs_best_confusion(
                selections_by_method[method],
                target_best,
                K_HYPOTHESES,
            )
            for method in METHODS
        },
        "high_margin_failures": {
            method: failure_cases(
                scene_ids,
                selections_by_method[method],
                target_best,
                margins_by_method[method],
            )
            for method in METHODS
        },
    }

    output_directory = Path(output_dir)
    output_directory.mkdir(parents=True, exist_ok=True)
    _write_per_scene_csv(
        output_directory / "per_scene_results.csv",
        scene_ids,
        targets,
        target_best,
        targets_by_method,
        selections_by_method,
        margins_by_method,
        ties_by_method,
    )
    metrics_payload = {
        "num_scenes": len(scene_ids),
        "num_hypotheses": K_HYPOTHESES,
        "consensus_metric": consensus_metric,
        "aggregation": aggregation,
        "metrics": summaries,
        "diagnostics": diagnostics,
    }
    with (output_directory / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(_json_safe(metrics_payload), handle, indent=2, allow_nan=False)

    for index, scene_id in enumerate(scene_ids):
        status = "CORRECT" if learned_selected[index] == target_best[index] else "WRONG"
        print(
            f"{status} | scene_id={scene_id} | "
            f"selected=h{learned_selected[index] + 1} | "
            f"target_best=h{target_best[index] + 1}"
        )
    _print_summary(summaries)
    print(f"Per-scene results: {output_directory / 'per_scene_results.csv'}")
    print(f"Metrics and diagnostics: {output_directory / 'metrics.json'}")
    return _json_safe(metrics_payload)


def _print_summary(summaries: dict[str, Any]) -> None:
    """Print a compact, aligned method comparison table."""
    print("\nMethod            Top-1 [95% CI]          Mean rank   Spearman   Tie rate")
    for method in METHODS:
        result = summaries[method]
        low, high = result["top1_bootstrap_ci"]
        print(
            f"{method:16s} "
            f"{result['top1_accuracy']:.3f} [{low:.3f}, {high:.3f}]   "
            f"{result['mean_rank_of_target_best']:.3f}      "
            f"{result['mean_per_scene_spearman']:.3f}      "
            f"{result['tie_rate']:.3f}"
        )
        if method == "random":
            print(
                f"  random analytic Top-1={result['analytic_top1_accuracy']:.3f}; "
                f"empirical over {result['empirical_runs']} runs"
            )


def parse_args() -> argparse.Namespace:
    """Parse evaluation CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Evaluate contrastive embeddings for hypothesis consensus."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    """Load model/configuration and run the test evaluation pipeline."""
    arguments = parse_args()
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
    data_dir = arguments.data or data_config.get("test_dir")
    if data_dir is None:
        raise ValueError("Provide --data or configure data.test_dir.")
    output_dir = arguments.output or paths_config.get("results_dir", "results")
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
    model = load_model(arguments.checkpoint, config, device)
    target_config = _mapping(config, "similarity_target")
    target_sigma_t = float(target_config.get("sigma_translation", 1.0))
    target_sigma_r = float(target_config.get("sigma_rotation", 1.0))
    metric = str(consensus_config.get("metric", evaluation_config.get("metric", "cosine")))
    aggregation = str(
        consensus_config.get("aggregation", evaluation_config.get("aggregation", "mean"))
    )
    batch_size = int(evaluation_config.get("batch_size", 16))
    num_workers = int(evaluation_config.get("num_workers", 0))
    evaluate_dataset(
        model=model,
        data_dir=data_dir,
        output_dir=output_dir,
        device=device,
        seed=seed,
        batch_size=batch_size,
        num_workers=num_workers,
        random_runs=int(
            baselines_config.get(
                "random_runs",
                evaluation_config.get("random_runs", 1000),
            )
        ),
        n_boot=int(evaluation_config.get("n_boot", 2000)),
        alpha=float(evaluation_config.get("alpha", 0.05)),
        consensus_metric=metric,
        aggregation=aggregation,
        sigma_translation=target_sigma_t,
        sigma_rotation=target_sigma_r,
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
    )


if __name__ == "__main__":
    main()

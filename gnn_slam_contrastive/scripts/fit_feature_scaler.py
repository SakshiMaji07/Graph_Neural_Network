"""Fit and save structural descriptor scaling from training hypotheses only."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
from typing import Any

import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baselines.feature_stats_consensus import fit_scaler, graph_descriptor
from src.data.graph_loader import GraphLoader
from src.data.hypothesis_dataset import discover_scenes


def _resolve_path(path: str | Path) -> Path:
    """Resolve paths relative to the project root unless already absolute."""
    candidate = Path(path).expanduser()
    return candidate.resolve() if candidate.is_absolute() else (PROJECT_ROOT / candidate).resolve()


def fit_feature_scaler_from_config(
    config_path: str | Path,
    output_path: str | Path | None = None,
) -> Path:
    """Fit a scaler from the configured training split and persist it as JSON."""
    config_file = Path(config_path).expanduser().resolve()
    with config_file.open("r", encoding="utf-8") as handle:
        config: Any = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Configuration must contain a mapping: {config_file}")
    data_config = config.get("data")
    paths_config = config.get("paths", {})
    if not isinstance(data_config, dict) or not isinstance(paths_config, dict):
        raise ValueError("Configuration 'data' and 'paths' sections must be mappings.")
    if "train_dir" not in data_config:
        raise ValueError("Configuration data.train_dir is required.")

    train_dir = _resolve_path(data_config["train_dir"])
    test_dir_value = data_config.get("test_dir")
    if test_dir_value is not None:
        test_dir = _resolve_path(test_dir_value)
        if os.path.normcase(str(train_dir)) == os.path.normcase(str(test_dir)):
            raise ValueError(
                "Refusing to fit a feature scaler because data.train_dir and "
                "data.test_dir resolve to the same directory."
            )

    configured_output = output_path or paths_config.get(
        "feature_scaler",
        Path(paths_config.get("checkpoint_dir", "checkpoints"))
        / "feature_scaler.json",
    )
    train_records = discover_scenes(train_dir)
    if not train_records:
        raise ValueError("No training scenes were found to fit the feature scaler.")

    loader = GraphLoader(normalize=False)
    train_graphs = [
        loader.load(graph_path)
        for record in train_records
        for graph_path in record.hypothesis_paths
    ]
    descriptors = torch.stack(
        [graph_descriptor(graph).detach().cpu() for graph in train_graphs],
        dim=0,
    )
    constant_features = descriptors.std(dim=0, unbiased=False) == 0
    scaler = fit_scaler(train_graphs)
    resolved_output = _resolve_path(configured_output)
    scaler.to_json(resolved_output)
    print(
        f"Saved {scaler.descriptor_version} feature scaler fitted on "
        f"{scaler.n_graphs} training hypotheses: {resolved_output}"
    )
    for name, mean, std, is_constant in zip(
        scaler.feature_names,
        scaler.mean.tolist(),
        scaler.std.tolist(),
        constant_features.tolist(),
    ):
        constant_label = "constant" if is_constant else "variable"
        print(
            f"{name}: mean={mean:.8g}, std={std:.8g}, "
            f"status={constant_label}"
        )
    return resolved_output


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fit structural feature scaling from training hypotheses."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", "--output", dest="output", type=Path, default=None)
    arguments = parser.parse_args()
    fit_feature_scaler_from_config(arguments.config, arguments.output)


if __name__ == "__main__":
    main()

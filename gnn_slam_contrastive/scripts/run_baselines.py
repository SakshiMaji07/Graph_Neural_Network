"""Run evaluation baselines on the configured validation or test split."""

from __future__ import annotations

import argparse
import hashlib
from datetime import datetime, timezone
from pathlib import Path
import sys
from typing import Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _resolve_path(path: str | Path) -> Path:
    """Resolve paths relative to the project root unless already absolute."""
    candidate = Path(path).expanduser()
    return candidate.resolve() if candidate.is_absolute() else (PROJECT_ROOT / candidate).resolve()


def _config_sha256(path: Path) -> str:
    """Hash the exact configuration bytes consumed by the evaluation pipeline."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _append_run_log(
    output_dir: Path,
    *,
    split: str,
    config_path: Path,
    config_hash: str,
    frozen_acknowledged: bool,
) -> Path:
    """Append the run inputs and config hash to the output directory log."""
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "run_baselines.log"
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(
            f"{timestamp} split={split} config={config_path} "
            f"config_sha256={config_hash} "
            f"frozen_acknowledged={str(frozen_acknowledged).lower()}\n"
        )
    return log_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse baseline wrapper arguments."""
    parser = argparse.ArgumentParser(
        description="Run baseline-only hypothesis selection evaluation."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--i-have-frozen-config",
        action="store_true",
        help="Acknowledge that the config is frozen before test evaluation.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Validate test-freeze acknowledgement and delegate baseline evaluation."""
    arguments = parse_args(argv)
    if arguments.split == "test" and not arguments.i_have_frozen_config:
        parser = argparse.ArgumentParser(prog="run_baselines.py")
        parser.error(
            "--split test requires --i-have-frozen-config; freeze and review "
            "the config before inspecting test results."
        )

    config_path = _resolve_path(arguments.config)
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    config_hash = _config_sha256(config_path)

    from src.evaluation import evaluate

    config = evaluate.load_config(config_path)
    data_config = config.get("data")
    if not isinstance(data_config, dict):
        raise ValueError("Config section 'data' must be a mapping.")
    split_key = "val_dir" if arguments.split == "val" else "test_dir"
    split_value = data_config.get(split_key)
    if not isinstance(split_value, (str, Path)):
        raise ValueError(f"Config data.{split_key} must specify a path.")
    split_dir = _resolve_path(split_value)
    output_dir = _resolve_path(arguments.out)

    log_path = _append_run_log(
        output_dir,
        split=arguments.split,
        config_path=config_path,
        config_hash=config_hash,
        frozen_acknowledged=arguments.i_have_frozen_config,
    )
    print(f"config_sha256={config_hash}")
    print(f"Run log: {log_path}")
    evaluate.main(
        [
            "--config",
            str(config_path),
            "--data",
            str(split_dir),
            "--out",
            str(output_dir),
            "--baselines-only",
        ]
    )


if __name__ == "__main__":
    main()

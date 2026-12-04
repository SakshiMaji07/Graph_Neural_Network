import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.run_baselines import main


def test_test_split_requires_frozen_config_acknowledgement(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text("data: {}\n", encoding="utf-8")

    with pytest.raises(SystemExit) as error:
        main(
            [
                "--config",
                str(config_path),
                "--split",
                "test",
                "--out",
                str(tmp_path / "results"),
            ]
        )

    assert error.value.code == 2


def test_wrapper_logs_config_hash_and_delegates_baseline_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text("ignored by mocked loader\n", encoding="utf-8")
    output_dir = tmp_path / "results"
    delegated: list[list[str]] = []
    mocked_evaluate = SimpleNamespace(
        load_config=lambda _: {"data": {"val_dir": str(tmp_path / "validation")}},
        main=lambda arguments: delegated.append(list(arguments)),
    )
    import src.evaluation as evaluation_package

    monkeypatch.setattr(evaluation_package, "evaluate", mocked_evaluate, raising=False)

    main(
        [
            "--config",
            str(config_path),
            "--split",
            "val",
            "--out",
            str(output_dir),
        ]
    )

    expected_hash = hashlib.sha256(config_path.read_bytes()).hexdigest()
    log_text = (output_dir / "run_baselines.log").read_text(encoding="utf-8")
    assert f"config_sha256={expected_hash}" in log_text
    assert len(delegated) == 1
    assert delegated[0][-1] == "--baselines-only"
    assert "--checkpoint" not in delegated[0]
    assert (output_dir / "run_baselines.log").is_file()

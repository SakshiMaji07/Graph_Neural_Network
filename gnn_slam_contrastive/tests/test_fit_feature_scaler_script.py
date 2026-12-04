import json
from pathlib import Path

import pytest
import torch
import yaml

from scripts.fit_feature_scaler import fit_feature_scaler_from_config
from src.data.graph_loader import GraphLoader
from src.data.graph_schema import GraphData
from src.data.hypothesis_dataset import SceneRecord


def _graph(offset: float) -> GraphData:
    x = torch.zeros((3, 8), dtype=torch.float32)
    x[:, 1] = torch.tensor([0.0, 1.0, 2.0]) + offset
    x[:, 4] = 2.0
    x[:, 5] = 1.0
    x[:, 7] = 0.5
    edge_index = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]], dtype=torch.long)
    return GraphData(x=x, edge_index=edge_index)


def test_scaler_script_refuses_identical_train_and_test_dirs(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "data": {
                    "train_dir": str(tmp_path / "same"),
                    "test_dir": str(tmp_path / "same"),
                },
                "paths": {},
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="resolve to the same directory"):
        fit_feature_scaler_from_config(config_path, tmp_path / "out.json")


def test_scaler_script_loads_hypotheses_saves_and_prints_feature_stats(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    train_dir = tmp_path / "train"
    test_dir = tmp_path / "test"
    paths = [train_dir / "scene-a" / f"h{index}.npz" for index in range(1, 6)]
    record = SceneRecord("scene-a", "train", train_dir / "scene-a", paths)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "data": {
                    "train_dir": str(train_dir),
                    "test_dir": str(test_dir),
                },
                "paths": {
                    "feature_scaler": str(tmp_path / "output" / "scaler.json")
                },
            }
        ),
        encoding="utf-8",
    )
    loaded_paths: list[Path] = []

    def fake_discover_scenes(directory: Path) -> list[SceneRecord]:
        assert directory == train_dir.resolve()
        return [record]

    def fake_load(loader: GraphLoader, path: str | Path) -> GraphData:
        del loader
        loaded_paths.append(Path(path))
        return _graph(float(len(loaded_paths)))

    monkeypatch.setattr(
        "scripts.fit_feature_scaler.discover_scenes",
        fake_discover_scenes,
    )
    monkeypatch.setattr(GraphLoader, "load", fake_load)

    with pytest.warns(RuntimeWarning, match="Constant training descriptor"):
        output_path = fit_feature_scaler_from_config(config_path)

    assert loaded_paths == paths
    assert output_path == (tmp_path / "output" / "scaler.json").resolve()
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload["n_graphs"] == 5
    assert payload["feature_names"]
    output = capsys.readouterr().out
    assert "mean=" in output
    assert "std=" in output
    assert "status=constant" in output

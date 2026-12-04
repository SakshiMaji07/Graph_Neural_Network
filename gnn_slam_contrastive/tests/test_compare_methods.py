import csv
from pathlib import Path

from src.evaluation.compare_methods import compare_results, read_per_scene_results


_METHODS = (
    "gnn",
    "random",
    "feature_stats_global",
    "pose_consensus",
    "anti_selector",
    "oracle",
)


def _write_results(
    path: Path,
    scene_prefix: str,
    correct_by_method: dict[str, list[int]],
) -> Path:
    headers = [
        "scene_id",
        *(f"target_h{i}" for i in range(1, 6)),
        "target_best",
    ]
    for method in _METHODS:
        headers.extend(
            (
                f"selected_{method}",
                *(f"score_{method}_{i}" for i in range(1, 6)),
                f"correct_{method}",
            )
        )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers)
        writer.writeheader()
        for scene_index in range(len(correct_by_method["gnn"])):
            row = {
                "scene_id": f"{scene_prefix}{scene_index}",
                "target_h1": 1.0,
                "target_h2": 0.5,
                "target_h3": 0.4,
                "target_h4": 0.3,
                "target_h5": 0.2,
                "target_best": 0,
            }
            for method in _METHODS:
                correct = correct_by_method[method][scene_index]
                selected = 0 if correct else 1
                row[f"selected_{method}"] = selected
                row[f"correct_{method}"] = correct
                row.update(
                    {
                        f"score_{method}_{hypothesis}": (
                            0.0 if hypothesis - 1 == selected else 1.0
                        )
                        for hypothesis in range(1, 6)
                    }
                )
            writer.writerow(row)
    return path


def test_comparison_uses_validation_to_choose_baseline_and_compares_test_rows(
    tmp_path: Path,
) -> None:
    validation_file = _write_results(
        tmp_path / "val.csv",
        "val-",
        {
            "gnn": [1, 1, 0, 0, 0, 0],
            "random": [1, 0, 0, 0, 0, 0],
            "feature_stats_global": [1, 1, 1, 1, 1, 0],
            "pose_consensus": [1, 1, 1, 0, 0, 0],
            "anti_selector": [0, 0, 0, 0, 0, 0],
            "oracle": [1, 1, 1, 1, 1, 1],
        },
    )
    test_file = _write_results(
        tmp_path / "test.csv",
        "test-",
        {
            "gnn": [1, 1, 1, 1, 0, 0],
            "random": [1, 0, 0, 0, 0, 0],
            "feature_stats_global": [1, 1, 1, 0, 0, 0],
            "pose_consensus": [1, 1, 0, 0, 0, 0],
            "anti_selector": [0, 0, 0, 0, 0, 0],
            "oracle": [1, 1, 1, 1, 1, 1],
        },
    )

    report = compare_results(
        read_per_scene_results(test_file),
        read_per_scene_results(validation_file),
        "gnn",
        n_boot=200,
        seed=7,
    )

    assert report["strongest_baseline_on_validation"] == "feature_stats_global"
    assert set(report["comparisons"]) == {
        "random",
        "feature_stats_global",
        "pose_consensus",
    }
    assert report["comparisons"]["feature_stats_global"]["top1"][
        "difference_primary_minus_baseline"
    ] == 1.0 / 6.0

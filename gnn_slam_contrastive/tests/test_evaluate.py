import json
from pathlib import Path

import numpy as np
import pytest

from src.evaluation.evaluate import (
    _metric_summary,
    _read_test_targets,
    _target_tie_details,
)


def test_target_ties_choose_lowest_index_and_mark_every_best_hypothesis() -> None:
    targets = np.asarray(
        [
            [0.8, 0.8, 0.2, 0.1, 0.0],
            [0.1, 0.2, 0.9, 0.3, 0.4],
        ]
    )

    target_best, tied_best = _target_tie_details(targets)

    assert target_best.tolist() == [0, 2]
    assert tied_best[0].tolist() == [True, True, False, False, False]
    assert tied_best[1].tolist() == [False, False, True, False, False]


def test_metric_summary_uses_higher_is_better_for_consensus_scores() -> None:
    targets = np.asarray([[0.1, 0.9, 0.2, 0.4, 0.3]], dtype=np.float64)
    lower_is_better_scores = np.asarray([[4.0, 0.0, 3.0, 1.0, 2.0]])

    summary = _metric_summary(
        targets,
        selected=np.asarray([1]),
        higher_is_better_scores=-lower_is_better_scores,
        tie_mask=np.asarray([False]),
        n_boot=100,
        alpha=0.05,
        seed=3,
    )

    assert summary["top1_accuracy"] == pytest.approx(1.0)
    assert summary["mean_rank_of_target_best"] == pytest.approx(1.0)
    assert summary["mean_per_scene_spearman"] == pytest.approx(1.0)
    assert summary["per_position_selection_counts"] == [0, 1, 0, 0, 0]


def test_test_targets_are_derived_from_metadata_without_loading_gt_graph(
    tmp_path: Path,
) -> None:
    metadata = {
        "gt_pose": {"position": [0.0, 0.0], "rotation": 0.0},
        "hypotheses": {
            f"h{index}": {
                "pose": {
                    "position": [float(index - 1), 0.0],
                    "rotation": 0.0,
                }
            }
            for index in range(1, 6)
        },
    }
    (tmp_path / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")

    targets = _read_test_targets(tmp_path, sigma_translation=1.0, sigma_rotation=1.0)

    assert targets.shape == (5,)
    assert targets[0] == pytest.approx(1.0)
    assert np.all((targets >= 0.0) & (targets <= 1.0))

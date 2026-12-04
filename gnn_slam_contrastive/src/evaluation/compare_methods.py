"""Paired statistical comparison of hypothesis-selection methods."""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from src.evaluation.metrics import (
    bootstrap_ci,
    mcnemar_exact,
    paired_bootstrap_diff,
    rank_of_best,
    spearman_rank_correlation,
    wilcoxon_rank_diff,
)

_NON_BASELINE_METHODS = {"oracle", "anti_selector"}
_DECISION_RULES = [
    (
        "0",
        "Any validity check fails: GT-leakage test red, anti-selector Top-1 "
        "not below random, position counts heavily skewed, or config changed "
        "after seeing test",
        "Invalid. Fix first, don't report a verdict",
    ),
    (
        "1",
        "Primary Top-1 confidence interval overlaps random chance (20% for K=5)",
        "No signal. Look at collapse, invariance of features, data",
    ),
    (
        "2",
        "Primary Top-1 is below the comparator and the paired CI of the "
        "Top-1 difference is entirely below 0",
        "Baseline wins. The learned model adds no value here",
    ),
    (
        "3",
        "Paired CI of the Top-1 difference includes 0",
        "Inconclusive / no evidence of added value. Do not claim improvement. "
        "Check secondary metrics only as exploratory",
    ),
    (
        "4",
        "Paired CI is entirely above 0, but McNemar p >= 0.05, or the result "
        "fails across seeds, or mean - 1 std across seeds does not clear the comparator",
        "Weak or fragile evidence. Report as suggestive; confirm on a larger "
        "fresh test set",
    ),
    (
        "5",
        "Paired CI entirely above 0, McNemar p < 0.05, holds across seeds "
        "(mean - 1 std clears the comparator), and holds on the larger "
        "independent test set",
        "Primary is better on this benchmark",
    ),
]


@dataclass(frozen=True)
class PerSceneResults:
    """Validated method outputs from one per-scene CSV."""

    path: Path
    scene_ids: list[str]
    targets: np.ndarray
    target_best: np.ndarray
    selected: dict[str, np.ndarray]
    correct: dict[str, np.ndarray]
    scores: dict[str, np.ndarray]


def _csv_path(path: str | Path) -> Path:
    """Resolve a results directory or an explicit per-scene CSV path."""
    candidate = Path(path).expanduser()
    if candidate.is_dir():
        candidate = candidate / "per_scene_results.csv"
    if not candidate.is_file():
        raise FileNotFoundError(f"Per-scene results CSV not found: {candidate}")
    return candidate


def _parse_float(value: str | None, *, field: str, row_number: int) -> float:
    if value is None:
        raise ValueError(f"Missing field {field!r} in CSV row {row_number}.")
    try:
        number = float(value)
    except ValueError as error:
        raise ValueError(
            f"Invalid number in field {field!r}, CSV row {row_number}: {value!r}."
        ) from error
    if not math.isfinite(number):
        raise ValueError(
            f"Non-finite number in field {field!r}, CSV row {row_number}."
        )
    return number


def _parse_index(value: str | None, *, field: str, row_number: int) -> int:
    if value is None:
        raise ValueError(f"Missing field {field!r} in CSV row {row_number}.")
    try:
        return int(value)
    except ValueError as error:
        raise ValueError(
            f"Invalid integer in field {field!r}, CSV row {row_number}: {value!r}."
        ) from error


def read_per_scene_results(path: str | Path) -> PerSceneResults:
    """Read and validate the evaluator's per-scene CSV output."""
    csv_file = _csv_path(path)
    with csv_file.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        rows = list(reader)
    if not rows:
        raise ValueError(f"Per-scene results CSV is empty: {csv_file}")
    if len(set(fields)) != len(fields):
        raise ValueError(f"CSV has duplicate column names: {csv_file}")

    target_columns: list[str] = []
    index = 1
    while f"target_h{index}" in fields:
        target_columns.append(f"target_h{index}")
        index += 1
    if len(target_columns) < 3:
        raise ValueError("CSV must contain at least three contiguous target_hN columns.")
    if "scene_id" not in fields:
        raise ValueError("CSV is missing the required scene_id column.")

    method_names = [
        field[len("selected_") :]
        for field in fields
        if field.startswith("selected_")
    ]
    if not method_names:
        raise ValueError("CSV has no selectable method columns.")
    for method in method_names:
        required = [
            f"correct_{method}",
            *(f"score_{method}_{i}" for i in range(1, len(target_columns) + 1)),
        ]
        missing = [field for field in required if field not in fields]
        if missing:
            raise ValueError(
                f"CSV is missing required columns for {method!r}: {missing}."
            )

    scene_ids: list[str] = []
    targets: list[list[float]] = []
    target_best: list[int] = []
    selected_rows = {method: [] for method in method_names}
    correct_rows = {method: [] for method in method_names}
    score_rows = {method: [] for method in method_names}
    for row_number, row in enumerate(rows, start=2):
        scene_id = (row.get("scene_id") or "").strip()
        if not scene_id:
            raise ValueError(f"Empty scene_id in CSV row {row_number}.")
        scene_ids.append(scene_id)
        targets.append(
            [
                _parse_float(row.get(field), field=field, row_number=row_number)
                for field in target_columns
            ]
        )
        if "target_best" in fields:
            target_index = _parse_index(
                row.get("target_best"), field="target_best", row_number=row_number
            )
        else:
            target_index = int(np.argmax(targets[-1]))
        target_best.append(target_index)
        for method in method_names:
            selected = _parse_index(
                row.get(f"selected_{method}"),
                field=f"selected_{method}",
                row_number=row_number,
            )
            correct_value = _parse_index(
                row.get(f"correct_{method}"),
                field=f"correct_{method}",
                row_number=row_number,
            )
            if correct_value not in (0, 1):
                raise ValueError(
                    f"correct_{method} must be 0 or 1 in CSV row {row_number}."
                )
            selected_rows[method].append(selected)
            correct_rows[method].append(bool(correct_value))
            score_rows[method].append(
                [
                    _parse_float(
                        row.get(f"score_{method}_{i}"),
                        field=f"score_{method}_{i}",
                        row_number=row_number,
                    )
                    for i in range(1, len(target_columns) + 1)
                ]
            )

    if len(set(scene_ids)) != len(scene_ids):
        raise ValueError(f"CSV contains duplicate scene_id values: {csv_file}")
    target_array = np.asarray(targets, dtype=np.float64)
    target_best_array = np.asarray(target_best, dtype=np.int64)
    if not np.isfinite(target_array).all():
        raise ValueError(f"Targets contain non-finite values: {csv_file}")
    if np.any((target_array < 0.0) | (target_array > 1.0)):
        raise ValueError(f"Targets must be in [0, 1]: {csv_file}")
    if np.any((target_best_array < 0) | (target_best_array >= len(target_columns))):
        raise ValueError(f"target_best contains out-of-range indices: {csv_file}")
    if not np.array_equal(target_best_array, np.argmax(target_array, axis=1)):
        raise ValueError(
            "CSV target_best values must be the lowest-index argmax of target_hN."
        )
    for method in method_names:
        selected = np.asarray(selected_rows[method], dtype=np.int64)
        if np.any((selected < 0) | (selected >= len(target_columns))):
            raise ValueError(f"selected_{method} contains out-of-range indices.")
        expected_correct = selected == target_best_array
        recorded_correct = np.asarray(correct_rows[method], dtype=bool)
        if not np.array_equal(recorded_correct, expected_correct):
            raise ValueError(
                f"correct_{method} disagrees with selected_{method} and target_best."
            )

    return PerSceneResults(
        path=csv_file,
        scene_ids=scene_ids,
        targets=target_array,
        target_best=target_best_array,
        selected={
            method: np.asarray(values, dtype=np.int64)
            for method, values in selected_rows.items()
        },
        correct={
            method: np.asarray(values, dtype=bool)
            for method, values in correct_rows.items()
        },
        scores={
            method: np.asarray(values, dtype=np.float64)
            for method, values in score_rows.items()
        },
    )


def strongest_validation_baseline(
    validation: PerSceneResults,
    primary: str,
) -> tuple[str, dict[str, float]]:
    """Choose the highest-Top-1 baseline using validation data only."""
    if primary not in validation.correct:
        raise ValueError(
            f"Primary method {primary!r} is absent from validation results."
        )
    candidates = [
        method
        for method in validation.correct
        if method != primary and method not in _NON_BASELINE_METHODS
    ]
    if not candidates:
        raise ValueError("Validation results contain no baseline methods.")
    top1 = {method: float(validation.correct[method].mean()) for method in candidates}
    chosen = max(candidates, key=lambda method: top1[method])
    return chosen, top1


def _mean_defined(values: np.ndarray) -> float | None:
    finite = values[np.isfinite(values)]
    return float(finite.mean()) if finite.size else None


def _compare_pair(
    test: PerSceneResults,
    primary: str,
    baseline: str,
    *,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    correct_primary = test.correct[primary]
    correct_baseline = test.correct[baseline]
    top1_difference = paired_bootstrap_diff(
        correct_primary,
        correct_baseline,
        n_boot=n_boot,
        seed=seed,
    )
    mcnemar = mcnemar_exact(correct_primary, correct_baseline)

    rank_primary = rank_of_best(-test.scores[primary], test.target_best)
    rank_baseline = rank_of_best(-test.scores[baseline], test.target_best)
    top2_primary = rank_primary <= 2
    top2_baseline = rank_baseline <= 2
    top2_difference = paired_bootstrap_diff(
        top2_primary,
        top2_baseline,
        n_boot=n_boot,
        seed=seed + 1,
    )
    wilcoxon = wilcoxon_rank_diff(rank_primary, rank_baseline)

    spearman_primary = np.asarray(
        [
            spearman_rank_correlation(target_row, -score_row)
            for target_row, score_row in zip(test.targets, test.scores[primary])
        ],
        dtype=np.float64,
    )
    spearman_baseline = np.asarray(
        [
            spearman_rank_correlation(target_row, -score_row)
            for target_row, score_row in zip(test.targets, test.scores[baseline])
        ],
        dtype=np.float64,
    )
    spearman_diff = spearman_primary - spearman_baseline
    defined_spearman = np.isfinite(spearman_diff)

    return {
        "baseline": baseline,
        "top1": {
            "primary": float(correct_primary.mean()),
            "baseline": float(correct_baseline.mean()),
            "difference_primary_minus_baseline": top1_difference[0],
            "paired_bootstrap_ci": [top1_difference[1], top1_difference[2]],
            "mcnemar": mcnemar,
        },
        "top2": {
            "primary": float(top2_primary.mean()),
            "baseline": float(top2_baseline.mean()),
            "difference_primary_minus_baseline": top2_difference[0],
            "paired_bootstrap_ci": [top2_difference[1], top2_difference[2]],
        },
        "mean_rank_of_best": {
            "primary": float(rank_primary.mean()),
            "baseline": float(rank_baseline.mean()),
            "difference_primary_minus_baseline": float(
                (rank_primary - rank_baseline).mean()
            ),
            "wilcoxon": wilcoxon,
        },
        "spearman": {
            "primary": _mean_defined(spearman_primary),
            "baseline": _mean_defined(spearman_baseline),
            "difference_primary_minus_baseline": _mean_defined(spearman_diff),
            "defined_scene_count": int(defined_spearman.sum()),
        },
    }


def _verdict(
    *,
    primary: str,
    primary_top1_ci: Sequence[float],
    strongest_comparison: dict[str, Any],
    random_chance: float,
    gt_leakage_status: str,
    position_bias_status: str,
    config_status: str,
    multi_seed_status: str,
    independent_test_status: str,
) -> dict[str, Any]:
    """Apply the supplied decision table without treating missing audits as passed."""
    failures: list[str] = []
    if gt_leakage_status == "failed":
        failures.append("GT-leakage test failed.")
    if position_bias_status == "failed":
        failures.append("Position-selection counts were flagged as heavily skewed.")
    if config_status == "changed":
        failures.append("Configuration changed after test results were observed.")
    anti_top1 = strongest_comparison.get("anti_selector_top1")
    if anti_top1 is not None and anti_top1 >= random_chance:
        failures.append("Anti-selector Top-1 is not below random-chance Top-1.")

    pair_ci = strongest_comparison["comparison"]["top1"]["paired_bootstrap_ci"]
    mcnemar_p = strongest_comparison["comparison"]["top1"]["mcnemar"]["p_value"]
    primary_vs_baseline = strongest_comparison["comparison"]["top1"]
    if failures:
        label = "Invalid. Fix first, don't report a verdict"
        rule = "0"
        explanation = failures
    elif primary_top1_ci[0] <= random_chance <= primary_top1_ci[1]:
        label = "No signal. Look at collapse, invariance of features, data"
        rule = "1"
        explanation = [
            f"The {primary} Top-1 CI overlaps random chance ({random_chance:.3f})."
        ]
    elif (
        primary_vs_baseline["primary"] < primary_vs_baseline["baseline"]
        and pair_ci[1] < 0.0
    ):
        label = "Baseline wins. The learned model adds no value here"
        rule = "2"
        explanation = [
            f"{primary} Top-1 is below validation-selected comparator "
            f"{strongest_comparison['baseline']!r}, and the paired CI is below zero."
        ]
    elif pair_ci[0] <= 0.0 <= pair_ci[1]:
        label = (
            "Inconclusive / no evidence of added value. Do not claim improvement. "
            "Check secondary metrics only as exploratory"
        )
        rule = "3"
        explanation = ["The paired Top-1 difference CI includes zero."]
    else:
        unverified = [
            name
            for name, status in (
                ("GT-leakage test", gt_leakage_status),
                ("position-bias check", position_bias_status),
                ("configuration audit", config_status),
                ("multi-seed check", multi_seed_status),
                ("larger independent test", independent_test_status),
            )
            if status not in {"passed", "unchanged"}
        ]
        if anti_top1 is None:
            unverified.append("anti-selector versus random validity check")
        if mcnemar_p >= 0.05 or unverified:
            label = (
                "Weak or fragile evidence. Report as suggestive; confirm on a "
                "larger fresh test set"
            )
            rule = "4"
            explanation = []
            if mcnemar_p >= 0.05:
                explanation.append(f"McNemar p={mcnemar_p:.4g} is not below 0.05.")
            if unverified:
                explanation.append(
                    "Unverified prerequisites: " + ", ".join(unverified) + "."
                )
        else:
            label = f"{primary} is better on this benchmark"
            rule = "5"
            explanation = [
                "The paired CI is above zero, McNemar is significant, and all "
                "validity, multi-seed, and independent-test checks are passed."
            ]
    return {"rule": rule, "label": label, "explanation": explanation}


def compare_results(
    test: PerSceneResults,
    validation: PerSceneResults,
    primary: str,
    *,
    n_boot: int = 10000,
    seed: int = 0,
    gt_leakage_status: str = "not-verified",
    position_bias_status: str = "not-assessed",
    config_status: str = "not-verified",
    multi_seed_status: str = "not-available",
    independent_test_status: str = "not-available",
) -> dict[str, Any]:
    """Compare the primary to each test baseline, chosen independently on validation."""
    if test.scene_ids == [] or validation.scene_ids == []:
        raise ValueError("Test and validation results must both contain scenes.")
    if test.targets.shape[1] != validation.targets.shape[1]:
        raise ValueError(
            "Test and validation results must contain the same number of hypotheses."
        )
    allowed_statuses = {
        "gt_leakage_status": {"passed", "failed", "not-verified"},
        "position_bias_status": {"passed", "failed", "not-assessed"},
        "config_status": {"unchanged", "changed", "not-verified"},
        "multi_seed_status": {"passed", "failed", "not-available"},
        "independent_test_status": {"passed", "failed", "not-available"},
    }
    supplied_statuses = {
        "gt_leakage_status": gt_leakage_status,
        "position_bias_status": position_bias_status,
        "config_status": config_status,
        "multi_seed_status": multi_seed_status,
        "independent_test_status": independent_test_status,
    }
    for name, valid_values in allowed_statuses.items():
        if supplied_statuses[name] not in valid_values:
            raise ValueError(
                f"{name} must be one of {sorted(valid_values)}, "
                f"got {supplied_statuses[name]!r}."
            )
    overlap = set(test.scene_ids) & set(validation.scene_ids)
    if overlap:
        raise ValueError(
            "Validation and test results contain overlapping scene IDs: "
            + ", ".join(sorted(overlap)[:10])
        )
    if primary not in test.correct or primary not in validation.correct:
        raise ValueError(f"Primary method {primary!r} must be present in both CSV files.")

    strongest, validation_top1 = strongest_validation_baseline(validation, primary)
    if strongest not in test.correct:
        raise ValueError(
            f"Validation-selected strongest baseline {strongest!r} is absent from test results."
        )
    test_baselines = [
        method
        for method in test.correct
        if method != primary and method not in _NON_BASELINE_METHODS
    ]
    if not test_baselines:
        raise ValueError("Test results contain no baseline methods.")
    comparisons = {
        baseline: _compare_pair(
            test,
            primary,
            baseline,
            n_boot=n_boot,
            seed=seed,
        )
        for baseline in test_baselines
    }

    chance = 1.0 / test.targets.shape[1]
    primary_top1_ci = bootstrap_ci(
        test.correct[primary],
        n_boot=n_boot,
        seed=seed,
    )[1:]
    random_top1 = (
        float(test.correct["random"].mean())
        if "random" in test.correct
        else None
    )
    anti_top1 = (
        float(test.correct["anti_selector"].mean())
        if "anti_selector" in test.correct
        else None
    )
    selected_counts = np.bincount(
        test.selected[primary],
        minlength=test.targets.shape[1],
    )
    verdict_basis = {
        "baseline": strongest,
        "comparison": comparisons[strongest],
        "anti_selector_top1": anti_top1,
    }
    verdict = _verdict(
        primary=primary,
        primary_top1_ci=primary_top1_ci,
        strongest_comparison=verdict_basis,
        random_chance=chance,
        gt_leakage_status=gt_leakage_status,
        position_bias_status=position_bias_status,
        config_status=config_status,
        multi_seed_status=multi_seed_status,
        independent_test_status=independent_test_status,
    )
    decision_table = [
        {"rule": rule, "condition": condition, "verdict": text}
        for rule, condition, text in _DECISION_RULES
    ]
    return {
        "primary": primary,
        "test_results": str(test.path),
        "validation_results": str(validation.path),
        "scene_count": len(test.scene_ids),
        "hypothesis_count": int(test.targets.shape[1]),
        "bootstrap": {"n_boot": n_boot, "seed": seed, "alpha": 0.05},
        "random_chance_top1": chance,
        "primary_top1_ci": list(primary_top1_ci),
        "validation_top1": validation_top1,
        "strongest_baseline_on_validation": strongest,
        "comparisons": comparisons,
        "validity_checks": {
            "gt_leakage_test": gt_leakage_status,
            "position_bias": position_bias_status,
            "primary_selection_counts": selected_counts.tolist(),
            "primary_max_position_fraction": float(selected_counts.max() / len(test.scene_ids)),
            "config_audit": config_status,
            "multi_seed_check": multi_seed_status,
            "independent_test_check": independent_test_status,
            "anti_selector_top1": anti_top1,
            "random_top1": random_top1,
        },
        "verdict": verdict,
        "decision_table": decision_table,
    }


def render_markdown(report: dict[str, Any]) -> str:
    """Render paired comparisons, decision-table rules, and verdict as Markdown."""
    primary = report["primary"]
    strongest = report["strongest_baseline_on_validation"]
    validation_top1 = report["validation_top1"]
    lines = [
        "# Method comparison",
        "",
        f"- Primary method: `{primary}`",
        f"- Strongest baseline selected on validation: `{strongest}` "
        f"(validation Top-1 {validation_top1[strongest]:.3f})",
        f"- Test scenes: {report['scene_count']}",
        f"- Bootstrap: {report['bootstrap']['n_boot']} paired scene resamples "
        f"(seed {report['bootstrap']['seed']})",
        "",
        "Differences are **primary minus baseline**. Negative mean-rank difference "
        "favors the primary; positive Top-1, Top-2, and Spearman differences favor it.",
        "",
        "| Baseline | Selected on VAL | Top-1 primary | Top-1 baseline | Top-1 diff [95% paired CI] | McNemar p | Top-2 diff | Mean-rank diff | Wilcoxon p | Spearman diff |",
        "|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for baseline, comparison in report["comparisons"].items():
        top1 = comparison["top1"]
        top2 = comparison["top2"]
        ranks = comparison["mean_rank_of_best"]
        spearman = comparison["spearman"]
        ci_low, ci_high = top1["paired_bootstrap_ci"]
        wilcoxon_p = ranks["wilcoxon"]["p_value"]
        spearman_diff = spearman["difference_primary_minus_baseline"]
        spearman_text = "n/a" if spearman_diff is None else f"{spearman_diff:.3f}"
        lines.append(
            f"| {baseline} | {'yes' if baseline == strongest else ''} | "
            f"{top1['primary']:.3f} | {top1['baseline']:.3f} | "
            f"{top1['difference_primary_minus_baseline']:+.3f} "
            f"[{ci_low:+.3f}, {ci_high:+.3f}] | "
            f"{top1['mcnemar']['p_value']:.4g} | "
            f"{top2['difference_primary_minus_baseline']:+.3f} | "
            f"{ranks['difference_primary_minus_baseline']:+.3f} | "
            f"{wilcoxon_p:.4g} | {spearman_text} |"
        )
    validity = report["validity_checks"]
    primary_ci = report["primary_top1_ci"]
    lines.extend(
        [
            "",
            "## Verdict",
            "",
            f"**Rule {report['verdict']['rule']}: {report['verdict']['label']}**",
            "",
            *[f"- {reason}" for reason in report["verdict"]["explanation"]],
            "",
            f"Primary Top-1 95% CI: [{primary_ci[0]:.3f}, {primary_ci[1]:.3f}]. "
            f"Random chance: {report['random_chance_top1']:.3f}.",
            f"Position counts: {validity['primary_selection_counts']} "
            f"(max share {validity['primary_max_position_fraction']:.1%}).",
            "",
            "## Decision table (Part 3)",
            "",
            "| # | Condition | Verdict |",
            "|---:|---|---|",
        ]
    )
    for entry in report["decision_table"]:
        condition = entry["condition"].replace("|", "\\|")
        verdict = entry["verdict"].replace("|", "\\|")
        lines.append(f"| {entry['rule']} | {condition} | {verdict} |")
    lines.extend(
        [
            "",
            "GT-leakage, position-bias, configuration-audit, multi-seed, and "
            "independent-test statuses are recorded in `comparison.json`. "
            "A single test CSV cannot establish Rule 5 without those checks.",
            "",
        ]
    )
    return "\n".join(lines)


def _write_report(output_dir: Path, report: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "comparison.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
    (output_dir / "comparison.md").write_text(
        render_markdown(report),
        encoding="utf-8",
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse comparison CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Compare paired hypothesis-selection results and apply verdict rules."
    )
    parser.add_argument("--results", type=Path, required=True, help="Test results directory or CSV.")
    parser.add_argument("--val-results", type=Path, required=True, help="Validation results directory or CSV.")
    parser.add_argument("--primary", required=True, help="Primary method name, e.g. gnn.")
    parser.add_argument("--n-bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--gt-leakage-status",
        choices=("passed", "failed", "not-verified"),
        default="not-verified",
    )
    parser.add_argument(
        "--position-bias-status",
        choices=("passed", "failed", "not-assessed"),
        default="not-assessed",
    )
    parser.add_argument(
        "--config-status",
        choices=("unchanged", "changed", "not-verified"),
        default="not-verified",
    )
    parser.add_argument(
        "--multi-seed-status",
        choices=("passed", "failed", "not-available"),
        default="not-available",
    )
    parser.add_argument(
        "--independent-test-status",
        choices=("passed", "failed", "not-available"),
        default="not-available",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Load test/validation CSVs, compare methods, and write reports."""
    arguments = parse_args(argv)
    if arguments.n_bootstrap <= 0:
        raise ValueError("--n-bootstrap must be positive.")
    test = read_per_scene_results(arguments.results)
    validation = read_per_scene_results(arguments.val_results)
    report = compare_results(
        test,
        validation,
        arguments.primary,
        n_boot=arguments.n_bootstrap,
        seed=arguments.seed,
        gt_leakage_status=arguments.gt_leakage_status,
        position_bias_status=arguments.position_bias_status,
        config_status=arguments.config_status,
        multi_seed_status=arguments.multi_seed_status,
        independent_test_status=arguments.independent_test_status,
    )
    _write_report(test.path.parent, report)
    print(render_markdown(report))
    print(f"\nWrote {test.path.parent / 'comparison.md'}")
    print(f"Wrote {test.path.parent / 'comparison.json'}")


if __name__ == "__main__":
    main()

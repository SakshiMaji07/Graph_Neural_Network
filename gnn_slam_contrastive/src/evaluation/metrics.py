"""Evaluation metrics for similarity ranking and hypothesis selection.

This module provides regression, ranking, and paired-comparison metrics.
The functions intentionally return plain Python floats so they are easy to log, serialize,
report, and compare across training and evaluation runs.

The continuous metrics operate on 1D arrays of paired predictions and targets.
The selection metrics operate on score matrices of shape ``[S, K]``.
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Any

import numpy as np
import torch


def _as_numpy_1d(values: Any, *, name: str) -> np.ndarray:
    """Convert an input tensor/array/list into a 1D NumPy float64 array."""
    if isinstance(values, torch.Tensor):
        array = values.detach().cpu().numpy()
    else:
        array = np.asarray(values)

    if array.ndim == 0:
        array = array.reshape(1)

    if array.ndim != 1:
        raise ValueError(f"{name} must be a 1D tensor/array, got shape {array.shape}.")

    return np.asarray(array, dtype=np.float64)


def _as_numpy_2d(values: Any, *, name: str) -> np.ndarray:
    """Convert an input tensor/array/list into a 2D NumPy float64 array."""
    if isinstance(values, torch.Tensor):
        array = values.detach().cpu().numpy()
    else:
        array = np.asarray(values)

    if array.ndim == 1:
        array = array.reshape(1, -1)

    if array.ndim != 2:
        raise ValueError(f"{name} must be a 2D tensor/array, got shape {array.shape}.")

    return np.asarray(array, dtype=np.float64)


def _as_metric_vector(values: Any, *, name: str) -> np.ndarray:
    """Convert a non-empty numeric per-scene vector to finite float64 values."""
    if isinstance(values, torch.Tensor):
        array = values.detach().cpu().numpy()
    else:
        array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError(f"{name} must be a 1D array, got shape {array.shape}.")
    if array.size == 0:
        raise ValueError(f"{name} cannot be empty.")
    if array.dtype.kind not in "biuf":
        raise TypeError(f"{name} must contain real numeric or boolean values.")
    result = np.asarray(array, dtype=np.float64)
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must contain only finite values.")
    return result


def _as_index_vector(values: Any, *, name: str) -> np.ndarray:
    """Convert a non-empty one-dimensional integer index vector."""
    if isinstance(values, torch.Tensor):
        array = values.detach().cpu().numpy()
    else:
        array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError(f"{name} must be a 1D array, got shape {array.shape}.")
    if array.size == 0:
        raise ValueError(f"{name} cannot be empty.")
    if not np.issubdtype(array.dtype, np.integer):
        raise TypeError(f"{name} must contain integer indices.")
    if np.any(array < 0):
        raise ValueError(f"{name} indices must be non-negative.")
    return array.astype(np.int64, copy=False)


def _score_matrix(scores: Any) -> np.ndarray:
    """Return a finite, non-empty score matrix using float64 values."""
    matrix = _as_numpy_2d(scores, name="scores")
    if matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError("scores must contain at least one scene and one hypothesis.")
    if not np.isfinite(matrix).all():
        raise ValueError("scores must contain only finite values.")
    return matrix


def _validate_same_length(y_true: np.ndarray, y_pred: np.ndarray) -> None:
    """Ensure regression targets and predictions have matching lengths."""
    if y_true.shape[0] != y_pred.shape[0]:
        raise ValueError(
            "y_true and y_pred must have the same length; "
            f"got {y_true.shape[0]} and {y_pred.shape[0]}."
        )

    if y_true.size == 0:
        raise ValueError("Regression metrics cannot be computed on an empty array.")


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """Return average ranks for a 1D array, preserving tie handling.

    Ties are assigned the average of the tied positions, which is the standard approach
    for Spearman rank correlation and ranking metrics under equal scores.
    """
    values = np.asarray(values, dtype=np.float64)
    n = values.size
    if n == 0:
        raise ValueError("Cannot rank an empty array.")

    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    start = 0

    while start < n:
        end = start + 1
        while end < n and values[order[end]] == values[order[start]]:
            end += 1

        avg_rank = 0.5 * (start + 1 + end)
        for idx in range(start, end):
            ranks[order[idx]] = avg_rank
        start = end

    return ranks


def mae(y_true: Any, y_pred: Any) -> float:
    """Compute the mean absolute error (MAE).

    MAE is the average absolute difference between the predicted and target values:

        MAE = (1 / N) * sum_i |y_i - yhat_i|

    Returns a plain Python float.
    """
    true = _as_numpy_1d(y_true, name="y_true")
    pred = _as_numpy_1d(y_pred, name="y_pred")
    _validate_same_length(true, pred)
    return float(np.mean(np.abs(true - pred)))


def mse(y_true: Any, y_pred: Any) -> float:
    """Compute the mean squared error (MSE).

    MSE is the average squared difference between the predicted and target values:

        MSE = (1 / N) * sum_i (y_i - yhat_i)^2

    Returns a plain Python float.
    """
    true = _as_numpy_1d(y_true, name="y_true")
    pred = _as_numpy_1d(y_pred, name="y_pred")
    _validate_same_length(true, pred)
    return float(np.mean((true - pred) ** 2))


def rmse(y_true: Any, y_pred: Any) -> float:
    """Compute the root mean squared error (RMSE).

    RMSE is the square root of the MSE and is useful because it is on the same scale as
    the target variable:

        RMSE = sqrt((1 / N) * sum_i (y_i - yhat_i)^2)

    Returns a plain Python float.
    """
    true = _as_numpy_1d(y_true, name="y_true")
    pred = _as_numpy_1d(y_pred, name="y_pred")
    _validate_same_length(true, pred)
    return float(np.sqrt(np.mean((true - pred) ** 2)))


def pearson_correlation(y_true: Any, y_pred: Any) -> float:
    """Compute Pearson correlation if it is statistically valid.

    Pearson correlation is the linear correlation coefficient between two variables:

        corr = sum((x - x̄)(y - ȳ)) / sqrt(sum((x - x̄)^2) * sum((y - ȳ)^2))

    This metric is undefined when either sequence is constant or when the variance is
    zero. In those cases, the function returns ``float('nan')`` instead of producing an
    invalid numeric result.

    Returns a plain Python float or ``nan`` when the correlation is undefined.
    """
    true = _as_numpy_1d(y_true, name="y_true")
    pred = _as_numpy_1d(y_pred, name="y_pred")
    _validate_same_length(true, pred)

    if true.size < 2:
        return float("nan")

    x_centered = true - np.mean(true)
    y_centered = pred - np.mean(pred)

    if np.allclose(x_centered, 0.0) or np.allclose(y_centered, 0.0):
        return float("nan")

    denom = np.linalg.norm(x_centered) * np.linalg.norm(y_centered)
    if np.isclose(denom, 0.0):
        return float("nan")

    corr = float(np.dot(x_centered, y_centered) / denom)
    return corr


def spearman_rank_correlation(y_true: Any, y_pred: Any) -> float:
    """Compute Spearman rank correlation with tie-aware ranking.

    Spearman correlation is the Pearson correlation of the rank-transformed values. It
    measures monotonic agreement rather than linear agreement and is more robust to
    nonlinearity or small monotonic changes.

    Both inputs use the higher-is-better convention: larger values are assigned higher
    ranks. For a lower-is-better quantity such as consensus distance, pass its negation.

    Ties are handled using the average-rank convention, so equal scores receive the same
    average rank before applying the Pearson correlation. If the rank vectors are
    constant (e.g., all scores are identical), the result is undefined and this function
    returns ``float('nan')``.

    Returns a plain Python float or ``nan`` when undefined.
    """
    true = _as_numpy_1d(y_true, name="y_true")
    pred = _as_numpy_1d(y_pred, name="y_pred")
    _validate_same_length(true, pred)

    ranks_true = _average_ranks(true)
    ranks_pred = _average_ranks(pred)
    return pearson_correlation(ranks_true, ranks_pred)


def top1_selection_accuracy(target_scores: Any, predicted_scores: Any) -> float:
    """Compute top-1 selection accuracy for five-hypothesis scoring.

    For each sample, the selected hypothesis is the index of the maximum score:

        argmax(predicted_scores[i])

    The target-best hypothesis is similarly determined by

        argmax(target_scores[i])

    The metric is then the mean of the indicator that the model selected the same
    hypothesis as the target-best one:

        mean(argmax(predicted_scores) == argmax(target_scores))

    When there are ties, ``np.argmax`` chooses the first occurrence in the row, which is
    a deterministic and reasonable tie-breaking rule. This matches the usual semantics of
    ``argmax`` in NumPy and PyTorch.

    Returns a plain Python float in the range ``[0.0, 1.0]``.
    """
    target = _as_numpy_2d(target_scores, name="target_scores")
    pred = _as_numpy_2d(predicted_scores, name="predicted_scores")

    if target.shape != pred.shape:
        raise ValueError(
            "target_scores and predicted_scores must have identical shapes; "
            f"got {target.shape} and {pred.shape}."
        )

    if target.size == 0:
        raise ValueError("Selection metrics cannot be computed on an empty batch.")

    target_best = np.argmax(target, axis=1)
    pred_best = np.argmax(pred, axis=1)
    return float(np.mean(pred_best == target_best))


def _average_ranks_descending(row: np.ndarray) -> np.ndarray:
    """Return average rank positions for a single row in descending score order.

    A larger score is ranked as a more preferred hypothesis. In the presence of ties,
    equal scores receive the average rank of their tied positions. For example, scores
    ``[0.9, 0.9, 0.3]`` receive ranks ``[1.5, 1.5, 3.0]`` when ranked in descending order.
    """
    n = row.size
    order = np.argsort(-row, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    start = 0

    while start < n:
        end = start + 1
        while end < n and row[order[end]] == row[order[start]]:
            end += 1

        avg_rank = 0.5 * (start + 1 + end)
        for idx in range(start, end):
            ranks[order[idx]] = avg_rank
        start = end

    return ranks


def rank_of_best(scores: Any, target_best: Any) -> np.ndarray:
    """Return each target-best hypothesis' 1-indexed, tie-aware rank.

    Scores use the higher-is-better convention. Equal scores receive the average
    of their occupied ranks.
    """
    matrix = _score_matrix(scores)
    targets = _as_index_vector(target_best, name="target_best")
    if targets.shape[0] != matrix.shape[0]:
        raise ValueError(
            "scores and target_best must have the same number of scenes; "
            f"got {matrix.shape[0]} and {targets.shape[0]}."
        )
    if np.any(targets >= matrix.shape[1]):
        raise ValueError(
            f"target_best indices must be in [0, {matrix.shape[1]})."
        )
    ranks = np.empty(matrix.shape[0], dtype=np.float64)
    for scene_index, row in enumerate(matrix):
        ranks[scene_index] = _average_ranks_descending(row)[targets[scene_index]]
    return ranks


def top_k_accuracy(scores: Any, target_best: Any, k: int) -> float:
    """Compute top-k accuracy using tie-aware average ranks and higher-is-better scores."""
    matrix = _score_matrix(scores)
    if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)):
        raise TypeError(f"k must be an integer, got {k!r}.")
    if not 1 <= k <= matrix.shape[1]:
        raise ValueError(f"k must be in [1, {matrix.shape[1]}], got {k!r}.")
    return float(np.mean(rank_of_best(matrix, target_best) <= int(k)))


def per_scene_correct(selected: Any, target_best: Any) -> np.ndarray:
    """Return a boolean correctness value for each selected scene."""
    selected_indices = _as_index_vector(selected, name="selected")
    target_indices = _as_index_vector(target_best, name="target_best")
    if selected_indices.shape != target_indices.shape:
        raise ValueError(
            "selected and target_best must have matching shapes; "
            f"got {selected_indices.shape} and {target_indices.shape}."
        )
    return selected_indices == target_indices


def mean_rank_of_best_hypothesis(target_scores: Any, predicted_scores: Any) -> float:
    """Compute the average rank of the ground-truth-best hypothesis.

    For each sample, the ground-truth-best hypothesis is the index of the maximum value in
    the target score row:

        argmax(target_scores[i])

    Target and predicted scores follow the higher-is-better convention. The predicted
    ranking is formed by sorting the predicted scores in descending order, with average
    ranks assigned to tied scores. The rank of the target-best hypothesis is then measured
    among the predicted hypotheses, and the final metric is the mean across all samples.
    The returned rank is lower-is-better (rank 1 is best), even though the input scores
    themselves use higher-is-better semantics.

    This metric is useful for evaluating whether the most relevant hypothesis is also the
    best-ranked hypothesis under the model's predictions.

    Returns a plain Python float representing the mean rank position, where smaller is
    better. The rank is 1-indexed (first hypothesis is rank 1).
    """
    target = _as_numpy_2d(target_scores, name="target_scores")
    pred = _as_numpy_2d(predicted_scores, name="predicted_scores")

    if target.shape != pred.shape:
        raise ValueError(
            "target_scores and predicted_scores must have identical shapes; "
            f"got {target.shape} and {pred.shape}."
        )

    if target.size == 0:
        raise ValueError("Selection metrics cannot be computed on an empty batch.")

    if target.shape[1] == 0:
        raise ValueError("Each sample must contain at least one hypothesis score.")

    ranks = []
    for i in range(target.shape[0]):
        gt_best_index = int(np.argmax(target[i]))
        row_ranks = _average_ranks_descending(pred[i])
        rank_of_best = float(row_ranks[gt_best_index])
        ranks.append(rank_of_best)

    return float(np.mean(ranks))


def bootstrap_ci(
    per_scene_correct: np.ndarray,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Estimate a per-scene metric mean and its percentile bootstrap CI.

    The historical argument name ``per_scene_correct`` is retained for compatibility,
    but any finite real-valued per-scene metric is accepted. Scenes are resampled with
    replacement, preserving each scene as the unit of analysis.

    Returns the observed mean metric and the two-sided percentile interval at
    confidence level ``1 - alpha``.
    """
    values = _as_metric_vector(per_scene_correct, name="per_scene metric")
    if isinstance(n_boot, bool) or not isinstance(n_boot, (int, np.integer)) or n_boot <= 0:
        raise ValueError(f"n_boot must be a positive integer, got {n_boot!r}.")
    if (
        isinstance(alpha, (bool, np.bool_))
        or not isinstance(alpha, (int, float, np.integer, np.floating))
        or not np.isfinite(alpha)
        or not 0.0 < alpha < 1.0
    ):
        raise ValueError(f"alpha must be finite and in (0, 1), got {alpha!r}.")
    rng = np.random.default_rng(seed)
    bootstrap_means = np.empty(int(n_boot), dtype=np.float64)
    scene_count = values.size
    for iteration in range(int(n_boot)):
        sample_indices = rng.integers(0, scene_count, size=scene_count)
        bootstrap_means[iteration] = values[sample_indices].mean()

    low, high = np.quantile(bootstrap_means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(values.mean()), float(low), float(high)


def paired_bootstrap_diff(
    correct_a: Any,
    correct_b: Any,
    n_boot: int = 10000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Bootstrap the paired per-scene mean difference ``A - B``.

    Each resample draws scene indices once and applies them to both methods,
    preserving the pairing between their outcomes.
    """
    values_a = _as_metric_vector(correct_a, name="correct_a")
    values_b = _as_metric_vector(correct_b, name="correct_b")
    if values_a.shape != values_b.shape:
        raise ValueError(
            "correct_a and correct_b must have matching shapes; "
            f"got {values_a.shape} and {values_b.shape}."
        )
    return bootstrap_ci(values_a - values_b, n_boot=n_boot, seed=seed)


def _binary_vector(values: Any, *, name: str) -> np.ndarray:
    vector = _as_metric_vector(values, name=name)
    if not np.isin(vector, (0.0, 1.0)).all():
        raise ValueError(f"{name} must contain only boolean or 0/1 values.")
    return vector.astype(bool)


def mcnemar_exact(correct_a: Any, correct_b: Any) -> dict[str, float | int]:
    """Run a two-sided exact McNemar test on paired binary correctness values."""
    values_a = _binary_vector(correct_a, name="correct_a")
    values_b = _binary_vector(correct_b, name="correct_b")
    if values_a.shape != values_b.shape:
        raise ValueError(
            "correct_a and correct_b must have matching shapes; "
            f"got {values_a.shape} and {values_b.shape}."
        )
    a_only = int(np.count_nonzero(values_a & ~values_b))
    b_only = int(np.count_nonzero(~values_a & values_b))
    discordant = a_only + b_only
    if discordant == 0:
        p_value = 1.0
    else:
        lower_tail = sum(math.comb(discordant, index) for index in range(min(a_only, b_only) + 1))
        p_value = min(
            1.0,
            float(Fraction(2 * lower_tail, 1 << discordant)),
        )
    return {"a_only": a_only, "b_only": b_only, "p_value": p_value}


def wilcoxon_rank_diff(rank_a: Any, rank_b: Any) -> dict[str, float]:
    """Compare paired per-scene ranks with a two-sided signed-rank test.

    Zero differences are removed. Absolute differences receive average ranks,
    with an exact sign-flip p-value for up to 30 nonzero differences and a
    tie-aware normal approximation for larger samples.
    """
    values_a = _as_metric_vector(rank_a, name="rank_a")
    values_b = _as_metric_vector(rank_b, name="rank_b")
    if values_a.shape != values_b.shape:
        raise ValueError(
            "rank_a and rank_b must have matching shapes; "
            f"got {values_a.shape} and {values_b.shape}."
        )
    differences = values_a - values_b
    nonzero = differences != 0
    differences = differences[nonzero]
    if differences.size == 0:
        return {"statistic": 0.0, "p_value": 1.0}

    signed_ranks = _average_ranks(np.abs(differences))
    positive_sum = float(signed_ranks[differences > 0].sum())
    total_rank = float(signed_ranks.sum())
    statistic = min(positive_sum, total_rank - positive_sum)
    if differences.size <= 30:
        scaled_ranks = np.rint(2.0 * signed_ranks).astype(np.int64)
        total_scaled_rank = int(scaled_ranks.sum())
        subset_counts = [0] * (total_scaled_rank + 1)
        subset_counts[0] = 1
        reachable = 0
        for scaled_rank in scaled_ranks:
            for subtotal in range(reachable, -1, -1):
                subset_counts[subtotal + int(scaled_rank)] += subset_counts[subtotal]
            reachable += int(scaled_rank)
        observed_positive = int(np.rint(2.0 * positive_sum))
        lower_tail = min(observed_positive, total_scaled_rank - observed_positive)
        tail_count = sum(subset_counts[: lower_tail + 1])
        p_value = min(
            1.0,
            float(Fraction(2 * tail_count, 1 << int(differences.size))),
        )
        return {"statistic": float(statistic), "p_value": p_value}

    variance = float(np.square(signed_ranks).sum() / 4.0)
    mean = total_rank / 2.0
    z_score = abs(positive_sum - mean) / math.sqrt(variance)
    p_value = math.erfc(z_score / math.sqrt(2.0))
    return {"statistic": float(statistic), "p_value": float(p_value)}


def per_position_selection_counts(selected: np.ndarray, K: int) -> np.ndarray:
    """Count selected hypothesis indices to diagnose index-position bias.

    ``selected`` contains one zero-based selection index per scene. The returned
    integer array has length ``K``, including zeros for never-selected positions.
    """
    if isinstance(K, bool) or not isinstance(K, (int, np.integer)) or K <= 0:
        raise ValueError(f"K must be a positive integer, got {K!r}.")
    indices = np.asarray(selected)
    if indices.ndim != 1:
        raise ValueError(f"selected must be a 1D array, got shape {indices.shape}.")
    if indices.size == 0:
        raise ValueError("selected cannot be empty.")
    if not np.issubdtype(indices.dtype, np.integer):
        raise TypeError("selected must contain integer hypothesis indices.")
    if np.any(indices < 0) or np.any(indices >= K):
        raise ValueError(f"selected indices must be in [0, {K}).")
    return np.bincount(indices.astype(np.int64, copy=False), minlength=int(K))


def regression_metrics(y_true: Any, y_pred: Any) -> dict[str, float]:
    """Return a dictionary of standard regression metrics.

    This helper is a convenience wrapper for evaluation pipelines that want a single
    dictionary containing MAE, MSE, RMSE, and Pearson correlation.
    """
    return {
        "mae": mae(y_true, y_pred),
        "mse": mse(y_true, y_pred),
        "rmse": rmse(y_true, y_pred),
        "pearson": pearson_correlation(y_true, y_pred),
    }


def selection_metrics(target_scores: Any, predicted_scores: Any) -> dict[str, float]:
    """Return a dictionary of five-hypothesis selection metrics.

    The dictionary includes the top-1 selection accuracy and the mean rank of the
    ground-truth-best hypothesis. These metrics are computed row-wise for batches of
    candidate hypothesis scores of shape ``[B, 5]``.
    """
    return {
        "top1_accuracy": top1_selection_accuracy(target_scores, predicted_scores),
        "mean_rank_of_best_hypothesis": mean_rank_of_best_hypothesis(target_scores, predicted_scores),
    }


__all__ = [
    "mae",
    "mse",
    "rmse",
    "pearson_correlation",
    "spearman_rank_correlation",
    "top1_selection_accuracy",
    "mean_rank_of_best_hypothesis",
    "top_k_accuracy",
    "rank_of_best",
    "per_scene_correct",
    "bootstrap_ci",
    "paired_bootstrap_diff",
    "mcnemar_exact",
    "wilcoxon_rank_diff",
    "per_position_selection_counts",
    "regression_metrics",
    "selection_metrics",
]

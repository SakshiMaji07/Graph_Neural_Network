"""Random hypothesis-selection baseline and random ranking scores."""

from __future__ import annotations

import torch
from torch import Tensor


def _validate_positive_integer(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")


def _generator_device(generator: torch.Generator | None) -> torch.device:
    return torch.device("cpu") if generator is None else torch.device(generator.device)


def random_select(
    batch_size: int,
    K: int,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Uniformly select one of ``K`` hypotheses for each batch item.

    The returned indices are ``torch.long`` and reside on the generator's
    device, or on CPU when no generator is supplied.
    """
    _validate_positive_integer(batch_size, "batch_size")
    _validate_positive_integer(K, "K")
    return torch.randint(
        low=0,
        high=K,
        size=(batch_size,),
        dtype=torch.long,
        device=_generator_device(generator),
        generator=generator,
    )


def expected_random_top1(K: int) -> float:
    """Return the analytic top-1 accuracy of uniform random selection."""
    _validate_positive_integer(K, "K")
    return 1.0 / K


def random_scores(
    batch_size: int,
    K: int,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Generate independent continuous random scores for ranking hypotheses.

    Scores are uniform on ``[0, 1)`` and have shape ``[batch_size, K]``.
    As in the evaluation metrics, higher values should represent better ranks.
    Supplying a seeded generator makes the scores reproducible.
    """
    _validate_positive_integer(batch_size, "batch_size")
    _validate_positive_integer(K, "K")
    scores = torch.rand(
        (batch_size, K),
        dtype=torch.float32,
        device=_generator_device(generator),
        generator=generator,
    )
    if not bool(torch.isfinite(scores).all()):
        raise RuntimeError("Random score generation produced non-finite values.")
    return scores


__all__ = ["random_select", "expected_random_top1", "random_scores"]
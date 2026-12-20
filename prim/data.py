"""Batch sampling for next-token training on a flat token stream."""

from __future__ import annotations

import numpy as np


def sample_batch(
    tokens: np.ndarray,
    batch_size: int,
    context_size: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Return random (inputs, targets) windows; targets are inputs shifted by one."""
    tokens = np.asarray(tokens, dtype=np.int64)
    max_start = tokens.size - context_size - 1
    if batch_size < 1 or context_size < 1:
        raise ValueError("batch_size and context_size must be positive")
    if max_start < 0:
        raise ValueError(
            f"token stream has {tokens.size} tokens, need at least {context_size + 1}"
        )
    starts = rng.integers(0, max_start + 1, size=batch_size)
    offsets = starts[:, None] + np.arange(context_size + 1)[None, :]
    windows = tokens[offsets]
    return windows[:, :-1], windows[:, 1:]


def fixed_batches(
    tokens: np.ndarray,
    batch_size: int,
    context_size: int,
    num_batches: int,
    seed: int = 0,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return a fixed list of validation batches so loss is comparable over time."""
    rng = np.random.default_rng(seed)
    return [
        sample_batch(tokens, batch_size, context_size, rng)
        for _ in range(num_batches)
    ]

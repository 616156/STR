from __future__ import annotations

from typing import Iterable

import numpy as np


def mean(values: Iterable[float]) -> float:
    vals = list(values)
    return float(sum(vals) / len(vals)) if vals else 0.0


def paired_bootstrap_ci(
    base: list[float],
    other: list[float],
    *,
    samples: int,
    confidence_level: float,
    seed: int,
) -> tuple[float, float]:
    if len(base) != len(other):
        raise ValueError("base and other must have the same length")
    n = len(base)
    if n == 0:
        return (0.0, 0.0)
    diffs = np.asarray(other, dtype=np.float64) - np.asarray(base, dtype=np.float64)
    rng = np.random.default_rng(seed)
    boot = np.empty(samples, dtype=np.float64)
    for i in range(samples):
        idx = rng.integers(0, n, size=n)
        boot[i] = float(diffs[idx].mean())
    alpha = 1.0 - confidence_level
    low, high = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    return float(low), float(high)

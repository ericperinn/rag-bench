"""Bootstrap confidence intervals, so the dashboard can tell a real gain from noise."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

N_RESAMPLES = 2000


@dataclass(frozen=True)
class Estimate:
    mean: float
    low: float
    high: float

    @property
    def excludes_zero(self) -> bool:
        return self.low > 0 or self.high < 0


def bootstrap_mean(values, n: int = N_RESAMPLES, seed: int = 0, alpha: float = 0.05) -> Estimate:
    x = np.asarray(values, dtype=float)
    if x.size == 0:
        return Estimate(float("nan"), float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(n, x.size))
    means = x[idx].mean(axis=1)
    low, high = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return Estimate(float(x.mean()), float(low), float(high))


def paired_bootstrap_diff(a, b, n: int = N_RESAMPLES, seed: int = 0) -> Estimate:
    """Mean of a - b over the same questions, with a CI that respects the pairing."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("paired samples must have the same shape")
    return bootstrap_mean(a - b, n=n, seed=seed)


def cohen_kappa(a: list, b: list) -> float:
    """Agreement between two raters on categorical labels, corrected for chance."""
    if len(a) != len(b) or not a:
        raise ValueError("need two equally long, non-empty label lists")
    labels = sorted(set(a) | set(b))
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    expected = sum((a.count(lab) / n) * (b.count(lab) / n) for lab in labels)
    if expected == 1:
        return 1.0
    return (observed - expected) / (1 - expected)

"""Frozen Shrink-half reference for one source-by-day/condition stratum."""

from dataclasses import dataclass
import warnings

import numpy as np

from . import _math as adapt
from .events import probabilities


def _probs(p, k=None):
    p = np.asarray(p)
    if p.dtype.kind not in "iuf":
        raise ValueError("Expected numeric class probabilities")
    if p.dtype.kind == "f" and p.dtype.itemsize == 4 and p.ndim == 2:
        p = p.astype(float)
        if np.all(abs(p.sum(1) - 1) < 2e-6):
            p /= p.sum(1, keepdims=True)
    p = p.astype(float, copy=False)
    if (
        p.ndim != 2
        or not len(p)
        or p.shape[1] < 2
        or (k is not None and p.shape[1] != k)
        or not np.all(p > 0)
        or not np.all(abs(p.sum(1) - 1) <= 1e-10)
    ):
        raise ValueError(
            "Expected a positive matrix of matching class probabilities summing to one"
        )
    return p


def _counts(x, shape):
    x = np.asarray(x)
    if (
        x.shape != shape
        or x.dtype.kind not in "iuf"
        or not np.all(np.isfinite(x))
        or np.any(x < 0)
        or np.any(x != np.floor(x))
        or np.any(x > 10**6)
    ):
        raise ValueError("Expected a matching, nonnegative integer count matrix")
    x = x.astype(np.int64)
    if not np.all((x.sum(1) > 0) & (x.sum(1) <= 10**6)):
        raise ValueError("Each observed well needs 1 to 1000000 counts")
    return x


@dataclass(frozen=True)
class Forecast:
    p: np.ndarray
    alpha: float
    n1: np.ndarray
    n2: np.ndarray
    blocks: np.ndarray
    w = 0.5

    @property
    def prob_j(self):
        return self.blocks.mean(1)

    @property
    def expected_d(self):
        """Model expectation. An observed corrected D needs both depths >= 2."""
        return 2 * (1 - self.w) / (1 + self.alpha) * (1 - (self.p**2).sum(1))

    def logpmf(self, a, b):
        """Natural log of the paired conditional count mass, including constants."""
        a, b = _counts(a, self.p.shape), _counts(b, self.p.shape)
        if not np.array_equal(a.sum(1), self.n1) or not np.array_equal(
            b.sum(1), self.n2
        ):
            raise ValueError("Outcomes must have the same well totals as the forecast")
        return adapt.mixture(*adapt.loglik(a, b, self.p, self.alpha), self.w)


@dataclass(frozen=True)
class ShrinkHalf:
    shrink: float
    alpha: float
    ratio: np.ndarray
    population: np.ndarray
    cv_loss: np.ndarray
    w = 0.5

    def adjust(self, p):
        """Return the calibrated means, in the original class order."""
        x = _probs(p, len(self.ratio)) * self.ratio
        mean = x / x.sum(1, keepdims=True)
        return (1 - self.shrink) * mean + self.shrink * self.population

    def logpmf(self, p, a, b):
        """Score paired counts at their observed totals without computing event draws."""
        q = self.adjust(p)
        a, b = _counts(a, q.shape), _counts(b, q.shape)
        return adapt.mixture(*adapt.loglik(a, b, q, self.alpha), self.w)

    def predict(self, p, n1, n2, seeds=None, *, draws=8192, backend="numpy"):
        """Predict at given observed well totals. Use stable seeds for deep pairs."""
        q = self.adjust(p)
        if seeds is None:
            seeds = np.arange(len(q), dtype=np.uint64) + 20261213
        n1, n2 = np.array(n1), np.array(n2)
        for v in [n1, n2]:
            if (
                v.shape != (len(q),)
                or v.dtype.kind not in "iu"
                or np.any(v < 1)
                or np.any(v > 10**6)
            ):
                raise ValueError("Expected integer depth vectors in [1, 1000000]")
        seeds = np.asarray(seeds, dtype=object)
        if seeds.shape != (len(q),) or any(
            not isinstance(x, (int, np.integer)) or not 0 <= int(x) < 2**64
            for x in seeds
        ):
            raise ValueError("Expected one unsigned 64-bit integer seed per record")
        blocks = probabilities(
            q,
            self.alpha,
            n1,
            n2,
            seeds.astype(np.uint64),
            int(draws) if isinstance(draws, np.integer) else draws,
            backend,
        )
        return Forecast(q, self.alpha, n1, n2, blocks)


def fit(p, a, b):
    """Fit only the fixed reference. Supply distinct families in fixed priority order."""
    p = _probs(p)
    m = len(p)
    if m < 4:
        raise ValueError(
            "Four-fold calibration requires at least four distinct families"
        )
    a, b = _counts(a, p.shape), _counts(b, p.shape)
    y = 0.5 * (a / a.sum(1, keepdims=True) + b / b.sum(1, keepdims=True))
    inner = np.arange(m) % 4
    mean, pop = np.empty_like(p), np.empty_like(p)
    for h in range(4):
        train, valid = inner != h, inner == h
        mean[valid], pop[valid] = adapt.update(y[train], p[train], p[valid])
    grid = mean[None] + adapt.SHRINK[:, None, None] * (pop - mean)[None]
    loss = -(y * np.log(grid)).sum(axis=(-1, -2)) / m
    j = adapt.choose(loss)
    if np.all(a.sum(1) == 1) and np.all(b.sum(1) == 1):
        warnings.warn(
            "All calibration pairs have singleton wells. The marginal likelihood "
            "is flat in alpha. Treat the upper limit as a convention only.",
            RuntimeWarning,
            stacklevel=2,
        )
        alpha = 1e5
    else:
        alpha = adapt.concentration(a, b, grid[j])
    num = y.sum(0) + 0.5
    return ShrinkHalf(
        float(adapt.SHRINK[j]), alpha, num / (p.sum(0) + 0.5), num / num.sum(), loss
    )

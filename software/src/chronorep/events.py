"""Exact and simulated conditional matching probabilities for a fixed half mixture."""

import numpy as np
from scipy.signal import convolve2d


def _coeff(z, n, m):
    """Rising factorial (z)_{a+b} / (a! b!), a<=n and b<=m."""
    i = np.arange(n + m)
    rising = np.r_[1.0, np.cumprod(z + i)]
    fact = np.r_[1.0, np.cumprod(i + 1.0)]
    return rising[np.add.outer(np.arange(n + 1), np.arange(m + 1))] / (
        fact[: n + 1, None] * fact[None, : m + 1]
    )


def _winners(coef, norm, n, m):
    """When m=0 this is the single-well probability vector."""
    k = len(coef)
    prob = np.zeros(k)
    for r in range(min(2, n), n + 1):
        for s in range(min(2, m), m + 1):
            x, y = n - r, m - s
            if x > (r - 1) * (k - 1) or y > max(s - 1, 0) * (k - 1):
                continue
            # Each other class must have strictly smaller counts in both
            # wells. Multiply their truncated generating functions.
            terms = coef[:, : min(r, x + 1), : min(max(s, 1), y + 1)]
            prefix = [np.ones((1, 1))]
            for term in terms[:-1]:
                prefix.append(convolve2d(prefix[-1], term)[: x + 1, : y + 1])
            suffix = np.ones((1, 1))
            for j in range(k - 1, -1, -1):
                prob[j] += coef[j, r, s] * convolve2d(prefix[j], suffix)[x, y]
                if j:
                    suffix = convolve2d(suffix, terms[j])[: x + 1, : y + 1]
    return prob / norm[n, m]


def _exact(p, alpha, n, m):
    n, m = max(n, m), min(n, m)
    if n == 1:
        return 0.5 * (p @ p + (1 + alpha * (p @ p)) / (1 + alpha))
    c = np.stack([_coeff(alpha * q, n, m) for q in p])
    norm = _coeff(alpha, n, m)
    a = _winners(c, norm, n, 0)
    b = a if m == n else _winners(c, norm, m, 0)
    return np.clip(0.5 * (a @ b + _winners(c, norm, n, m).sum()), 0.0, 1.0)


def _sim(p, alpha, n, m, seed, draws):
    """Vectorized Pólya-urn prediction with bounded memory per simulation batch."""
    n, m = max(n, m), min(n, m)
    rng = np.random.default_rng(seed)
    cdf = p.cumsum()
    cdf[-1] = 1.0
    # Store count vectors only. Conditional inverse CDF uses the previous
    # counts as increments of the Dirichlet parameters.
    k = len(p)
    block = draws // 8
    hits = np.zeros(8)
    per = min(4096, max(1, 1_000_000 // k))
    base = alpha * cdf

    def update(counts, u, t, previous=None):
        limits = counts.cumsum(axis=1) + base
        if previous is not None:
            limits += previous
        index = (u[:, None] * (t + alpha) >= limits[:, :-1]).sum(1)
        counts[np.arange(len(u)), index] += 1

    def leaders(counts):
        return counts.argmax(1), (counts == counts.max(1, keepdims=True)).sum(1) == 1

    for start in range(0, draws, per):
        size = min(draws - start, per)
        a = np.zeros((size, k), dtype=np.int64)
        for j in range(n):
            update(a, rng.random(size), j)
        prefix = a.cumsum(axis=1)
        i, s = np.zeros_like(a), np.zeros_like(a)
        for j in range(m):
            u = rng.random(size)
            update(i, u, j)
            update(s, u, n + j, prefix)
        winner, unique = leaders(a)
        for counts in [i, s]:
            other, valid = leaders(counts)
            ok = unique & valid & (winner == other)
            hits += np.bincount(
                (start + np.arange(size)) // block, weights=ok, minlength=8
            )
    return hits / (2 * block)


def probabilities(p, alpha, n1, n2, seeds, draws, backend):
    if not isinstance(draws, (int, np.integer)) or not 0 < draws < 2**32 or draws % 8:
        raise ValueError("draws must be a positive multiple of eight below 2**32")
    if backend == "archive":
        from .event_kernel import blocks

        i, s = blocks(p, alpha, n1, n2, seeds, draws)
        return 0.5 * (i + s)
    if backend != "numpy":
        raise ValueError("backend must be 'numpy' or 'archive'")
    out = np.empty((len(p), 8))
    for row, (q, n, m, seed) in enumerate(zip(p, n1, n2, seeds)):
        if max(n, m) <= 8:
            out[row] = _exact(q, alpha, int(n), int(m))
        else:
            out[row] = _sim(q, alpha, int(n), int(m), seed, draws)
    return out

"""Frozen calibration equations from the 13 December 2026 development analysis."""

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import gammaln

SHRINK = np.array([1.0, 0.75, 0.5, 0.25, 0.0])


def choose(loss):
    return int(np.flatnonzero(loss <= np.min(loss) + 1e-12)[0])


def update(y, p, test):
    num = y.sum(0) + 0.5
    raw = test * (num / (p.sum(0) + 0.5))
    return raw / raw.sum(1, keepdims=True), np.broadcast_to(num / num.sum(), test.shape)


def loglik(a, b, p, alpha):
    """Log masses under independent and shared latent compositions, with constants."""
    u = alpha * p

    def lm(t):
        return (
            (gammaln(u + t) - gammaln(u)).sum(1)
            + gammaln(alpha)
            - gammaln(alpha + t.sum(1))
        )

    def c(t):
        return gammaln(t.sum(1) + 1) - gammaln(t + 1).sum(1)

    constant = c(a) + c(b)
    return constant + lm(a) + lm(b), constant + lm(a + b)


def mixture(li, ls, w):
    if w == 1:
        return ls
    if w == 0:
        return li
    return np.logaddexp(li + np.log1p(-w), ls + np.log(w))


def concentration(a, b, p):
    # Terms constant in alpha drop out of the marginal objective.
    depth = np.r_[a.sum(1), b.sum(1)]

    def objective(t):
        alpha = np.exp(t)
        x = alpha * p
        return (
            gammaln(alpha + depth).sum()
            - len(depth) * gammaln(alpha)
            - (gammaln(x + a) + gammaln(x + b) - 2 * gammaln(x)).sum()
        )

    opt = minimize_scalar(
        objective,
        method="bounded",
        bounds=np.log([0.005, 1.0e5]),
        options={"xatol": 1e-6},
    )
    if not opt.success or not np.isfinite(opt.fun):
        raise ArithmeticError(opt.message)
    return float(np.exp(opt.x))

"""Matched controls, with original target calibration helpers from adapt.py."""
import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, gammaln, softmax
from scipy.special import roots_jacobi
from functools import lru_cache

RIDGE = (10., 1., .1)
SHRINK = np.array([1., .75, .5, .25, 0.])


def choose(loss):
    return int(np.flatnonzero(loss <= np.min(loss) + 1e-12)[0])


def update(y, p, test):
    num = y.sum(0) + .5
    raw = test * (num / (p.sum(0) + .5))
    return raw / raw.sum(1, keepdims=True), np.broadcast_to(num / num.sum(), test.shape)


def pcs(gram, tr, te, dim):
    """Dual PCA. No centering, scaling or selection uses a validation/test row."""
    g = gram[np.ix_(tr, tr)]
    center = g.mean(axis=0)
    def centered(h):
        return h - center - h.mean(1, keepdims=True) + center.mean()
    t = centered(g)
    d, u = np.linalg.eigh(t)
    keep = np.flatnonzero(d > max(d[-1]*1e-10, 1e-10))[::-1][:dim]
    if not len(keep):
        return np.empty((len(tr), 0)), np.empty((len(te), 0))
    proj = u[:, keep] / np.sqrt(d[keep] * d[keep].mean() / len(tr))
    return t @ proj, centered(gram[np.ix_(te, tr)]) @ proj


def regress(z, ztest, y, lam, offset=0., extra=0.):
    """Fractional multinomial log likelihood, or a one-logit binomial head."""
    n = len(z)
    x = np.column_stack([np.ones(n), z])
    r = np.full((x.shape[1], 1), n*lam)
    r[0] = 1.
    binary = y.ndim == 1
    if binary:
        y = y[:, None]
    shape = x.shape[1], y.shape[1]

    def objective(vec):
        w = vec.reshape(shape)
        eta = x @ w + offset
        if binary:
            loss = (np.logaddexp(0., eta) - y * eta).sum()
            error = expit(eta) - y
        else:
            eta -= eta.max(axis=1, keepdims=True)
            v = np.exp(eta)
            norm = v.sum(1, keepdims=True)
            loss = np.log(norm).sum() - (y * eta).sum()
            error = v / norm - y
        return loss + .5 * (r*w*w).sum(), (x.T @ error + r*w).ravel()

    opt = minimize(objective, np.zeros(np.prod(shape)), method="L-BFGS-B", jac=True,
                   options={"ftol": 1e-10, "gtol": 1e-6, "maxiter": 250, "maxls": 50})
    if not opt.success:
        raise ArithmeticError(opt.message)
    w = opt.x.reshape(shape)
    logits = ztest @ w[1:] + w[0] + extra
    return expit(logits[:, 0]) if binary else softmax(logits, axis=1)


def loglik(a, b, p, alpha):
    """Log masses under independent and shared latent compositions, with constants."""
    u = alpha*p
    def lm(t):
        return (gammaln(u+t) - gammaln(u)).sum(1) + gammaln(alpha) - gammaln(alpha+t.sum(1))
    def c(t):
        return gammaln(t.sum(1)+1) - gammaln(t+1).sum(1)
    constant = c(a) + c(b)
    return constant+lm(a)+lm(b), constant+lm(a+b)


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
        x = alpha*p
        return (gammaln(alpha+depth).sum() - len(depth)*gammaln(alpha)
                - (gammaln(x+a) + gammaln(x+b) - 2*gammaln(x)).sum())
    opt = minimize_scalar(objective, method="bounded", bounds=np.log([.005, 1.e5]),
                          options={"xatol": 1e-6})
    if not opt.success or not np.isfinite(opt.fun):
        raise ArithmeticError(opt.message)
    return float(np.exp(opt.x))


def spread(a, b, p, half=False):
    alpha = concentration(a, b, p)
    if half:
        return alpha, .5
    li, ls = loglik(a, b, p, alpha)
    # The mixture log score is concave. Test both boundaries explicitly.
    if np.expm1(ls-li).sum() <= 0:
        w = 0.
    elif np.expm1(li-ls).sum() <= 0:
        w = 1.
    else:
        opt = minimize_scalar(lambda t: -mixture(li, ls, t).sum(), bounds=(0., 1.),
                              method="bounded", options={"xatol": 1e-7})
        assert opt.success
        w = float(opt.x)
    return alpha, w



@lru_cache(None)
def quadrature(n):
    # Likelihood degree n. After multiplication by w the degree is n+1.
    t, weights = roots_jacobi((n + 3)//2, 1, 1)
    return .5*(1+t), np.log(weights)


def beta_mean(li, ls):
    w, logmass = quadrature(len(li))
    loglik = np.logaddexp(li[:,None] + np.log1p(-w), ls[:,None] + np.log(w)).sum(0)
    estimate = float(w @ softmax(logmass + loglik))
    assert np.isfinite(estimate) and 0 < estimate < 1
    return estimate


def fit(p, a, b, gram, cal, test):
    m = len(cal)
    dim = min(m//2, 8)
    ac, bc, pc = a[cal], b[cal], p[cal]
    y = .5*(ac/ac.sum(1, keepdims=True) + bc/bc.sum(1, keepdims=True))
    inner = np.arange(m) % 4
    mo, po = np.empty_like(pc), np.empty_like(pc)
    ro = np.empty((len(RIDGE), *y.shape))
    lp = np.log(p)
    for h in range(4):
        tr, va = np.flatnonzero(inner != h), np.flatnonzero(inner == h)
        t, v = cal[tr], cal[va]
        mo[va], po[va] = update(y[tr], p[t], p[v])
        z, zv = pcs(gram, t, v, dim)
        for i, lam in enumerate(RIDGE):
            ro[i, va] = regress(z, zv, y[tr], lam, lp[t], lp[v])

    def ce(candidates):
        return -(y*np.log(candidates)).sum(axis=(-1, -2))/m

    sgrid = mo[None] + SHRINK[:, None, None]*(po-mo)[None]
    idx = choose(ce(sgrid))
    s = SHRINK[idx]
    mean, pop = update(y, pc, p[test])
    at, wt = spread(ac, bc, mo)
    li, ls = loglik(ac, bc, mo, at)
    beta = beta_mean(li, ls)
    ap, wp = spread(ac, bc, po)
    z, zt = pcs(gram, cal, test, dim)
    j = choose(ce(ro))
    offset = regress(z, zt, y, RIDGE[j], lp[cal], lp[test])
    ar, wr = spread(ac, bc, ro[j])
    shrink_alpha = concentration(ac, bc, sgrid[idx])
    arms = {"Shrink-half": ((1-s)*mean+s*pop, shrink_alpha, .5),
            "Mean-half-T": (mean, at, .5),
            "Fitted": (mean, at, wt),
            "Beta-mean": (mean, at, beta),
            "Local-pop": (pop, ap, wp),
            "Local-pop-half": (pop, ap, .5),
            "Offset-RNA": (offset, ar, wr),
            "Offset-RNA-half": (offset, ar, .5)}
    pars = dict(shrink=s, offset_penalty=RIDGE[j], alpha=at, w=wt, beta=beta,
                alpha_pop=ap, w_pop=wp, alpha_offset=ar, w_offset=wr, alpha_shrink=shrink_alpha)
    return arms, pars, ls-li
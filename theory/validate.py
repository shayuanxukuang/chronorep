"""Independent enumeration and synthetic paired-likelihood replay."""
from simulate import HERE, settings, sha, SEED, TRIALS
from itertools import combinations
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import gammaln
from scipy.stats import t


def counts(n, k):
    return np.array([np.diff((-1, *v, n+k-1))-1 for v in combinations(range(n+k-1), k-1)])


def fisher(p, n, m, alpha, w):
    """Direct sum over all count pairs, with an analytic score in t=1/alpha."""
    x, y = counts(n, len(p)), counts(m, len(p))
    a, b = np.repeat(x, len(y), 0), np.tile(y, (len(x), 1))
    t0 = 1./alpha

    def moment(c):
        logm = np.zeros(len(c))
        derivative = np.zeros(len(c))
        for h in range(c[0].sum()):
            factor = p + h*t0
            logm += ((c>h)*np.log(factor)).sum(1) - np.log1p(h*t0)
            derivative += ((c>h)*(h/factor)).sum(1) - h/(1.+h*t0)
        return logm, derivative

    def cst(c):
        return gammaln(c.sum(1)+1)-gammaln(c+1).sum(1)

    la, da = moment(a)
    lb, db = moment(b)
    ls, ds = moment(a+b)
    c = cst(a)+cst(b)
    i, s = np.exp(la+lb+c), np.exp(ls+c)
    q = (1-w)*i + w*s
    np.testing.assert_allclose([i.sum(), s.sum()], 1., atol=1e-11)
    u, v = (s-i)/q, ((1-w)*i*(da+db)+w*s*ds)/q
    np.testing.assert_allclose([q@u, q@v], 0., atol=1e-10)
    known = q @ (u*u)
    efficient = known - (q @ (u*v))**2 / (q @ (v*v))
    va = (n*(n-1)+m*(m-1))*(len(p)-1)/2
    vb = n*m*(len(p)-1)
    return dict(n1=n, n2=m, alpha=alpha, w=w, known=known, efficient=efficient,
                leading_known=vb/alpha**2, leading_efficient=vb*va/(va+w*w*vb)/alpha**2)


def rng(seed):
    """Reproduce the Rust uniform sequence without calling the engine."""
    mask = 2**64 - 1
    while True:
        seed = (seed + 0x9e3779b97f4a7c15) & mask
        z = (seed ^ (seed>>30))*0xbf58476d1ce4e5b9 & mask
        z = (z ^ (z>>27))*0x94d049bb133111eb & mask
        yield ((z ^ (z>>31)) >> 11) / 2**53


def pairs(index, setting):
    _, alpha, w, _, designs = setting
    r = rng(int.from_bytes(hashlib.sha256(f"{SEED}|{index}".encode()).digest()[:8], "little"))
    for _ in range(384):
        n, m, p = designs[int(next(r)*len(designs))]
        shared = next(r) < w
        past, obs = [], []
        cdf = np.cumsum(p)
        for depth in [n,m]:
            if not shared:
                past = []
            block = []
            for _ in range(depth):
                z = next(r) * (alpha+len(past))
                j = np.searchsorted(cdf, z/alpha, side="right") if z<alpha else past[int(z-alpha)]
                block.append(j)
                past.append(j)
            obs.append(np.bincount(block, minlength=len(p)))
        yield p, *obs


def masses(a, b, p, alpha):
    def lm(x):
        return ((gammaln(alpha*p+x)-gammaln(alpha*p)).sum(1)
                - gammaln(alpha+x.sum(1))+gammaln(alpha))
    def c(x):
        return gammaln(x.sum(1)+1)-gammaln(x+1).sum(1)
    return c(a)+c(b)+lm(a)+lm(b), c(a)+c(b)+lm(a+b)


def mixture(i, s, w):
    if w == 0: return i
    if w == 1: return s
    return np.logaddexp(np.log1p(-w)+i, np.log(w)+s)


def replay(raw):
    checks = []
    for index, setting in enumerate(settings()):
        if index not in [0, 3, 19, 29, 56, 59, 66, 69, 71, 80, 102, 112, 134, 143, 144, 145]:
            continue
        p, a, b = [np.stack(x) for x in zip(*pairs(index, setting))]
        for saved in raw[(raw.setting==index)&(raw.trial==0)].itertuples():
            m = saved.m
            def objective(z):
                return -masses(a[:m], b[:m], p[:m], np.exp(z))[0].mean()
            opt = minimize_scalar(objective, method="bounded", bounds=np.log([.005,1e5]),
                                  options={"xatol":1e-7})
            assert opt.success
            gap = objective(np.log(saved.alpha_fit)) - opt.fun
            assert gap <= 1e-7
            i,s = masses(a,b,p,saved.alpha_fit)
            def conditional(w):
                return -mixture(i[:m], s[:m], w).mean()
            opt = minimize_scalar(conditional, method="bounded", bounds=(0.,1.),
                                  options={"xatol":1e-9})
            assert opt.success
            wgap = conditional(saved.w_fit)-min(conditional(0),conditional(1),opt.fun)
            assert wgap <= 1e-7
            observed = (mixture(i[128:],s[128:],.5)-mixture(i[128:],s[128:],saved.w_fit)).mean()
            assert abs(observed-saved.delta)<1e-7
            checks.append(dict(setting=index,m=m,alpha_loss_gap=gap,w_loss_gap=wgap,
                               abs_delta_error=abs(observed-saved.delta)))
    return pd.DataFrame(checks)


def main(folder):
    for name, expected in json.loads((folder/"complete.json").read_text())["sha256"].items():
        assert sha(folder/name)==expected
    phase = pd.read_csv(folder/"phase.csv")
    scores = pd.read_csv(folder/"scores.csv")
    raw = pd.read_parquet(folder/"trials.parquet")
    assert len(raw)==TRIALS*146*5
    assert raw.groupby(["setting","m"]).trial.nunique().eq(TRIALS).all()
    assert not raw.isna().any().any()
    checks = replay(raw)
    checks.to_csv(folder/"replay.csv", index=False)
    print(checks.abs_delta_error.max(), "max absolute held-out NLL difference error")
    for idx, s in raw.groupby("setting"):
        v = s.pivot(index="trial", columns="m", values="delta")
        upper = v.mean()+v.sem()*t.ppf(.99, TRIALS-1)
        ref = scores[scores.setting==idx].sort_values("m")
        np.testing.assert_allclose(upper,ref.upper5,atol=1e-12)
        budget = next((m for m in v if (upper.loc[m:]<0).all()), np.nan)
        np.testing.assert_allclose(budget,phase.loc[phase.setting==idx,"m_star"].item(),equal_nan=True)
    exact = pd.DataFrame([fisher(np.array([.6,.3,.1]),n,m,a,.75)
                          for n,m in [(1,1),(2,2),(2,5),(5,5)]
                          for a in [.2,.5,1,2,5,10,20,50,100,200,500,1000,10000,100000,1e6]])
    assert exact.loc[exact.n1==1,"efficient"].abs().max()<1e-12
    large = exact[(exact.alpha==1e6)&(exact.n1>1)]
    for name in ["known","efficient"]:
        np.testing.assert_allclose(large[name],large["leading_"+name],rtol=1e-4,atol=1e-20)
    exact.to_csv(folder/"information.csv", index=False)
    print("All curves and finite-support information checks passed.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=type(HERE), default=HERE/"results")
    main(parser.parse_args().results)

"""Checks against an independent probability construction and a leakage probe."""
from analysis import exact,cond,raw,interval,predict,exchange
from scipy.stats import betabinom,hypergeom
import numpy as np, pandas as pd
from pathlib import Path

def test_exact():
    for n,m,p,alpha in [(1,1,.12,.02),(2,4,.49,1),(3,4,.8,60),(5,5,.1,.2),(10,14,.4,20)]:
        result=exact(n,m,2,p,alpha)
        baseline=dict(I_U=0.,I_J=0.,S_U=0.,S_J=0.)
        for i in range(n+1):
            for j in range(m+1):
                a,b=p*alpha,(1-p)*alpha
                pi=betabinom.pmf(i,n,a,b)*betabinom.pmf(j,m,a,b)
                ps=betabinom.pmf(i+j,n+m,a,b)*hypergeom.pmf(i,n+m,i+j,n)
                if i*2!=n and j*2!=m:
                    baseline["S_U"]+=ps;baseline["I_U"]+=pi
                    if (2*i>n)==(2*j>m):
                        baseline["S_J"]+=ps;baseline["I_J"]+=pi
        for k,v in baseline.items():np.testing.assert_allclose(result[k],v,atol=2e-11)
        swap=exact(m,n,2,1-p,alpha)
        for k,v in result.items():np.testing.assert_allclose(swap[k],v,atol=2e-10)
    assert cond(1,1,1)['null_J']==0
    assert cond(1,1,2)['null_J']==1

def test_leakage():
    rng=np.random.default_rng(827)
    fam=np.array([str(i) for i in range(25)])
    X=rng.normal(size=(25,90))
    a=rng.integers(1,6,size=(25,2))
    b=rng.integers(1,6,size=(25,2))
    pred,_=predict(X,a,b,fam,fam,'family')
    t=pred[(pred.model=='E')&(pred.fold==0)]
    a[np.isin(fam,t.family)]=[1,25]
    b[np.isin(fam,t.family)]=[9,7]
    altered,_=predict(X,a,b,fam,fam,'family')
    cols=['p_HSC','alpha']
    np.testing.assert_array_equal(t[cols].values,altered.loc[t.index,cols].values)

def test_empirical():
    base=Path(__file__).resolve().parent
    if not (base/'summary.csv').is_file():
        import pytest
        pytest.skip("No real data output")
    g=pd.read_csv(base/'observations.csv')
    h=pd.read_csv(base/'predictions.csv')
    for (s,m),r in h.groupby(['split','model']):
        assert len(g)==len(r) and r.family.is_unique
        j=g.merge(r,on='family',validate='1:1')
        assert j.groupby('block' if s=='component' else 'family').fold.nunique().eq(1).all()
        assert (j.S_J<=j.S_U+1e-12).all()
        assert np.allclose(j.S_SU*j.S_U,j.S_J)
    v=g[g.minimum>=2]
    if len(v):
        def intra(x,n):return (x*(x-1)+(n-x)*(n-x-1))/(n*(n-1))
        d=intra(v.x,v.n)+intra(v.y,v.m)-2*(v.x*v.y+(v.n-v.x)*(v.m-v.y))/(v.n*v.m)
        np.testing.assert_allclose(d,v.D,atol=1e-12)
    np.testing.assert_allclose(g[g.U==1].SU,g[g.U==1].J)
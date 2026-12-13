"""Audit published controls without training models or recompiling Rust."""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.special import beta, expit

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
KEY=["job","seed","m","fold"]
METRICS=["nll","composition","brier","prob","hit20"]


def posterior(log_ratio):
    """Independent check via positive polynomial coefficients and beta integrals."""
    num,m=log_ratio.shape
    coeff=np.ones((num,1))
    for v in log_ratio.T:
        r=expit(v)[:,None]
        coeff=(np.pad((1-r)*coeff,((0,0),(0,1)))+
               np.pad(r*coeff,((0,0),(1,0))))
    j=np.arange(m+1)
    return (coeff @ beta(3+j,2+m-j))/(coeff @ beta(2+j,2+m-j))


def check_posterior(params):
    maxdiff=0
    for m,t in params.groupby("m"):
        q=posterior(np.stack(t.log_S_over_I))
        assert np.isfinite(q).all() and np.all(q>=2/(m+4)) and np.all(q<=(2+m)/(m+4))
        maxdiff=max(maxdiff,float(np.abs(q-t.beta).max()))
        # The score equation is zero inside the interval. Check boundary signs.
        w=t.w.to_numpy()[:,None]
        d=np.tanh(np.stack(t.log_S_over_I)/2)
        score=(2*d/(1+(2*w-1)*d)).sum(axis=1)
        err=np.where(t.w==0,np.maximum(score,0),np.where(t.w==1,np.minimum(score,0),score))
        assert np.max(np.abs(err))<.005
    assert maxdiff < 1e-12
    return maxdiff


def check_roles(params):
    source=pd.read_csv(ROOT/"data/records.csv",dtype={"origin":str})
    assert (source.groupby(["study","family"]).fold.nunique()==1).all()
    assert source.groupby(["study","family"]).origin.nunique().max()==1
    table=pd.read_csv(ROOT/"tables/calibration.csv",dtype={"origin":str})
    assert (table.inner_fold==table.rank_in_calibration%4).all()
    assert len(table)==32000
    assert not table.duplicated(KEY+["rank_in_calibration"]).any()
    reference=table.sort_values("rank_in_calibration").groupby(KEY).row.agg(tuple).sort_index()
    replay=params[params.seed<2026121400].set_index(KEY).cal_rows.map(tuple).sort_index()
    pd.testing.assert_series_equal(reference,replay,check_names=False)
    assert not params.duplicated(KEY).any()
    jobs={job:q for job,q in source.groupby("job")}
    # Test all 19,750 fits against the original priority rule without using run.py.
    for (job,k),part in params.groupby(["job","fold"]):
        q=jobs[job]
        eligible=q[q.fold!=k]
        assert eligible.family.is_unique
        assert (part.ntest==(q.fold==k).sum()).all()
        names=list(zip(eligible.family,eligible.row))
        for fit in part.itertuples():
            assert len(fit.cal_rows)==fit.m
            prefix=f"priority|{fit.seed}|{k}|{fit.study}|{fit.origin}|".encode()
            ranks=sorted((hashlib.sha256(prefix+f.encode()).digest()[:8][::-1],r) for f,r in names)
            assert list(fit.cal_rows)==[r for _,r in ranks[:fit.m]]
    return len(table)


def check_predictions():
    pred=pd.read_parquet(HERE/"predictions.parquet")
    assert len(pred)==347840 and pred.method.nunique()==8
    assert not pred.duplicated(["study","row","method","m","seed"]).any()
    assert pred.prob.between(0,1).all() and np.isfinite(pred[METRICS[:-1]]).all().all()
    k=["study","m","seed","row"]
    value=pred.pivot(index=k,columns="method",values="composition")
    assert value.notna().all().all()
    for a,b in (("Fitted","Beta-mean"),("Fitted","Mean-half-T"),
                ("Local-pop-half","Local-pop"),("Offset-RNA-half","Offset-RNA")):
        assert np.array_equal(value[a],value[b])
    # Reconstruct family-then-source NLL, composition and Brier directly in pandas.
    pt=pred.groupby(["study","m","method","seed","origin","family"])[METRICS[:-1]].mean()
    keys=["study","m","method"]
    origin=pt.groupby(keys+["seed","origin"]).mean().groupby(keys+["seed"]).mean()
    family=pt.groupby(keys+["seed"]).mean()
    scores=pd.read_parquet(HERE/"draws.parquet")
    for name,t in (("origin_equal",origin),("family_equal",family)):
        archived=scores.query("scope==@name and regime=='point'").set_index(keys+["seed"])
        np.testing.assert_allclose(t.sort_index(),archived[METRICS[:-1]].sort_index(),atol=1e-12,rtol=0)
    return scores


def check_intervals(scores):
    key=["study","m","scope","method","reference"]
    dat=pd.read_csv(HERE/"paired.csv",dtype={"scope":str})
    frame=scores.query("regime=='refit'")
    wide=frame.pivot(index=["study","scope","seed"],columns="method",values=METRICS)
    groups={(s,l):g for (s,l),g in wide.groupby(["study","scope"])}
    valid=dat.query("m==16 and scope!='common_32'")
    for row in valid.to_dict("records"):
        g=groups[(row["study"],row["scope"])]
        assert len(g)==300
        q=(g.xs(row["method"],axis=1,level=1)-g.xs(row["reference"],axis=1,level=1))[METRICS]
        reported=np.array([[row[v+suffix] for v in METRICS] for suffix in ("_lo","_hi")])
        np.testing.assert_allclose(np.quantile(q,[.025,.975],axis=0),reported,atol=1e-12,rtol=0)
    assert not dat.duplicated(key).any()
    assert dat.query("m!=16 or scope=='common_32'").nll_lo.isna().all()
    return len(valid)


def verify():
    if not __debug__:
        raise RuntimeError("Checks require a Python interpreter without -O.")
    source=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    for f,d in source["inputs"].items():
        assert hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==d, f
    params=pd.read_parquet(HERE/"fits.parquet")
    assert len(params)==19750 and params.beta.between(0,1,inclusive="neither").all()
    maxdiff=check_posterior(params)
    rows=check_roles(params)
    scores=check_predictions()
    n=check_intervals(scores)
    print("Matched",rows,"archived calibration rows,",len(params),"fits,",n,"paired summaries.")
    print("Maximum error vs independent beta-function expansion",maxdiff)


if __name__=="__main__":
    verify()
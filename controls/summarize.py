"""Reconstruct repeated-draw summaries, paired differences, and source diagnostics."""
from run import HERE, ROOT, POINT, REFIT, ARMS, SCORES, key
import argparse
from pathlib import Path
import json

import numpy as np
import pandas as pd

METRICS = [*SCORES, "hit20"]
INDEX = ["study","m","scope"]
TARGET = ["origin_equal","family_equal"]
LEGACY = {"Fitted":"Both", **{s:s for s in
          ("Shrink-half","Mean-half-T","Offset-RNA","Local-pop")}}


def hit20(p, y, weight):
    """Take a fractional fifth of family mass, sharing the last rank among ties."""
    cap = .2 * weight.sum()
    order = np.argsort(-p, kind="stable")
    cut = p[order[np.searchsorted(np.cumsum(weight[order]), cap)]]
    strict = p > cut
    tied = p == cut
    ratio = np.clip((cap - weight[strict].sum()) / weight[tied].sum(), 0., 1.)
    selected = weight * (strict + ratio*tied)
    assert abs(selected.sum()-cap) < 1e-8
    return (selected @ y) / cap


def multipliers(family, origin, seed, study):
    """Reuse the archived family-resampling scheme and random stream."""
    out = np.ones(len(family))
    for label in sorted(set(origin)):
        take = origin == label
        names, inv = np.unique(family[take], return_inverse=True)
        n = len(names)
        rg = np.random.default_rng(key("eval", seed, study, label))
        out[take] = np.bincount(rg.integers(0, n, n), minlength=n)[inv]
    return out


def metrics(scores, y, weight):
    w = weight / weight.sum()
    result = np.column_stack([w @ scores[:,:,j] for j in range(len(SCORES))] +
                            [[hit20(prob, y, w) for prob in scores[:,:,3].T]])
    assert np.isfinite(result).all()
    return result


def append_study(acc, study, frame, scores, common, seed, m):
    family = frame.family.to_numpy()
    origin = frame.origin.to_numpy()
    event = frame.event.to_numpy()
    point = seed in POINT
    rule = "point" if point else "refit"
    draws = np.ones(len(frame)) if point else multipliers(family, origin, seed, study)
    scopes = [(name,np.ones(len(frame),bool)) for name in TARGET]
    scopes += [(name,origin==name) for name in sorted(set(origin))]
    if point:
        scopes.append(("common_32",frame.job.isin(common).to_numpy()))
    for scope,use in scopes:
        f = pd.factorize(family[use])[0]
        o = pd.factorize(origin[use])[0]
        def record(regime,counts):
            w = counts[use] / np.bincount(f)[f]
            if scope in ("origin_equal","common_32"):
                w /= np.bincount(o,weights=w)[o]
            values = metrics(scores[use],event[use],w)
            for name, vals in zip(ARMS,values):
                acc.append((study,m,scope,seed,regime,name,*vals))
        record(rule,draws)
        if not point and scope=="origin_equal":
            record("calibration",np.ones(len(frame)))


def collect(draws):
    records=pd.read_csv(ROOT/"data/records.csv",dtype={"origin":str},float_precision="round_trip")
    assert records.groupby(["study","family"]).fold.nunique().max()==1
    support=pd.read_csv(ROOT/"tables/support.csv")
    common=set(support.loc[support.eligible32,"job"])
    assert len(common)==11
    scores, point_predictions, params=[],[],[]
    schedule=[(m,s) for m in (16,8,32) for s in POINT]+[(16,s) for s in REFIT]
    for m,seed in schedule:
        with np.load(draws/f"m{m}_{seed}.npz") as data:
            assert tuple(data["methods"])==ARMS and tuple(data["metrics"])==SCORES
            idx=data["idx"]
            frame=records.iloc[idx]
            assert np.array_equal(idx,np.flatnonzero(records.job.isin(common)) if m==32
                                  else np.arange(len(records)))
            arr=data["scores"]
            pars=json.loads(str(data["params"]))
            assert len(pars)==(55 if m==32 else 60)
            params.extend(pars)
        if seed in POINT:
            tab=pd.DataFrame(arr.reshape(-1,len(SCORES)),columns=SCORES)
            tab["m"]=m
            tab["seed"]=seed
            tab["method"]=np.tile(ARMS,len(frame))
            for col in ["study","origin","family","job","row","fold","event"]:
                tab[col]=np.repeat(frame[col].to_numpy(),len(ARMS))
            point_predictions.append(tab)
        for study in ("LARRY","STRACK"):
            mask=frame.study==study
            append_study(scores,study,frame[mask],arr[mask],common,seed,m)
    scores=pd.DataFrame(scores,columns=[*INDEX,"seed","regime","method",*METRICS])
    return scores,pd.DataFrame(params),pd.concat(point_predictions,ignore_index=True)


def summary(scores,fields):
    g=[*INDEX,*fields]
    pt=scores.query("regime=='point'").groupby(g)[METRICS]
    fit=scores.query("regime=='refit'").groupby(g)[METRICS]
    assert (pt.size()==10).all() and (fit.size()==300).all()
    return pt.mean().join(fit.quantile(.025).add_suffix("_lo")).join(
        fit.quantile(.975).add_suffix("_hi")).reset_index()


def paired_draws(scores):
    idx=[*INDEX,"seed","regime"]
    values=scores.set_index([*idx,"method"])[METRICS]
    arms={k:values.xs(k,level="method") for k in ARMS}
    return pd.concat([(arms[a]-arms[b]).assign(method=a,reference=b).reset_index()
                      for a in arms for b in arms if a!=b],ignore_index=True)


def verify_legacy(table,paired):
    fields=[v+suffix for v in METRICS for suffix in ("","_lo","_hi")]
    for name,t in (("summary",table),("both_minus",paired.query("method=='Fitted'").drop(
           columns="method").rename(columns={"reference":"method"}))):
        orig=pd.read_csv(ROOT/f"tables/{name}.csv",dtype={"scope":str}).rename(
                   columns={"comparator":"method"})
        shared=t[t.method.isin(LEGACY)].copy()
        shared["method"]=shared.method.map(LEGACY)
        match=shared.merge(orig,on=[*INDEX,"method"],validate="one_to_one",suffixes=("_new","_orig"))
        assert len(match)==len(shared)
        a=match[[f+"_new" for f in fields]].to_numpy()
        b=match[[f+"_orig" for f in fields]].to_numpy()
        np.testing.assert_allclose(a,b,atol=1e-10,rtol=0,equal_nan=True)
        print("Original",name,"max absolute difference",np.nanmax(abs(a-b)))


def main(draws,out):
    scores,pars,pred=collect(draws)
    table=summary(scores,["method"])
    diff=paired_draws(scores)
    paired=summary(diff,["method","reference"])
    verify_legacy(table,paired)
    out.mkdir(exist_ok=True,parents=True)
    table.to_csv(out/"summary.csv",index=False)
    paired.to_csv(out/"paired.csv",index=False)
    for data,name in [(scores,"draws"),(pars,"fits"),(pred,"predictions")]:
        data.to_parquet(out/(name+".parquet"),index=False,compression="zstd")
    pars["regime"]=np.where(pars.seed.isin(POINT),"point","refit")
    pars["w_edge"]=(pars.w<=1e-6)|(pars.w>=1-1e-6)
    pars["w_upper"]=pars.w>=1-1e-6
    pars["beta_edge"]=(pars.beta<=1e-6)|(pars.beta>=1-1e-6)
    diag=pars.groupby(["study","m","regime"]).agg(
         fits=("job","size"),w_edge=("w_edge","mean"),w_upper=("w_upper","mean"),
         beta_edge=("beta_edge","mean"),median_w=("w","median"),median_beta=("beta","median"),
         beta_min=("beta","min"),beta_max=("beta","max"))
    diag.reset_index().to_csv(out/"diagnostics.csv",index=False)
    detail=diff.query("scope=='origin_equal' and regime!='point'").assign(
        nll_lower=lambda x:x.nll<0).groupby(["study","regime","method","reference"]).agg(
        draws=("nll","size"),mean=("nll","mean"),lower=("nll_lower","sum"),
        lo=("nll",lambda a:a.quantile(.025)),hi=("nll",lambda a:a.quantile(.975)))
    detail.reset_index().to_csv(out/"refit_nll.csv",index=False)
    print("Saved",len(scores),"score rows,",len(pred),"point predictions and",len(pars),"fits.")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--draws",type=Path,default=HERE/"tmp"/"draws")
    ap.add_argument("--out",type=Path,default=HERE)
    args=ap.parse_args()
    main(args.draws,args.out)
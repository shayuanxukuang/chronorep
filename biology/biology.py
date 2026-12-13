"""Exploratory label-pair decomposition and early transcript diversity. See PLAN.md."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
import argparse, hashlib, json, shutil
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.special import entr
from matplotlib import pyplot as plt

HERE=Path(__file__).resolve().parent
DAT=HERE/"data"
STUDIES=["CellTag","LARRY","STRACK"]
BOOT=3000


def sha(path):
    with path.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()


def export(base):
    files={}
    for st in STUDIES:
        k=st.lower()
        out=DAT/k
        out.mkdir(parents=True,exist_ok=True)
        for name in ["target.npz","meta.csv","cells.npz"]:
            src=(base/f"chrono_rep_stability_20261212/early/{k}.npz" if name=="cells.npz"
                 else base/f"chrono_rep_bib_round2_20261212/inputs/{k}/{name}")
            files[str(src.relative_to(base))]=sha(src)
            shutil.copyfile(src,out/name)
    (DAT/"sources.json").write_text(json.dumps(files,indent=2))


def build(st):
    folder=DAT/st.lower()
    meta=pd.read_csv(folder/"meta.csv")
    with np.load(folder/"target.npz") as z:
        a,b,labels=z["a"],z["b"],z["labels"]
    with np.load(folder/"cells.npz") as z:
        gene=np.char.upper(z["symbol"].astype(str))
        x=np.expm1(z["X"].astype(float))
        x/=x.sum(1,keepdims=True)
        detected=(x>0).sum(1)
        assert np.all(detected>1) and np.allclose(z["detected"],detected)
        active=[]
        for symbol in ("CSF1R","CSF3R"):
            assert symbol in gene
            active.append(x[:,gene==symbol].sum(1)>0)
        early=pd.DataFrame(dict(family=z["family"],entropy=entr(x).sum(1)/np.log(detected),
                                log_genes=np.log(detected),dual=active[0]&active[1],
                                csf1r=active[0],csf3r=active[1],cells=1))
        cells=early.groupby("family").agg({"entropy":"mean","log_genes":"mean","dual":"mean",
                  "csf1r":"mean","csf3r":"mean","cells":"sum"})
        meta=meta.join(cells,on="family",validate="many_to_one")
        assert (meta.cells==meta.n_early).all()
    meta["study"]=st
    meta["row"]=np.arange(len(meta))
    meta["origin"]=meta.source.str.split("_").str[0] if st=="STRACK" else meta.source
    meta["condition"]=meta.source.str.split("_").str[1] if st=="STRACK" else "D"+meta.day.astype(str)
    meta["stratum"]=meta.source+"_"+meta.day.astype(str)
    meta["minimum"]=meta[["n1","n2"]].min(axis=1)
    meta["maximum"]=meta[["n1","n2"]].max(axis=1)
    meta["U"]=((a==a.max(1,keepdims=True)).sum(1)==1)&((b==b.max(1,keepdims=True)).sum(1)==1)
    meta["leader1"]=np.where(meta.U,labels[a.argmax(1)],"")
    meta["leader2"]=np.where(meta.U,labels[b.argmax(1)],"")
    meta["discordant"]=meta.U & (meta.leader1!=meta.leader2)
    n,m=a.sum(1),b.sum(1)
    assert np.array_equal(n,meta.n1) and np.array_equal(m,meta.n2)
    ids=list(combinations(range(len(labels)),2))
    l,r=np.array(ids).T
    cross=(a[:,l]*b[:,r]+b[:,l]*a[:,r])/(n*m)[:,None]
    with np.errstate(divide="ignore",invalid="ignore"):
        d=2*(cross-a[:,l]*a[:,r]/(n*(n-1))[:,None]-b[:,l]*b[:,r]/(m*(m-1))[:,None])
        ref=(a*(a-1)).sum(1)/(n*(n-1))+(b*(b-1)).sum(1)/(m*(m-1))-2*(a*b).sum(1)/(n*m)
    np.testing.assert_allclose(d.sum(1),ref,atol=1e-12,equal_nan=True)
    meta["D"]=ref
    lo,hi=np.minimum(a.argmax(1),b.argmax(1)),np.maximum(a.argmax(1),b.argmax(1))
    dis=(lo[:,None]==l)&(hi[:,None]==r)&meta.U.to_numpy()[:,None]
    np.testing.assert_array_equal(dis.sum(1),meta.discordant)
    return meta,d,dis,[(labels[i],labels[j]) for i,j in ids]


def weights(family, seed):
    f,keys=pd.factorize(family,sort=True)
    n=len(keys)
    mult=np.random.default_rng(seed).multinomial(n,np.full(n,1/n),size=BOOT)
    return np.vstack([np.ones(n),mult])[:,f]/np.bincount(f)[f]


def stats(y):
    finite=y[1:][np.isfinite(y[1:])]
    return y[0],*(np.quantile(finite,[.025,.975]) if len(finite)>0 else (np.nan,np.nan))


def analyze():
    metrics,pairs,assoc,records,conditions=[],[],[],[],[]
    for ix,st in enumerate(STUDIES):
        t,d,c,pnames=build(st)
        records.append(t.drop(columns=["components"]))
        scopes=[("overall","all",t),*[(("condition" if st=="STRACK" else "day"),k,q) for k,q in t.groupby("condition")]]
        if st=="STRACK":scopes += [("replicate",f"{k} {j}",q) for (k,j),q in t.groupby(["origin","condition"])]
        for si,(scope,tag,v) in enumerate(scopes):
            for limit in (1,2,5):
                g=v[v.minimum>=limit]
                if not len(g): continue
                w=weights(g.family,1400+100*ix+si*5+limit)
                w/=w.sum(1,keepdims=True)
                enough=g.family.nunique()>=5
                base=dict(study=st,scope=scope,group=tag,minimum=limit,records=len(g),families=g.family.nunique())
                resolved=g[g.U]
                if len(resolved):
                    wu=weights(resolved.family,4400+100*ix+si*5+limit)
                    wu/=wu.sum(1,keepdims=True)
                    per_pair=wu @ c[resolved.index]
                    rate=per_pair.sum(1)
                else:
                    rate=np.full(BOOT+1,np.nan);per_pair=np.full((BOOT+1,len(pnames)),np.nan)
                total=w@g.D.to_numpy()
                overall=stats(total)
                frac=stats(rate)
                metrics.append(dict(**base,unique_records=len(resolved),unique_families=resolved.family.nunique(),
                    discordant_records=int(resolved.discordant.sum()),D=overall[0],D_lo=overall[1] if enough else None,
                    D_hi=overall[2] if enough else None,discord=frac[0],lo=frac[1] if resolved.family.nunique()>=5 else None,
                    hi=frac[2] if resolved.family.nunique()>=5 else None))
                values=w@d[g.index]
                if limit>=2: np.testing.assert_allclose(values.sum(1),total,atol=1e-12)
                for j,(a,b) in enumerate(pnames):
                    p=stats(per_pair[:,j])
                    q=stats(values[:,j])
                    pairs.append(dict(**base,left=a,right=b,discordant=int(c[g.index,j].sum()),pair_rate=p[0],
                        rate_lo=p[1] if resolved.family.nunique()>=5 else None,rate_hi=p[2] if resolved.family.nunique()>=5 else None,
                        signed_D=q[0],D_lo=q[1] if enough else None,D_hi=q[2] if enough else None))
                if scope!="overall" or limit==1 or not len(resolved):continue
                # Keep repeated records of a given family together. All outcomes define analysis strata only.
                group=resolved.discordant.to_numpy()
                design=np.column_stack([pd.get_dummies(resolved.stratum,dtype=float).values,
                  resolved.log_genes, np.log(resolved[["cells","minimum","maximum"]].to_numpy())])
                for col in ["entropy","dual"]:
                    y=resolved[col].to_numpy()
                    n0=resolved.loc[~group,"family"].nunique()
                    n1=resolved.loc[group,"family"].nunique()
                    if n0*n1:
                        def avg(x,mask):
                            den=wu[:,mask].sum(1)
                            return (wu[:,mask]@x[mask])/np.where(den>0,den,np.nan)
                        means=[avg(y,mask) for mask in (~group,group)]
                        delta=stats(means[1]-means[0])
                        s=wu[0,:,None]**.5
                        resid=y-design @ np.linalg.lstsq(s*design,s[:,0]*y,rcond=None)[0]
                        adjust=(avg(resid,group)-avg(resid,~group))[0]
                        valid=min(n0,n1)>=5 and np.ptp(y)>0
                        assoc.append(dict(study=st,minimum=limit,feature=col,agree_families=n0,
                            disagree_families=n1,agree_records=int((~group).sum()),disagree_records=int(group.sum()),
                            positive_families=resolved.loc[y>0,"family"].nunique(),
                            agree=means[0][0],disagree=means[1][0],difference=delta[0],lo=delta[1] if valid else None,
                            hi=delta[2] if valid else None,adjusted_difference=adjust if np.ptp(y)>0 else None))
        if st=="STRACK":
            # Paired conditional summaries. Renormalize within each condition on each shared cluster resample.
            for limit in (2,5):
                for endpoint in ("D","discordant"):
                    g=t[(t.minimum>=limit)&(t.U if endpoint=="discordant" else True)]
                    uniq,ids=pd.factorize(g.family,sort=True)
                    w=np.random.default_rng(8500+limit).multinomial(len(ids),[1/len(ids)]*len(ids),size=BOOT)
                    w=np.vstack([np.ones(len(ids)),w])[:,uniq]
                    rates={}
                    for arm in ("WT","Npm1c","Dnmt3a"):
                        ok=(g.condition==arm).to_numpy()
                        assert g.loc[ok,"family"].is_unique
                        den=w[:,ok].sum(1)
                        rates[arm]=w[:,ok]@g.loc[ok,endpoint].to_numpy(float)/np.where(den>0,den,np.nan)
                    for arm in ("Npm1c","Dnmt3a"):
                        y=rates[arm]-rates["WT"]
                        v=stats(y)
                        nmin=g[g.condition.isin([arm,"WT"])].groupby("condition").family.nunique().reindex([arm,"WT"],fill_value=0).min()
                        conditions.append(dict(minimum=limit,metric=endpoint,comparison=arm+" minus WT",
                          smallest_group=nmin,difference=v[0],lo=v[1] if nmin>=5 else None,hi=v[2] if nmin>=5 else None,
                          valid=int(np.isfinite(y[1:]).sum())))
    for name,data in [("summary",metrics),("pairs",pairs),("association",assoc),("background",conditions)]:
        pd.DataFrame(data).to_csv(HERE/(name+".csv"),index=False)
    pd.concat(records,ignore_index=True).to_csv(HERE/"records.csv",index=False)
    print(pd.DataFrame(metrics).query("scope=='overall' or (scope=='condition' and minimum==2)").round(4).to_string(index=False))
    print(pd.DataFrame(assoc).round(5).to_string(index=False))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--runs",type=Path)
    args=p.parse_args()
    if args.runs:export(args.runs)
    analyze()

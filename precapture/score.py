"""Paired family resampling at fixed selection cost and fixed fitted forecasts."""
from pathlib import Path
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT=Path(__file__).resolve().parent
OCCASIONS=[("CellTag","D5"),("LARRY","D4"),("STRACK","WT"),
           ("LARRY","D6"),("STRACK","Dnmt3a"),("STRACK","Npm1c")]
METHODS=["Random","Abundance","Prior","SizeLogit","Direct","SizeHurdle","Recovery","Marginal","Oracle"]
B=2000

def ranker(z,y):
    # Descending unique score groups, with proportional allocation at the cutoff.
    _,g=np.unique(-z,return_inverse=True)
    g=g.ravel()
    positive=y.astype(bool)
    t=g.max()+1
    def hit(w):
        mass=np.bincount(g,weights=w,minlength=t)
        successes=np.bincount(g[positive],weights=w[positive],minlength=t)
        available=mass.cumsum()
        budget=0.2*available[-1]
        j=available.searchsorted(budget)
        return (successes[:j].sum()+successes[j]*(1-(available[j]-budget)/mass[j]))/budget
    return hit

def main():
    frame=pd.read_csv(ROOT/"predictions.csv.gz",dtype={"origin":str},float_precision="round_trip")
    rows,comparisons,diagnostics=[],[],[]
    for study,occasion in OCCASIONS:
        g=frame[(frame.study==study)&(frame.occasion==occasion)].reset_index(drop=True).copy()
        assert len(g)==g.family.nunique()
        n=len(g)
        y=g.J.to_numpy()
        paired=g.paired.to_numpy()
        g["Random"]=y.mean()
        common=dict(study=study,occasion=occasion,families=n,paired=int(paired.sum()),hits=int(y.sum()),
                    prevalence=y.mean(),cost=0.2*n)
        hit_functions=[ranker(g[m].values,y) for m in METHODS]
        losses=(g[METHODS].values-y[:,None])**2
        one=np.ones(n)
        means=np.array([f(one) for f in hit_functions])
        assert abs(means[0]-y.mean())<1e-10
        assert means[-1] <= min(1,y.mean()/.2)+1e-10
        boots=np.empty((B,len(METHODS)))
        briers=np.empty_like(boots)
        rng=np.random.default_rng(20261213)
        groups=[np.array(ix) for ix in g.groupby("origin").indices.values()]
        for j in range(B):
            w=np.bincount(np.concatenate([rng.choice(h,len(h)) for h in groups]),minlength=n)
            boots[j]=[f(w) for f in hit_functions]
            briers[j]=w@losses/n
        i=METHODS.index("Marginal")
        for j,m in enumerate(METHODS):
            scored=m not in ("Random","Abundance","Recovery")
            lo,hi=np.quantile(boots[:,j],[.025,.975])
            rows.append(dict(**common,method=m,hit=means[j],hit_lo=lo,hit_hi=hi,lift=means[j]/y.mean(),
                             brier=losses[:,j].mean() if scored else np.nan,
                             prediction=g[m].mean() if scored else np.nan))
            if i!=j:
                delta=boots[:,i]-boots[:,j]
                blo,bhi=np.quantile(briers[:,i]-briers[:,j],[.025,.975])
                comparisons.append(dict(**common,reference=m,hit_delta=means[i]-means[j],
                    lo=np.quantile(delta,.025),hi=np.quantile(delta,.975),
                    brier_delta=(losses[:,i]-losses[:,j]).mean() if scored else np.nan,
                    brier_lo=blo if scored else np.nan,brier_hi=bhi if scored else np.nan))
        d=g.loc[paired,["n1","n2"]].values
        mi=d.min(1)
        depth=np.select([d.max(1)==1,mi==1,mi==2,mi<5],[0,1,2,3],4)
        probs=g.loc[paired,[f"q{i}" for i in range(5)]].values
        diagnostics.append(dict(**common,paired_rate=paired.mean(),hurdle_mean=g.Recovery.mean(),
            hurdle_brier=np.mean((g.Recovery-paired)**2),pred_n1=g.mu1.mean(),pred_n2=g.mu2.mean(),
            actual_n1=g.n1.mean(),actual_n2=g.n2.mean(),
            paired_depth_brier=np.mean(((np.eye(5)[depth]-probs)**2).sum(1)),
            mc_half1=ranker(g.Half1.values,y)(one),mc_half2=ranker(g.Half2.values,y)(one),
            mc_correlation=spearmanr(g.Half1,g.Half2).statistic))
        print(study, occasion,n,int(y.sum()), np.round(means,5),flush=True)
    for filename,table in [("scores",rows),("paired",comparisons),("diagnostics",diagnostics)]:
        pd.DataFrame(table).to_csv(ROOT/f"{filename}.csv",index=False)

if __name__=="__main__":
    main()

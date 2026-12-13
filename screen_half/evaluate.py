"""Matched, source-stratified family bootstrap with fixed cross-fitted scores."""
import os
for variable in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[variable]='1'
import sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from predict import HERE, PRE, KEYS, read

sys.path.insert(0,str(PRE))
from score import OCCASIONS, B, ranker

FOCUS='MarginalHalf'
REFS=['Random','SizeLogit','Direct','Recovery','Marginal','Oracle']
METHODS=REFS+[FOCUS]


def merged():
    frozen=read(PRE/'predictions.csv.gz')
    new=read(HERE/'predictions.csv.gz')
    pd.testing.assert_frame_equal(frozen[KEYS],new[KEYS])
    data=frozen.merge(new, on=KEYS, how='left', sort=False, validate='one_to_one')
    assert not data.isna().any().any()
    return data


def curves(g):
    # Piecewise-linear accumulation implements fractional boundary ties.
    x=g[FOCUS].to_numpy()
    _,members=np.unique(-x,return_inverse=True)
    members=members.ravel()
    knots=np.r_[0,np.bincount(members).cumsum()]
    budget=np.arange(5.,50.001,.25)
    cut=100*g.paired.mean()
    if 5<=cut<=50:
        budget=np.unique(np.r_[budget,cut])
    cost=len(g)*(budget/100)
    def mass(v):
        return np.interp(cost,knots,np.r_[0,np.bincount(members,weights=v).cumsum()])
    hits=mass(g.J)
    recovered=mass(g.paired)
    prevalence=g.J.mean()
    return pd.DataFrame(dict(study=g.study.iloc[0],occasion=g.occasion.iloc[0],method=FOCUS,
                             families=len(g),paired=int(g.paired.sum()),hits=int(g.J.sum()),
                             prevalence=prevalence,recovery_percent=cut,budget_percent=budget,
                             selected_weight=cost,selected_paired_weight=recovered,
                             selected_hit_weight=hits,hit=hits/cost,lift=hits/cost/prevalence))


def assess(g):
    study=g.study.iloc[0]
    task=g.occasion.iloc[0]
    n=len(g)
    assert g.family.nunique()==n
    y=g.J.to_numpy()
    recovered=g.paired.to_numpy(dtype=float)
    g['Random']=float(y.mean())
    common=dict(study=study,occasion=task,families=n,paired=int(recovered.sum()),
                hits=int(y.sum()),prevalence=y.mean(),cost=.2*n)
    one=np.ones(n)
    funcs=[ranker(g[m].to_numpy(),y) for m in METHODS]
    values=np.array([f(one) for f in funcs])
    losses=(g[METHODS].to_numpy()-y[:,None])**2
    resampled=np.empty((B,len(METHODS)))
    bs=np.empty_like(resampled)
    rng=np.random.default_rng(20261213)
    strata=list(g.groupby('origin').indices.values())
    for j in range(B):
        ix=np.concatenate([rng.choice(h,len(h)) for h in strata])
        w=np.bincount(ix,minlength=n)
        resampled[j]=[fn(w) for fn in funcs]
        bs[j]=w@losses/n
    scores=[]
    paired=[]
    decomposition=[]
    for i,method in enumerate(METHODS):
        brier=method not in ('Random','Recovery')
        lo,hi=np.quantile(resampled[:,i],[.025,.975])
        scores.append(dict(**common,method=method,hit=values[i],hit_lo=lo,hit_hi=hi,
                           lift=values[i]/y.mean(),brier=losses[:,i].mean() if brier else np.nan,
                           prediction=g[method].mean() if brier else np.nan))
        r=ranker(g[method].to_numpy(),recovered)(one)
        decomposition.append(dict(study=study,occasion=task,method=method,budget=.2*n,
                                  dual_weight=r*.2*n,recovered=r,agreement_if_recovered=values[i]/r,
                                  hit=values[i]))
        if method==FOCUS:
            continue
        dlo,dhi=np.quantile(resampled[:,-1]-resampled[:,i],[.025,.975])
        blo,bhi=np.quantile(bs[:,-1]-bs[:,i],[.025,.975])
        paired.append(dict(**common,method=FOCUS,reference=method,hit_delta=values[-1]-values[i],
                           lo=dlo,hi=dhi,brier_delta=(losses[:,-1]-losses[:,i]).mean() if brier else np.nan,
                           brier_lo=blo if brier else np.nan,brier_hi=bhi if brier else np.nan))
    block1=ranker(g.Block1.to_numpy(),y)(one)
    block2=ranker(g.Block2.to_numpy(),y)(one)
    diagnostics=dict(**common,block1=block1,block2=block2,
                     rank_correlation=spearmanr(g.Block1,g.Block2).statistic,
                     shared_vs_half=spearmanr(g.Marginal,g.MarginalHalf).statistic,
                     shared=g.Marginal.mean(),half=g.MarginalHalf.mean())
    return scores,paired,decomposition,diagnostics


def main():
    data=merged()
    groups=[data.query('study==@s and occasion==@t').reset_index(drop=True) for s,t in OCCASIONS]
    table=pd.concat([curves(g) for g in groups[:3]],ignore_index=True)
    assert len(table)==545
    table.to_csv(HERE/'curves.csv',index=False,lineterminator='\n')
    with ThreadPoolExecutor(max_workers=4) as pool:
        items=list(pool.map(assess,groups))
    for j,name in enumerate(['scores','paired','yield','diagnostics']):
        rows=[item[j] for item in items]
        out=pd.DataFrame(rows if name=='diagnostics' else [x for block in rows for x in block])
        out.to_csv(HERE/(name+'.csv'),index=False,lineterminator='\n')
        if name=='scores':
            checks=out.query("method!=@FOCUS").merge(read(PRE/'scores.csv'),
                       on=['study','occasion','method'],validate='one_to_one')
            assert len(checks)==6*len(REFS)
            for field in ['hit','hit_lo','hit_hi','lift','brier','prediction']:
                np.testing.assert_allclose(checks[field+'_x'],checks[field+'_y'],rtol=0,atol=1e-13,equal_nan=True)
            print(out.loc[out.method==FOCUS,['study','occasion','hit','lift','prediction','brier']].to_string(index=False))
        if name=='paired':
            print(out.loc[out.reference.isin(['Direct','Recovery','Marginal']),
                      ['study','occasion','reference','hit_delta','lo','hi','brier_delta','brier_lo','brier_hi']].to_string(index=False))


if __name__=='__main__':
    main()

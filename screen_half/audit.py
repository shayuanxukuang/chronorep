"""Independent checks on the component draws, ranking and paired intervals."""
import argparse
import hashlib
import json
import os
from pathlib import Path
for variable in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[variable]='1'
import numpy as np
import pandas as pd

DIR=Path(__file__).resolve().parent
OLD=DIR.parent/'precapture'
KEY=['study','id','family','origin','fold','occasion']
ARM='MarginalHalf'


def load(name):
    return pd.read_csv(name, dtype={'origin':str},float_precision='round_trip')


def close(x,y):
    np.testing.assert_allclose(x,y,rtol=1e-13,atol=1e-13)


def select(x,y,pct=20.):
    """Choose the top fraction by direct order statistic, allowing ties."""
    n=x.shape[-1]
    budget=pct*n/100.
    pivot=n-int(np.ceil(budget))
    cutoff=np.partition(x,pivot,axis=-1)[...,pivot: pivot+1]
    tie=x==cutoff
    above=x>cutoff
    fill=(budget-above.sum(-1))/tie.sum(-1)
    assert (fill>=-1e-10).all() and (fill<=1+1e-10).all()
    return ((above*y).sum(-1)+fill*(tie*y).sum(-1))/budget


def resample(g,intervals):
    """Recreate sampled rows explicitly, independently of score.py's weights."""
    rng=np.random.default_rng(20261213)
    refs=['Direct','Recovery','Marginal']
    methods=refs+[ARM]
    groups=[np.flatnonzero(g.origin.to_numpy()==v) for v in sorted(set(g.origin))]
    y=g.J.to_numpy()
    x={m:g[m].to_numpy() for m in methods}
    res=[]
    for start in range(0,2000,40):
        ids=np.stack([np.concatenate([rng.choice(s,len(s)) for s in groups]) for _ in range(40)])
        hit=np.stack([select(x[m][ids],y[ids]) for m in methods])
        res.append(hit[-1:]-hit[:-1])
    delta=np.concatenate(res,axis=1)
    lo,hi=np.quantile(delta,[.025,.975],axis=1)
    close(intervals.loc[refs,'lo'],lo)
    close(intervals.loc[refs,'hi'],hi)


def main():
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('--rerank',action='store_true',help='rerank all explicit bootstrap samples for three key contrasts')
    args=arg.parse_args()
    run=json.loads((DIR/'run.json').read_text())
    for name,d in run['files'].items():
        assert hashlib.sha256((DIR.parent/name).read_bytes()).hexdigest()==d,name
    base=load(OLD/'predictions.csv.gz')
    new=load(DIR/'predictions.csv.gz')
    truth=load(OLD/'inputs'/'outcomes.csv')
    pd.testing.assert_frame_equal(new[KEY],truth[KEY])
    pd.testing.assert_frame_equal(base[truth.columns],truth,rtol=1e-13,atol=1e-13)
    assert len(new)==49297 and new.groupby(['study','family']).ngroups==18484
    assert new.groupby(['study','family']).fold.nunique().max()==1
    assert new.groupby(['study','origin','occasion','fold']).ngroups==65
    assert not new.duplicated(['study','occasion','family']).any()
    assert (base.J<=base.paired).all()
    assert np.array_equal((base.n1>0)&(base.n2>0),base.paired)
    close(select(np.array([4,2,2,1,0,0,0,0,0,0]),np.array([1,1,0,0,0,0,0,0,0,0])),.75)
    for r in (1,2):
        shared=new[f'SharedHits{r}']
        independent=new[f'IndependentHits{r}']
        assert shared.between(0,4096).all() and independent.between(0,4096).all()
        close(base.Recovery*shared/4096,base[f'Half{r}'])
        close(base.Recovery*(shared+independent)/8192,new[f'Block{r}'])
    close(new[ARM],(new.Block1+new.Block2)/2)
    close(new[ARM],(new.Independent+base.Marginal)/2)
    assert new[ARM].between(0,base.Recovery).all()
    data=base.merge(new,on=KEY,validate='one_to_one')
    scores=load(DIR/'scores.csv').set_index(['study','occasion','method']).sort_index()
    original=load(OLD/'scores.csv').set_index(['study','occasion','method']).sort_index()
    paired=load(DIR/'paired.csv').set_index(['study','occasion','reference']).sort_index()
    yields=load(DIR/'yield.csv').set_index(['study','occasion','method']).sort_index()
    curve=load(DIR/'curves.csv')
    assert len(scores)==len(yields)==42 and len(paired)==36 and len(curve)==545
    assert set(curve.method)=={ARM}
    assert len(curve.query('budget_percent==20'))==3
    contrasts=[]
    for (study,occasion),g in data.groupby(['study','occasion']):
        score=scores.loc[(study,occasion)]
        delta=paired.loc[(study,occasion)]
        decomp=yields.loc[(study,occasion)]
        y=g.J.to_numpy()
        for m in score.index:
            x=np.zeros(len(g)) if m=='Random' else g[m].to_numpy()
            hit=select(x,y)
            r=select(x,g.paired.to_numpy())
            close([hit,hit/y.mean()],score.loc[m,['hit','lift']].to_numpy(float))
            close([r,hit/r,hit],decomp.loc[m,['recovered','agreement_if_recovered','hit']].to_numpy(float))
            if m not in ('Recovery','Random'):
                close(np.mean((x-y)**2),score.loc[m,'brier'])
            if m!=ARM:
                close(score.loc[ARM,'hit']-hit,delta.loc[m,'hit_delta'])
                close(score.loc[m,['hit','hit_lo','hit_hi','lift']].to_numpy(float),
                      original.loc[(study,occasion,m),['hit','hit_lo','hit_hi','lift']].to_numpy(float))
        for c in curve.loc[(curve.study==study)&(curve.occasion==occasion)].itertuples():
            val=select(g[ARM].to_numpy(),y,c.budget_percent)
            r=select(g[ARM].to_numpy(),g.paired.to_numpy(),c.budget_percent)
            close([val,val/y.mean(),r],[c.hit,c.lift,c.selected_paired_weight/c.selected_weight])
        if args.rerank:
            resample(g,delta)
        contrasts.extend((delta.loc[r,'lo']<=0<=delta.loc[r,'hi']) for r in ['Recovery','Direct','Marginal'])
    print('Checks passed across 49,297 rows, 65 folds and 545 curve points.')
    print('Paired hit-rate ranges spanning zero:',sum(contrasts),'of',len(contrasts))
    if args.rerank:
        print('Independently reranked all 2,000 paired draws on each of six occasions.')


if __name__=='__main__':
    main()

"""Conditional paired counts. Execute the code-level comparison and two overlap diagnostics."""
import os,sys
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
sys.dont_write_bytecode=True
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
D=Path(__file__).resolve().parent; G=D.parent/'invivo/data'; L=D.parent/'biology/data/larry'
sys.path[:0]=[str(G.parent),str(D.parent/'software/src')]
import ridge,chronorep
from chronorep import _math as math
SEED=24134242
def source(t):
    z=np.load(L/'cells.npz'); s=pd.read_csv(L/'meta.csv')
    j=np.flatnonzero(s.day==4); rows=s.iloc[j]; assert len(rows)==rows.family.nunique()==296
    X=z['X']; assert np.allclose(np.expm1(X).sum(1),10000.)
    genes=pd.Index(z['genes']);target=pd.Index(t['genes']).str.upper()
    assert target.is_unique and genes.is_unique
    # The early assay has the same gene universe, including genes absent from late panels.
    match=genes.intersection(target,sort=False).difference(
        'GFP EGFP LARRY CELLTAG BARCODE TD-TOMATO TDTOMATO MSCARLET T-SAPPHIRE'.split(),sort=False)
    X=X[:,genes.get_indexer(match)]
    Xs=np.stack([X[z['family']==i].mean(0,dtype=float) for i in rows.family])
    Xt=t['X'][:,target.get_indexer(match)]
    assert np.array_equal([(z['family']==i).sum() for i in rows.family],rows.n_early)
    y=np.load(L/'target.npz')
    cls=np.isin(y['labels'],['Neutrophil','Monocyte']);assert cls.sum()==2
    a,b=[np.c_[y[k][j][:,~cls].sum(1),y[k][j][:,cls].sum(1)] for k in ('a','b')]
    out=rows[['family','n_early','fold']].copy()
    out[['a_other','a_nm','b_other','b_nm']]=np.c_[a,b]
    out.to_csv(D/'source_counts.csv',index=False)
    model,grid,selection,_,_=ridge.fit(Xs,a,b,rows.fold.to_numpy())
    pd.DataFrame(grid).to_csv(D/'source_grid.csv',index=False)
    pd.DataFrame({'symbol':match[model['j']],'center':model['center']}).to_csv(D/'early_features.csv',index=False)
    p,alpha=ridge.forecast(model,Xt)['E']
    def pc(x):return (x[:,model['j']]-model['center'])@model['basis']
    xs=pc(Xs);xt=pc(Xt)
    norm=lambda a:np.linalg.norm(a,axis=1)
    radius=norm(xs)
    direction=xt.mean(0)
    direction/=np.linalg.norm(direction)
    shift=dict(early_shared=len(match),source_training=len(Xs),source_nm=float(model['pop'][1]),
             source_selection=selection['E'],source_pc_radius95=np.quantile(radius,.95),
             target_median_radius=np.median(norm(xt)),target_radius_above95=int(sum(norm(xt)>np.quantile(radius,.95))),
             centroid_distance_source_sd=float((xt@direction).mean()/(xs@direction).std()),
             fraction_beyond_projected_source_max=float(((xt@direction)>(xs@direction).max()).mean()),
             target_nm_mean=p[:,1].mean(),target_nm_min=p[:,1].min(),target_nm_max=p[:,1].max())
    (D/'shift.json').write_text(json.dumps(shift,indent=2)); print(shift,flush=True)
    return p,alpha,norm(xt)
def target():
    t=np.load(G/'paired.npz'); ids=t['family'];n=len(ids)
    v=pd.read_csv(D/'sample4_scores.csv.gz')
    j=pd.read_csv(G.parent/'identity/joint.csv',keep_default_na=False)
    j=j[j['sample'].str.startswith('T2_')].reset_index(drop=True)
    pd.testing.assert_frame_equal(j[['row','sample','cell']],v[['row','sample','cell']])
    v['family']=j.family
    a,b=[pd.crosstab(v[v.recipient==r].family,v[v.recipient==r].positive).reindex(index=ids,columns=[False,True],fill_value=0).to_numpy(int)
            for r in ('E2','E3')]
    for arr,name in zip((a,b),('a','b')):np.testing.assert_array_equal(arr.sum(1),t[name].sum(1))
    v=v[v.family.isin(ids)]
    print(n,'codes',a.sum(0),b.sum(0),flush=True)
    meta=pd.read_csv(G/'overlap.csv',dtype={'components':str}).set_index('family').loc[ids].reset_index()
    sets=[set(i.split('|')) for i in meta.components]
    meta['unrelated_direct']=[sum(not (r&s) for r in sets) for s in sets]
    meta['unrelated_group']=[sum(meta.cluster!=k) for k in meta.cluster]
    assert np.array_equal(n-1-meta.direct_overlap,meta.unrelated_direct)
    meta['n_early']=t['n_early']
    meta[['E2_other','E2_nm','E3_other','E3_nm']]=np.c_[a,b]
    p,alpha,radius=source(t)
    meta['source_p_nm']=p[:,1];meta['pc_radius']=radius
    meta.to_csv(D/'target_counts.csv',index=False)
    return a,b,meta,p,alpha,sets
def calibrate(a,b,p,pt,src_alpha):
    m=len(a); inner=np.arange(m)%4
    y=.5*(a/a.sum(1,keepdims=True)+b/b.sum(1,keepdims=True))
    pm,pp=np.empty_like(p),np.empty_like(p)
    for k in range(4):
        tr=inner!=k; pm[~tr],pp[~tr]=math.update(y[tr],p[tr],p[~tr])
    mean,pop=math.update(y,p,pt)
    model=chronorep.fit(p,a,b)
    assert np.allclose(model.adjust(pt),mean*(1-model.shrink)+pop*model.shrink)
    def spread(q):
        alpha=math.concentration(a,b,q)
        i,s=math.loglik(a,b,q,alpha)
        if logsumexp(s-i)<=np.log(m): w=0.
        elif logsumexp(i-s)<=np.log(m):w=1.
        else:
            opt=minimize_scalar(lambda t:-math.mixture(i,s,t).sum(),method='bounded',bounds=(0.,1.),options={'xatol':1e-7})
            assert opt.success
            w=float(opt.x)
        return alpha,w
    ap,wp=spread(pp);am,wm=spread(pm)
    return {'frozen_shared':(pt,src_alpha,1.),'frozen_half':(pt,src_alpha,.5),
            'fitted_mixture':(mean,am,wm),'ratio_half':(mean,am,.5),
            'population_fitted':(pop,ap,wp),'population_half':(pop,ap,.5),
            'shrink_half':(model.adjust(pt),model.alpha,.5)},model.shrink
def evaluate():
    a,b,meta,p,alpha,sets=target();ids=meta.family.to_numpy(); groups=meta.cluster.to_numpy()
    n=len(ids);m=16 if n>=17 else min(8,n-1)
    assert n>=5
    cm=.5*(a/a.sum(1,keepdims=True)+b/b.sum(1,keepdims=True))
    print('Average target NM composition',cm[:,1].mean(),flush=True)
    def splits(rng,rule):
        if rule=='code':
            tests=np.array_split(rng.permutation(n),5 if n>=20 else n)
            for test in tests:
                yield test,np.setdiff1d(np.arange(n),test)
        elif rule=='component':
            for i in range(n):
                pool=np.flatnonzero([not (sets[i]&s) for s in sets])
                if len(pool)>=m:yield np.array([i]),pool
        elif rule=='cluster':
            for g in np.unique(groups):
                pool=np.flatnonzero(groups!=g)
                if len(pool)>=m:yield np.flatnonzero(groups==g),pool
    preds=[];fits=[]
    def schedule(rule,idx,save):
        rng=np.random.default_rng(np.random.SeedSequence([SEED,idx,('code','component','cluster').index(rule)]))
        score={};seen=np.zeros(n,int)
        for f,(test,pool) in enumerate(splits(rng,rule)):
            cal=rng.choice(pool,size=m,replace=False);seen[test]+=1
            assert not set(cal)&set(test)
            if rule!='code':assert not set.union(*(sets[i] for i in cal))&set.union(*(sets[i] for i in test))
            if rule=='cluster':assert not set(groups[cal])&set(groups[test])
            arms,r=calibrate(a[cal],b[cal],p[cal],p[test],alpha)
            if save:fits.append(dict(rule=rule,schedule=idx,fold=f,m=m,shrink=r,
                     test=' '.join(ids[test]),calibration=' '.join(ids[cal]),eligible_pool=len(pool)))
            for k,(q,al,w) in arms.items():
                nll=-math.mixture(*math.loglik(a[test],b[test],q,al),w)
                qa,qb=ridge.proportions(a[test],b[test])
                err=.5*(((q-qa)**2+(q-qb)**2).sum(1))
                score.setdefault(k,np.zeros((n,2)))[test]=np.c_[nll,err]
                if save:
                    for ii,i in enumerate(test):
                        preds.append(dict(rule=rule,schedule=idx,fold=f,family=ids[i],method=k,
                            nm=q[ii,1],alpha=al,w=w,nll=nll[ii],mse=err[ii]))
        if rule=='code':assert (seen==1).all()
        assert seen.max()<=1
        if save:return
        ix=rng.integers(0,n,n)
        return {(k,h):v[ix,r].mean() for k,v in score.items() for r,h in enumerate(('nll','mse'))}
    for rule in ('code','component','cluster'):
        for j in range(10):schedule(rule,j,True)
    frame=pd.DataFrame(preds);pd.DataFrame(fits).to_csv(D/'schedules.csv',index=False)
    frame.to_csv(D/'predictions.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    stats=frame.groupby(['rule','method']).agg(codes=('family','nunique'),nll=('nll','mean'),mse=('mse','mean'),predicted_nm=('nm','mean'))
    stats.to_csv(D/'scores.csv')
    print(stats.round(5).to_string(),flush=True)
    draws=pd.DataFrame([schedule('code',j,False) for j in range(10,310)])
    contrasts=[]
    for k in stats.loc['code'].index:
        if k=='shrink_half':continue
        for h in ('nll','mse'):
            diff=draws[('shrink_half',h)]-draws[(k,h)]
            est=stats.loc[('code','shrink_half'),h]-stats.loc[('code',k),h]
            contrasts.append(dict(metric=h,reference=k,point=est,q025=diff.quantile(.025),q975=diff.quantile(.975),resamples=len(diff)))
    contrasts=pd.DataFrame(contrasts);contrasts.to_csv(D/'contrasts.csv',index=False)
    draws.columns=[k+'_'+h for k,h in draws.columns]
    draws.to_csv(D/'resamples.csv',index=False)
    print(contrasts.round(5).to_string(index=False))
if __name__=='__main__':evaluate()


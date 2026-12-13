"""Paired tests of upstream predictors with identical downstream scoring rules."""
import os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[k]='1'
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import sys,json,time
import numpy as np
import pandas as pd
import hashlib,platform,scipy
U=Path(__file__).resolve().parent
R2=Path(os.environ.get("CHRONO_ROOT","G:/insect/MitoFormer"))/'runs/chrono_rep_bib_round2_20261212'
def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
BASE=Path(os.environ.get('CHRONO_INTEGRATED',U.parents[1]/'chrono_integrated_20261213'))
sys.path[:0]=[str(BASE),str(R2)]
import adapt,cohort,event_kernel
from simulate import stream

@lru_cache(maxsize=3)
def load(study):
    return cohort.load(study,False)[:3]

def shrink(p,a,b,cal,te):
    y=.5*(a[cal]/a[cal].sum(1,keepdims=True)+b[cal]/b[cal].sum(1,keepdims=True))
    inner=np.arange(16)%4
    mo,po=np.empty_like(y),np.empty_like(y)
    for f in range(4):
        tr=inner!=f
        mo[~tr],po[~tr]=adapt.update(y[tr],p[cal[tr]],p[cal[~tr]])
    grid=mo[None]+adapt.SHRINK[:,None,None]*(po-mo)[None]
    j=adapt.choose(-(y*np.log(grid)).sum(axis=(1,2))/16)
    alpha=adapt.concentration(a[cal],b[cal],grid[j])
    s=adapt.SHRINK[j]
    mean,pop=adapt.update(y,p[cal],p[te])
    return (1-s)*mean+s*pop,alpha,s

def sim(p,alpha,w,n,m,seed):
    # U and J from the same simulations to calculate P(S|U) coherently.
    rng=np.random.default_rng(seed)
    u=rng.dirichlet(alpha*p,size=8192)
    v=rng.dirichlet(alpha*p,size=8192)
    def top(X):
        h=X.argmax(1)
        return h,(X==X.max(1,keepdims=True)).sum(1)==1
    l,a=top(rng.multinomial(int(n),u))
    J=U0=0.
    for h,theta in [(1-w,v),(w,u)]:
        r,b=top(rng.multinomial(int(m),theta))
        U0+=h*(a&b).mean()
        J+=h*(a&b&(l==r)).mean()
    assert U0>0 and 0<=J<=U0
    return U0,J/U0,J

@lru_cache(maxsize=1)
def roles():
    table=pd.read_csv(BASE/'tables/calibration.csv')
    r=table[table.m==16].sort_values('rank_in_calibration')
    return {k:g.row.to_numpy() for k,g in r.groupby(['job','seed','fold'])}

def evaluate(task):
    df,seed=task
    m,A,B=load(df.study.iloc[0])
    job=df.job.iloc[0]
    rows=df.row.to_numpy()
    a,b=A[rows],B[rows]
    P=np.stack(df.p.map(json.loads))
    idx=np.arange(len(df))
    x=np.empty_like(P)
    alpha=np.zeros(len(x))
    if seed==-1:
        x=P.copy()
        alpha[:]=df.alpha.iloc[0]
        w=1.
        policy='Shared'
    else:
        w=.5
        policy='Shrink-half'
    out=[]
    for k in ([-1] if seed==-1 else range(5)):
        te=idx if k==-1 else idx[df.fold.to_numpy()==k]
        s=np.nan
        if k!=-1:
            cal=pd.Index(rows).get_indexer(roles()[job,seed,k])
            assert min(cal)>=0 and len(set(cal))==16 and not set(te)&set(cal)
            assert not set(df.family.iloc[te])&set(df.family.iloc[cal])
            x[te],alpha[te],s=shrink(P,a,b,cal,te)
        p,al=x[te],alpha[te[0]]
        assert (p>0).all() and np.allclose(p.sum(1),1)
        q=df.iloc[te].copy()
        n,r=a[te].sum(1),b[te].sum(1)
        q['policy']=policy
        q['seed']=seed
        q['alpha']=al
        q['shrink']=s
        q['p']=[json.dumps(t.tolist()) for t in p]
        q['n1']=n
        q['n2']=r
        q['nll']=-adapt.mixture(*adapt.loglik(a[te],b[te],p,al),w)
        q['composition']=.5*(((a[te]/n[:,None]-p)**2+(b[te]/r[:,None]-p)**2).sum(1))
        yy,zz=a[te],b[te]
        unique=((yy==yy.max(1,keepdims=True)).sum(1)==1)&((zz==zz.max(1,keepdims=True)).sum(1)==1)
        y=(unique&(yy.argmax(1)==zz.argmax(1))).astype(float)
        q['U']=unique
        q['J']=y
        q['D']=np.nan
        ok=(n>=2)&(r>=2)
        d1,d2=yy/n[:,None],zz/r[:,None]
        diff=((d1-d2)**2).sum(1)
        q.loc[ok,'D']=diff[ok]-(1-(d1[ok]**2).sum(1))/(n[ok]-1)-(1-(d2[ok]**2).sum(1))/(r[ok]-1)
        q['D_err']=2*(1-w)*(1-(p*p).sum(1))/(1+al)-q.D
        q['D_mse']=q.D_err**2
        seeds=np.array([stream(job,i) for i in rows[te]],dtype=np.uint64)
        i0,i1=event_kernel.blocks(p,al,n,r,seeds)
        pb=(1-w)*i0+w*i1
        err=pb-y[:,None]
        q['J_hat']=pb.mean(1)
        q['J_gap']=q.J_hat-q.J
        q['J_brier']=(err.sum(1)**2-(err**2).sum(1))/56
        deep=(n>=5)&(r>=5)
        q['deep']=deep
        z=np.full((len(te),3),np.nan)
        for i in np.flatnonzero(deep):
            z[i]=sim(p[i],al,w,n[i],r[i],seeds[i])
        q['U_hat'],q['SU_hat'],q['J_sim']=z.T
        q['U_gap']=q.U_hat-q.U.astype(float)
        q['SU_gap']=(q.SU_hat-q.J).where(q.U)
        q['SU_brier']=q.SU_gap**2
        out.append(q)
    assert np.all(alpha>0) and len(pd.concat(out))==len(df)
    return pd.concat(out)

def main():
    ts=time.monotonic()
    event_kernel.prepare()
    data=pd.read_csv(U/'source_predictions.csv',dtype={'origin':str},float_precision='round_trip')
    work=[(d,seed) for _,d in data.groupby(['job','arm']) for seed in ([-1]+(list(range(2026121300,2026121310)) if d['mode'].iloc[0]=='transfer' else []))]
    print('jobs',len(work),flush=True)
    with ProcessPoolExecutor(max_workers=6) as ex:
        df=pd.concat(ex.map(evaluate,work,chunksize=2),ignore_index=True)
    assert len(df)==5*(3448+10*1462)
    assert not df.duplicated(['study','mode','arm','row','seed']).any()
    assert np.isfinite(df[['nll','composition','J_hat','J_brier']]).all().all()
    assert (df.deep==df.SU_hat.notna()).all()
    df.to_parquet(U/'records.parquet',index=False)
    # Independently verify the original source Ridge shared and calibrated results.
    r=pd.read_csv(R2/'results/RECORDS.csv',float_precision='round_trip',low_memory=False)
    base=r.loc[r.model=='ES',['study','mode','row','mse','nll','event']]
    check=base.merge(df[(df.arm=='Ridge')&(df.policy=='Shared')],on=['study','mode','row'],validate='one_to_one')
    assert len(check)==3448 and (check.event==check.J).all()
    di={'rows':len(check),'source_NLL':abs(check.nll_x-check.nll_y).max(),'source_MSE':abs(check.mse-check.composition).max()}
    ref=pd.read_parquet(BASE/'tables/predictions.parquet',filters=[('method','==','Shrink-half'),('m','==',16)])
    orig=df[(df.arm=='Ridge')&(df.policy=='Shrink-half')]
    check=orig.merge(ref,on=['study','row','seed'],validate='one_to_one')
    assert len(check)==14620
    di.update(shrink_rows=len(check),shrink_NLL=abs(check.nll_x-check.nll_y).max(),
              shrink_MSE=abs(check.composition_x-check.composition_y).max(),
              shrink_J=abs(check.J_hat-check.prob).max())
    assert max(di[k] for k in di if 'rows' not in k)<1e-6,di
    di['seconds']=time.monotonic()-ts
    di['versions']=[platform.python_version(),np.__version__,scipy.__version__,pd.__version__]
    di['hashes']={str(p):sha(p) for p in [U/'evaluate.py',U/'records.parquet',BASE/'adapt.py',BASE/'event_kernel.rs',BASE/'tables/calibration.csv',U/'source_predictions.csv']}
    (U/'checks.json').write_text(json.dumps(di,indent=2))
    print(di,flush=True)
if __name__=='__main__':
    main()

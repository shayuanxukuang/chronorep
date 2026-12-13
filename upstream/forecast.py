"""Fit once per distinct training set. Only test early RNA enters prediction."""
import maps
from extract import U,R2,DATA,STUDIES,sha
import os,sys,time,json,platform
from concurrent.futures import ProcessPoolExecutor,as_completed
import scipy
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.special import softmax,log_softmax
from scipy.optimize import minimize
from functools import lru_cache
from importlib.metadata import version
sys.path.insert(0,str(R2))
import model,cohort

from pathlib import Path
PRED=Path(os.environ.get('CHRONO_FIT',U/'fit5000'))
DATA=Path(os.environ.get('CHRONO_AGGREGATES',DATA))
ARMS={'CoSpar':[3,10,30], 'LineageOT':[3,10,30], 'KNN':[3,10,30], 'MLP':[.001,.01]}
T1={'CellTag':2.5,'LARRY':2,'STRACK':7}

def mlp(x,y,te,lam):
    rng=np.random.default_rng(maps.SEED)
    n,d=x.shape
    c=y.shape[1]
    k=32
    a=(d+1)*k
    x=np.c_[x,np.ones(n)]
    y0=np.r_[rng.normal(size=a)/np.sqrt(d),rng.normal(size=(k+1)*c)/np.sqrt(k)]
    def eval(z):
        W=z[:a].reshape(-1,k); V=z[a:].reshape(-1,c)
        h=np.tanh(x@W); h1=np.c_[h,np.ones(n)]
        u=h1@V
        loss=-(log_softmax(u,axis=1)*y).sum()/n+lam*(z@z)/2
        g=(softmax(u,axis=1)-y)/n
        gv=h1.T@g
        gw=x.T@((g@V[:-1].T)*(1-h**2))
        return loss, np.r_[gw.ravel(),gv.ravel()]+lam*z
    res=minimize(eval,y0,jac=True,method='L-BFGS-B',options={'maxiter':5000,'maxls':40,'ftol':1e-10})
    if res.nit==5000 and not res.success:
        first=res.fun
        res=minimize(eval,y0,jac=True,method='L-BFGS-B',
            options={'maxiter':20000,'maxfun':40000,'maxls':40,'ftol':1e-10})
        assert res.fun<=first+1e-9
    assert np.isfinite(res.fun) and res.success,(res.message,res.nit,lam)
    z=res.x
    h=np.tanh(np.c_[te,np.ones(len(te))]@z[:a].reshape(-1,k))
    p=softmax(np.c_[h,np.ones(len(te))]@z[a:].reshape(-1,c),axis=1)
    return p,dict(loss=float(res.fun),gradient_max=float(np.abs(res.jac).max()),it=int(res.nit),converged=bool(res.success),message=str(res.message))

@lru_cache(maxsize=1)
def full(s):
    m,a,b,_,X,_=cohort.load(s)
    late=np.load(DATA/f'{s}.npy',mmap_mode='r')
    return m,a,b,X,late

def node(s,tr,te):
    start=time.monotonic()
    m,a,b,X,late=full(s)
    assert m.day.iloc[tr].nunique()==1
    assert not set(m.family.iloc[tr]) & set(m.family.iloc[te])
    n=len(tr)
    day=m.day.iloc[tr[0]]
    a,b=a[tr],b[tr]
    x=X[m.xid.iloc[tr]]
    pca=model.encode(x,a,b)
    j=pca['j']
    def transform(t):
        return (t.astype(float)-pca['center'])@pca['basis']
    z=transform(x[:,j])
    v=transform(X[m.xid.iloc[te].to_numpy()[:,None],j])
    y1,y2=model.proportions(a,b)
    y=.5*(y1+y2)
    zlate=transform(late[np.r_[tr,tr+len(m)][:,None],j])
    co,ot,info=maps.maps(z,zlate,T1[s],float(day))
    closest=np.argsort(cdist(v,z),axis=1,kind='stable')
    out={}
    for name,map_ in [('CoSpar',co),('LineageOT',ot),('KNN',None)]:
        train=y if map_ is None else map_ @ np.vstack((y1,y2))
        out[name]=np.stack([train[closest[:,:k]].mean(1) for k in ARMS[name]])
    nets=[]
    for lam in ARMS['MLP']:
        pred,report=mlp(z,y,v,lam)
        nets.append(pred); info['MLP'+str(lam)]=report
    out['MLP']=np.stack(nets)
    for probs in out.values():
        assert probs.min()>=0 and np.max(np.abs(probs.sum(axis=2)-1))<1e-8
    return dict(**out,pop=pca['pop'],train=tr,query=te,info=json.dumps(info),elapsed=time.monotonic()-start)

def plan():
    jobs={}
    nodes={}
    def key(s,tr,te):
        k=(s,tuple(tr))
        if k not in nodes:
            nodes[k]=(f'{s}_{len(nodes):03d}',set())
        nodes[k][1].update(te)
        return nodes[k][0]
    split=pd.read_csv(R2/'results/SPLITS.csv')
    for s in STUDIES:
        m=cohort.load(s,False)[0]
        for mode,src,day,k,tr,te,_ in cohort.jobs(s,m):
            name=f'{s}_{src}_{day}_{mode}_{k}'
            f=m.fold.to_numpy()[tr]
            for role,idx in [('train',tr),('test',te)]:
                logged=split.loc[(split.job==name)&(split.role==role)]
                assert np.array_equal(idx,logged.row)
                assert np.array_equal(m.family.iloc[idx],logged.family)
            outer=key(s,tr,te)
            inner={int(j):key(s,tr[f!=j],tr[f==j]) for j in np.unique(f)}
            jobs[name]=dict(study=s,mode=mode,source=src,k=k,day=int(day),train=tr.tolist(),test=te.tolist(),outer=outer,inner=inner)
    assert len(jobs)==77
    return jobs,{v[0]:(s,np.array(tr),np.array(sorted(v[1]))) for (s,tr),v in nodes.items()}

def choose(jobs):
    rows=[]
    params=[]
    for name,job in jobs.items():
        s=job['study']
        m,a,b,labels,_,_=cohort.load(s,False)
        tr,te=np.array(job['train']),np.array(job['test'])
        fold=m.fold.to_numpy()[tr]
        inn={k:dict(np.load(PRED/(f+'.npz'))) for k,f in job['inner'].items()}
        out=dict(np.load(PRED/(job['outer']+'.npz')))
        ix=pd.Index(out['query']).get_indexer(te)
        assert min(ix)>=0 and np.array_equal(out['train'],tr)
        ref=R2/'results'/f'predictions/{name}.npz'
        with np.load(ref) as q, np.load(R2/'results/models'/f'{name}.npz') as z:
            assert np.array_equal(q['row'],te)
            fits={'Ridge':(q['E'],float(z['E_alpha']))}
        for arm,grid in ARMS.items():
            oof=np.empty((len(grid),len(tr),len(labels)))
            pop=np.empty_like(oof[0])
            for k,h in inn.items():
                idx=pd.Index(h['query']).get_indexer(tr[fold==k])
                assert min(idx)>=0 and np.array_equal(h['train'],tr[fold!=k])
                oof[:,fold==k]=h[arm][:,idx]
                pop[fold==k]=h['pop']
            candidates=[]
            for shrink in model.SHRINK:
                for j,par in enumerate(grid[:1] if shrink==1 else grid):
                    p=(1-shrink)*oof[j]+shrink*pop
                    alpha,nll=model.estimate(a[tr],b[tr],p)
                    candidates.append(dict(job=name,arm=arm,param=par,idx=j,shrink=shrink,alpha=alpha,inner_nll=nll))
            best=min(candidates,key=lambda t:t['inner_nll'])
            for c in candidates:
                params.append(dict(**c,selected=c is best))
            h=best['shrink']
            p=(1-h)*out[arm][best['idx'],ix]+h*out['pop']
            fits[arm]=(p,best['alpha'])
        for arm,(p,alpha) in fits.items():
            assert p.min()>0 and np.allclose(p.sum(1),1)
            for i,v in zip(te,p):
                r=m.iloc[i]
                rows.append(dict(job=name,study=s,mode=job['mode'],origin=r.source.split('_')[0] if s=='STRACK' else r.source,
                        family=r.family,row=i,day=int(r.day),fold=int(r.fold),arm=arm,alpha=alpha,p=json.dumps(v.tolist())))
    pd.DataFrame(params).to_csv(U/'selection.csv',index=False)
    d=pd.DataFrame(rows)
    assert len(d)==3448*5 and not d.duplicated(['study','mode','row','arm']).any()
    d.to_csv(U/'source_predictions.csv',index=False)

def run():
    assert sha(U/'protocol.md').upper()==json.loads((U/'freeze.json').read_text())['Hash']
    PRED.mkdir(exist_ok=True)
    jobs,nodes=plan()
    files=[U/'protocol.md',U/'extract.py',U/'maps.py',U/'forecast.py',R2/'model.py',R2/'cohort.py',R2/'results/SPLITS.csv',
          maps.OFF/'cospar-0.5.0-py3-none-any.whl',maps.VENDOR/'lineageot-0.2.0-py3-none-any.whl',U/'prior_protocol.md']
    for s in STUDIES:
        p=DATA/f'{s}.npy'
        assert json.loads(p.with_suffix('.json').read_text())['hash']==sha(p)
    status=dict(mlp_maxiter=5000,mlp_retry_limit=20000,jobs=jobs,nodes=len(nodes),hashes={str(p):sha(p) for p in files},
        python=platform.python_version(),packages={k:version(k) for k in ['scipy','numpy','pandas','networkx','anndata','POT','scanpy','newick','ete3','cvxopt','lineageot','cospar']})
    if (U/'plan.json').exists():
        assert json.loads((U/'plan.json').read_text())==json.loads(json.dumps(status))
    else:
        (U/'plan.json').write_text(json.dumps(status,indent=2))
    todo=[k for k in nodes if not (PRED/f'{k}.npz').exists()]
    started=time.monotonic()
    print('maps to fit',len(todo),len(nodes),flush=True)
    if todo:
        with ProcessPoolExecutor(max_workers=6,initializer=maps.setup) as ex:
            pending={ex.submit(node,*nodes[k]):k for k in todo}
            for i,f in enumerate(as_completed(pending)):
                k=pending[f]
                result=f.result()
                np.savez_compressed(PRED/f'{k}.npz',**result)
                if i%10==0:
                    print(i+1,k,'elapsed',round(time.monotonic()-started,1),flush=True)
    diag=[]
    for k in nodes:
        with np.load(PRED/f'{k}.npz') as f:
            diag.append(dict(node=k,training=len(f['train']),queries=len(f['query']),**json.loads(str(f['info']))))
    pd.DataFrame(diag).to_csv(U/'solver_diagnostics.csv',index=False)
    choose(jobs)
    print('done',len(diag),len(jobs),flush=True)

if __name__=='__main__':
    run()

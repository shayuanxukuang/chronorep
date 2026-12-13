"""Out-of-family predictions for sampled HSC versus Kit+ compartments in GSE134242."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import json,hashlib,sys
import numpy as np
import pandas as pd
from scipy.special import betaln,gammaln,logsumexp
from scipy.stats import hypergeom
import ridge
D=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def marks(x,n,y,m):
    u=(2*x!=n)&(2*y!=m)
    return u,u&((2*x>n)==(2*y>m))

def exact(n,m,k,p,alpha):
    """Binary predictive probabilities. Evaluate shared joint and independent laws on full support."""
    u,v=alpha*p,alpha*(1-p)
    def cm(x,n):return gammaln(n+1)-gammaln(x+1)-gammaln(n-x+1)
    def masses(n):
        x=np.arange(n+1)
        l=cm(x,n)+betaln(u+x,v+n-x)-betaln(u,v)
        assert abs(logsumexp(l))<1e-7
        return np.array([np.exp(l[2*x<n]).sum(),np.exp(l[2*x>n]).sum()])
    a,b=masses(n),masses(m)
    out=dict(I_U=a.sum()*b.sum(),I_J=a@b)
    t=np.arange(n+m+1)
    kernel=betaln(u+t,v+n+m-t)-betaln(u,v)
    y=np.arange(m+1)[None,:]
    tot=uniq=same=0.
    for i in range(0,n+1,128):
        x=np.arange(i,min(n+1,i+128))[:,None]
        law=np.exp(cm(x,n)+cm(y,m)+kernel[x+y])
        U,J=marks(x,n,y,m)
        tot+=law.sum()
        uniq+=law[U].sum()
        same+=law[J].sum()
    assert abs(tot-1)<1e-7
    out.update(S_J=same/tot,S_U=uniq/tot)
    for h in ('I','S'):out[h+'_SU']=out[h+'_J']/out[h+'_U']
    return out

def cond(n,m,k):
    x=np.arange(max(0,k-m),min(n,k)+1)
    law=hypergeom.pmf(x,n+m,k,n)
    assert abs(law.sum()-1)<1e-8
    U,J=marks(x,n,k-x,m)
    pu=law[U].sum();pj=law[J].sum()
    return dict(null_U=pu,null_J=pj,null_SU=pj/pu if pu else np.nan)

def blocked(fam):
    table=pd.read_csv(D/'identity/components.csv',dtype=str).set_index("family")
    sets=[set(table.loc[i,'components'].split('|')) for i in fam]
    groups=list(fam)
    for i,t in enumerate(sets):
        for j in range(i):
            if t&sets[j]:
                a,b=groups[i],groups[j]
                groups=[min(a,b) if g in (a,b) else g for g in groups]
    return np.array(groups)

def split(ids):
    keys,num=np.unique(ids,return_counts=True)
    def priority(k):return hashlib.sha256(('GSE134242/20261213/'+str(k)).encode()).hexdigest()
    order=sorted(zip(keys,num),key=lambda z:(-z[1],priority(z[0])))
    size=np.zeros(5,int); idx={}
    for k,v in order:
        i=int(np.argmin(size)); idx[k]=i; size[i]+=v
    return np.array([idx[x] for x in ids])

def predict(X,a,b,family,ids,label):
    folds=split(ids);rows=[];params=[]
    if len(np.unique(folds))<5:return pd.DataFrame(),pd.DataFrame()
    for f in range(5):
        train=np.flatnonzero(folds!=f);test=np.flatnonzero(folds==f)
        assert not set(ids[train])&set(ids[test])
        model,_,selection,_,_=ridge.fit(X[train],a[train],b[train],folds[train])
        pred=ridge.forecast(model,X[test])
        for name in ['E','P']:
            p,alpha=pred[name]
            N0,N1=ridge.nll(a[test],b[test],p,alpha)
            q1,q2=ridge.proportions(a[test],b[test])
            mse=.5*(((p-q1)**2+(p-q2)**2).sum(1))
            params.append(dict(split=label,fold=f,model=name,training=len(train),test=len(test),**selection[name]))
            for l,i in enumerate(test):
                n,m=a[i].sum(),b[i].sum()
                forecast=exact(n,m,2,p[l,0],alpha)
                rows.append(dict(family=family[i],model=name,fold=f,split=label,p_HSC=p[l,0],alpha=alpha,
                                 I_nll=N0[l],S_nll=N1[l],mse=mse[l],**forecast))
    return pd.DataFrame(rows),pd.DataFrame(params)

def raw(family,a,b):
    assert len(set(family))==len(family)
    n,m=a.sum(1),b.sum(1)
    x,y=a[:,0],b[:,0]
    assert (n>0).all() and (m>0).all()
    d=x/n-y/m
    with np.errstate(divide='ignore',invalid='ignore'):
        v=2*(x/n*(1-x/n)/(n-1)+y/m*(1-y/m)/(m-1))
    U,J=marks(x,n,y,m)
    df=pd.DataFrame(dict(family=family,block=blocked(family),n=n,m=m,x=x,y=y,minimum=np.minimum(n,m),D=2*d*d-v,V=v,
                         shift=d,U=U.astype(int),J=J.astype(int),SU=np.where(U,J,np.nan)))
    return pd.concat([df,pd.DataFrame([cond(n[i],m[i],x[i]+y[i]) for i in range(len(n))])],axis=1)

def interval(g,metric,group,seed):
    # Family resamples, or clusters of complete-tag sets with a common component.
    h=g[g.D.notna()] if metric in ['D','adjusted'] else g
    if metric!='adjusted':h=h[h[metric].notna()]
    ix,keys=pd.factorize(h[group],sort=True)
    N=len(keys)
    if not N:return dict(n=0,units=0)
    def measure(w):
        w=w/w.sum(1)[:,None]
        if metric=='adjusted':
            return w@h.D.to_numpy()-2*(w@h['shift'].to_numpy())**2+w**2@h.V.to_numpy()
        return w@h[metric].to_numpy()
    point=measure(np.ones((1,len(h))))[0]
    r=dict(n=len(h),units=N,mean=point)
    if N>=2:
        loo=measure((1-np.eye(N))[:,ix])
        r.update(loo_min=loo.min(),loo_max=loo.max())
    if N>=5:
        w=np.random.default_rng(seed).multinomial(N,np.ones(N)/N,10000)[:,ix]
        q=measure(w)
        r.update(lo=np.quantile(q,.025),hi=np.quantile(q,.975))
    return r

def summary(obs,pred):
    result=[]
    for j,cut in enumerate([1,2,5]):
        base=obs[obs.minimum>=cut].copy()
        for col in ['U','J','SU']:base['null_'+col+'_gap']=base['null_'+col]-base[col]
        for scheme,group in [('family','family'),('component','block')]:
            def report(h,model,metrics):
                for term in metrics:
                    result.append(dict(minimum=cut,split=scheme,model=model,metric=term,**interval(h,term,group,381457+j)))
            report(base,'observed',['U','J','SU','shift']+(['D','adjusted'] if cut>1 else []))
            report(base,'pooled',['null_U_gap','null_J_gap','null_SU_gap'])
            if pred.empty:continue
            for model in ['P','E']:
                p=pred[(pred.split==scheme)&(pred.model==model)]
                if not len(p):continue
                h=base.merge(p,on='family',validate='one_to_one')
                assert len(h)==len(base)
                metrics=['I_nll','S_nll','mse']
                h['I_minus_S']=h.I_nll-h.S_nll
                metrics+=['I_minus_S']
                for a in ['I','S']:
                    for col in ['U','J','SU']:
                        h[a+'_'+col+'_gap']=h[a+'_'+col]-h[col]
                        metrics.append(a+'_'+col+'_gap')
                report(h,model,metrics)
    return pd.DataFrame(result)

def exchange(obs):
    rng=np.random.default_rng(271434)
    tests=[]
    for cut in [2,5]:
        h=obs[obs.minimum>=cut]
        if not len(h):continue
        n,m,k=[v.to_numpy()[None,:] for v in (h.n,h.m,h.x+h.y)]
        x=rng.hypergeometric(k,n+m-k,n,size=(50000,len(h)))
        p=x/n;q=(k-x)/m
        z=(2*((p-q)**2-p*(1-p)/(n-1)-q*(1-q)/(m-1))).mean(1)
        tests.append(dict(minimum=cut,n=len(h),observed=h.D.mean(),null_mean=z.mean(),null_low=np.quantile(z,.025),
                          null_high=np.quantile(z,.975),tail=(1+(z>=h.D.mean()-1e-12).sum())/(1+len(z))))
    return pd.DataFrame(tests)

def main():
    assert sha(D/'PLAN.md')==(D/'PLAN.sha256').read_text().lower().strip()
    with np.load(D/'data/paired.npz',allow_pickle=False) as data:
        a,b,family,X=[data[k] for k in ['a','b','family','X']]
        assert a.shape==b.shape==(len(family),2) and len(X)==len(a)
        assert str(data['labels'][0]).upper()=='HSC'
    obs=raw(family,a,b)
    pred=[];params=[]
    for scheme,ids in [('family',family),('component',obs.block.to_numpy())]:
        p,r=predict(X,a,b,family,ids,scheme)
        pred.append(p);params.append(r)
    pred=pd.concat(pred)
    s=summary(obs,pred)
    e=exchange(obs)
    for name,frame in [('observations',obs),('predictions',pred),('fits',pd.concat(params)),('summary',s),('exchange',e)]:
        frame.to_csv(D/(name+'.csv'),index=False)
    print(e.to_string(index=False))
    print(s.query("split=='family' and metric in ['D','adjusted','S_SU_gap','S_J_gap','SU','shift']").round(4).to_string(index=False))
if __name__=='__main__':main()
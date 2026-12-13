"""Mean calibration and scoring, using only a stratum's training rows."""
import numpy as np
from scipy.special import gammaln
from scipy.optimize import minimize_scalar
LAM=[10.,1.,.1]
SHRINK=[1.,.50,.25,.05]
def proportions(a,b):
    return a/a.sum(1,keepdims=True),b/b.sum(1,keepdims=True)

def event(a,b):
    l=a==a.max(axis=-1,keepdims=True)
    r=b==b.max(axis=-1,keepdims=True)
    both=(l&r).sum(-1)
    ties=(l.sum(-1)>1)|(r.sum(-1)>1)
    return ((both==1)&~ties).astype(float),ties.astype(float),both/(l.sum(-1)*r.sum(-1))

def depth(n,m):
    d=min(n,m)
    return ('1+1' if max(n,m)==1 else '1+many') if d==1 else ('2' if d==2 else '3-4' if d<5 else '5+')

def prior(a,b):
    y=event(a,b)[0]
    rate=(y.sum()+.5)/(len(y)+1)
    ns=np.sort(np.stack((a.sum(1),b.sum(1)),axis=1),axis=1)
    groups={};sizes={}
    for v,(n,m) in zip(y,ns):
        groups.setdefault(depth(n,m),[]).append(v)
        sizes.setdefault(f'{n}_{m}',[]).append(v)
    group_rates={g:(sum(t)+10*rate)/(len(t)+10) for g,t in groups.items()}
    size_rates={k:(sum(t)+10*group_rates[depth(*map(int,k.split('_')))])/(len(t)+10) for k,t in sizes.items()}
    return dict(rate=rate,group=group_rates,size=size_rates)

def direct(pr,n,m):
    return pr['size'].get(f'{min(n,m)}_{max(n,m)}',pr['group'].get(depth(n,m),pr['rate']))

def simplex(x):
    u=-np.sort(-x,axis=1)
    t=(u.cumsum(1)-1)/np.arange(1,u.shape[1]+1)
    p=np.maximum(x-t.max(axis=1,keepdims=True),1e-6)
    return p/p.sum(1,keepdims=True)

def encode(X,a,b):
    y1,y2=proportions(a,b)
    y=(y1+y2)/2
    n,K=y.shape
    pop=(y.sum(0)+.5)/(n+K*.5)
    v=np.var(X,axis=0,dtype=float)
    j=np.argsort(-v,kind='stable')[:2000]
    j=j[v[j]>1e-12]
    x=X[:,j].astype(float)
    center=x.mean(0)
    x-=center
    # Eigenvectors of the centered Gram matrix give the exact right singular subspace.
    e,u=np.linalg.eigh(x@x.T)
    k=np.flatnonzero(e>max(e[-1]*1e-12,1e-12))[::-1][:32]
    assert len(k)
    scale=np.sqrt(e[k].mean()/n)
    basis=(x.T@u[:,k])/(np.sqrt(e[k])*scale)
    z=x@basis
    mu=y.mean(0)
    B=np.stack([np.linalg.solve(z.T@z+n*lam*np.eye(len(k)),z.T@(y-mu)) for lam in LAM])
    return dict(j=j,center=center,basis=basis,coef=B,intercept=mu,pop=pop)

def predict(model,X):
    z=(X[:,model['j']].astype(float)-model['center'])@model['basis']
    return np.stack([simplex(z@b+model['intercept']) for b in model['coef']])

def nll(a,b,p,alpha):
    def logmom(x):
        return gammaln(alpha)-gammaln(alpha+x.sum(1))+(gammaln(alpha*p+x)-gammaln(alpha*p)).sum(1)
    def constant(x):
        return gammaln(x.sum(1)+1)-gammaln(x+1).sum(1)
    c=constant(a)+constant(b)
    return -c-logmom(a)-logmom(b),-c-logmom(a+b)

def estimate(a,b,p):
    assert (p>0).all() and np.allclose(p.sum(1),1,rtol=1e-10)
    result=minimize_scalar(lambda log:nll(a,b,p,np.exp(log))[0].mean(),bounds=np.log([.005,1e5]),method='bounded',options={'xatol':1e-6})
    assert result.success and np.isfinite(result.fun)
    return float(np.exp(result.x)),float(result.fun)
def fit(X,a,b,fold):
    n,K=a.shape
    p0=np.zeros((n,K))
    raw=np.zeros((len(LAM),n,K))
    visited=np.zeros(n,dtype=int)
    for val in sorted(set(fold)):
        tr=fold!=val
        net=encode(X[tr],a[tr],b[tr])
        p0[~tr]=net['pop']
        raw[:,~tr]=predict(net,X[~tr])
        visited[~tr]+=1
    assert (visited==1).all()
    q1,q2=proportions(a,b)
    def evaluate(p,j,w):
        alpha,loss=estimate(a,b,p)
        return dict(lam=LAM[j] if j>=0 else 0,shrink=w,alpha=alpha,inner_nll=loss,
                    inner_mse=float((((q1-p)**2+(q2-p)**2).sum(1)/2).mean()),index=j)
    P=evaluate(p0,-1,1.)
    choices=[P]+[evaluate((1-w)*raw[j]+w*p0,j,w) for w in SHRINK[1:] for j in range(len(LAM))]
    unshrunk=[evaluate(raw[j],j,0.) for j in range(len(LAM))]
    E=min(choices,key=lambda r:r['inner_nll'])
    U=min(unshrunk,key=lambda r:r['inner_mse'])
    selections=dict(P=P,E=E,U=U)
    model=encode(X,a,b)
    for key,r in selections.items():
        for k in ['alpha','shrink','index']:model[key+'_'+k]=r[k]
    return model,choices+unshrunk,selections,p0,raw

def forecast(model,X):
    raw=predict(model,X)
    p=np.broadcast_to(model['pop'],raw[0].shape)
    out={}
    for key in ['P','E','U']:
        idx=int(model[key+'_index'])
        w=float(model[key+'_shrink'])
        out[key]=(p.copy() if idx==-1 else raw[idx]*(1-w)+w*p,float(model[key+'_alpha']))
    return out

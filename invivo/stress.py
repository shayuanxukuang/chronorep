"""Post hoc rank and overlap sensitivities. See SENSITIVITY.md."""
from analysis import *
from scipy.optimize import brentq

def margins(h,B=20000):
    # Conditional law proportional to the product of C(n,x) C(m,k-x).
    # An exponential tilt centers the sum for stability and cancels on conditioning.
    h=h.sort_values('n',ascending=False)
    k=(h.x+h.y).to_numpy()
    total=int(h.x.sum())
    def lc(n,x):return gammaln(n+1)-gammaln(x+1)-gammaln(n-x+1)
    X=[];L=[]
    for n,m,c in zip(h.n,h.m,k):
        x=np.arange(max(0,c-m),min(n,c)+1)
        X.append(x);L.append(lc(n,x)+lc(m,c-x))
    def norm(v):return np.exp(v-logsumexp(v))
    def diff(t):return sum(x@norm(l+t*x) for x,l in zip(X,L))-total
    tilt=brentq(diff,-20,20)
    pr=[norm(l+tilt*x) for x,l in zip(X,L)]
    suffix=[np.array([1.])]
    for p in pr[::-1]:suffix.insert(0,np.convolve(p,suffix[0]))
    target=total-sum(int(x[0]) for x in X)
    assert suffix[0][target]>1e-8
    remain=np.full(B,target,int)
    rng=np.random.default_rng(342342)
    sim=[]
    for i,p in enumerate(pr):
        f=suffix[i+1]
        ids=np.arange(len(p))
        left=remain.copy()
        x=np.empty(B,int)
        for r in np.unique(left):
            ok=(ids<=r)&(ids>r-len(f));v=ids[ok]
            prob=p[ok]*f[r-v]
            np.testing.assert_allclose(prob.sum(),suffix[i][r],atol=1e-14)
            pick=(left==r)
            x[pick]=rng.choice(v,size=pick.sum(),p=prob/prob.sum())
        remain-=x
        sim.append(x+X[i][0])
    x=np.column_stack(sim)
    assert np.all(x.sum(1)==total) and not remain.any()
    n=h.n.to_numpy();m=h.m.to_numpy()
    y=k-x
    assert np.all((x>=0)&(x<=n)&(y>=0)&(y<=m))
    F=x/n;G=y/m
    distance=(2*((F-G)**2-F*(1-F)/(n-1)-G*(1-G)/(m-1))).mean(1)
    U,J=marks(x,n,y,m)
    discord=(U&~J).sum(1)
    out=[]
    for name,raw,s in [('D',h.D.mean(),distance),('discordant',h.U.sum()-h.J.sum(),discord)]:
        out.append(dict(metric=name,n=len(h),e2_total=total,draws=B,raw=raw,odds=np.exp(tilt),mean=np.mean(s),lo=np.quantile(s,.025),hi=np.quantile(s,.975),tail=(1+np.sum(s>=raw-1e-12))/(B+1)))
    return out

def sensitivities():
    obs=pd.read_csv(D/'observations.csv')
    tags=pd.read_csv(D/'data/overlap.csv',dtype=str).set_index("family").loc[obs.family,'components'].tolist()
    v=[set(tag.split('|')) for tag in tags]
    z=np.load(D/'data/paired.npz')
    assert np.array_equal(obs.family,z['family'])
    X,a,b=z['X'],z['a'],z['b']
    purged=[]
    for i,q in enumerate(v):
        tr=np.flatnonzero([not(q&r) for r in v])
        assert i not in tr and len(tr)>=6 and not any(q&v[j] for j in tr)
        model,*_=ridge.fit(X[tr],a[tr],b[tr],split(z['family'][tr]))
        p,alpha=ridge.forecast(model,X[i:i+1])['E']
        row=obs.iloc[i]
        probabilities=exact(int(row.n),int(row.m),2,p[0,0],alpha)
        purged.append(dict(family=row.family,n_train=len(tr),train_ids="|".join(z['family'][tr]),p_HSC=p[0,0],alpha=alpha,
                           purged_SU=probabilities['S_SU'],purged_J=probabilities['S_J']))
    purged=pd.DataFrame(purged)
    purged.to_csv(D/'purged.csv',index=False)
    base=pd.read_csv(D/'predictions.csv').query("model=='E' and split=='family'")
    g=obs.merge(base,on='family',validate='one_to_one').merge(purged,on='family',validate='one_to_one')
    assert np.array_equal(g.family,obs.family)
    g['tags']=v
    out=[]
    for cut in [1,2,5]:
        for label,filt in [('all',np.ones(len(g),bool)),('single',np.array([len(q)==1 for q in v]))]+[
            ('omit_'+t,np.array([t not in q for q in v])) for t in sorted(set.union(*v))]:
            w=g[(g.minimum>=cut)&filt]
            u=w[w.U==1]
            out.append(dict(cut=cut,rule=label,n=len(w),D=w.D.mean() if cut>=2 else np.nan,
                            resolved=len(u),discordant=int((1-u.SU).sum()),agreement=u.SU.mean(),
                            S_SU=u.S_SU.mean(),gap=(u.S_SU-u.SU).mean(),purged_gap=(u.purged_SU-u.SU).mean(),
                            pooled_gap=(u.null_SU-u.SU).mean(),J_gap=(w.S_J-w.J).mean()))
    out=pd.DataFrame(out)
    out.to_csv(D/'sensitivity.csv',index=False)
    print(out.query("cut==5").round(4).to_string(index=False))
    rows=[]
    for cut in [2,5]:
        for row in margins(obs[obs.minimum>=cut]):rows.append(dict(minimum=cut,**row))
    m=pd.DataFrame(rows)
    m.to_csv(D/'margins.csv',index=False)
    print(m.round(6).to_string(index=False))
if __name__=='__main__':sensitivities()
"""Fit hurdle models, integrating the predictive distribution without future totals."""
import ctypes as ct
import os, json, hashlib, platform, subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
import pandas as pd
import scipy, sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

HOME=Path(__file__).resolve().parent
SRC=HOME/"inputs"

def fit_q(x,y,t):
    labels=np.unique(y)
    if len(labels)==1:
        return np.ones((len(t),1)),labels
    z=StandardScaler().fit(x)
    fit=LogisticRegression(C=.1, max_iter=500, tol=1.e-8).fit(z.transform(x), y)
    assert fit.n_iter_.max()<500
    return fit.predict_proba(z.transform(t)),fit.classes_

def integrate(model, counts, ptr, mass, seed):
    p=np.ascontiguousarray(model["p"],np.float64)
    alpha=float(model["alpha"])
    cdf=np.ascontiguousarray(mass.cumsum(1),np.float64)
    cdf[:,np.nonzero(np.diff(ptr))[0][-1]:]=1.
    assert p.min()>0 and alpha>0 and np.allclose(p.sum(1),1)
    assert np.allclose(mass.sum(1),1) and np.all(mass[:,np.diff(ptr)==0]==0.)
    assert ptr[-1]==len(counts) and (counts>0).all()
    result=np.zeros((len(p),2))
    fn(len(p),p.shape[1],len(counts),seed,alpha,p,cdf,counts,ptr,result)
    return result

def train_one(task):
    study,origin,k,t,early,y_tr,ix=task
    code=f"{study}_{origin}_{k}"
    old=dict(np.load(SRC/f"mean_{code}_{t}.npz"))
    pca=dict(np.load(SRC/f"pcs_{code}.npz"))
    tr,te=pca["train"],pca["test"]
    assert np.array_equal(te,old["test"]) and len(set(tr)&set(te))==0
    assert np.array_equal(y_tr.id,tr) and np.array_equal(ix,te)
    X=np.column_stack([np.log(early.n_early),early.complexity,early.E2F,early.Ribosome])
    x=np.column_stack([X[tr],pca["z"]])
    v=np.column_stack([X[te],pca["zt"]])
    n=y_tr[["n1","n2"]].to_numpy()
    ok=n.min(1)>0
    assert ok.any() and (~ok).any()
    counts=n[ok]
    mi=counts.min(1)
    d=np.select([counts.max(1)==1,mi==1,mi==2,mi<5],[0,1,2,3],4)
    ptr=np.array([0,*np.bincount(d,minlength=5).cumsum()],dtype=np.uint32)
    pairs=np.ascontiguousarray(counts[np.argsort(d)],np.uint32)
    levels=np.array([counts[d==i].mean(0) if i in d else np.zeros(2) for i in range(5)])
    output=pd.DataFrame(dict(study=study,origin=origin,fold=k,id=te,occasion=t))
    output["Abundance"]=early.n_early.to_numpy()[te]
    output["Prior"]=(y_tr.J.sum()+.5)/(len(y_tr)+1)
    for breadth,name,base in [(1,"SizeHurdle","SizeLogit"),(x.shape[1],"Marginal","Direct")]:
        a,b=x[:,:breadth],v[:,:breadth]
        output[base]=fit_q(a,y_tr.J.to_numpy(),b)[0][:,-1]
        rate=fit_q(a,ok.astype(int),b)[0][:,1]
        q,groups=fit_q(a[ok],d,b)
        mass=np.zeros((len(b),5))
        mass[:,groups]=q
        h=int(hashlib.sha256(f"{code}_{t}_{name}".encode()).hexdigest()[:16],16)
        blocks=integrate(old,pairs,ptr,mass,h)*rate[:,None]
        output[name]=blocks.mean(1)
        if name=="Marginal":
            output["Recovery"]=rate
            output["Half1"],output["Half2"]=blocks.T
            means=rate[:,None]*(mass@levels)+(1-rate[:,None])*n[~ok].mean(0)
            output["mu1"],output["mu2"]=means.T
            for j in range(5):
                output[f"q{j}"]=mass[:,j]
    return output

def main():
    global fn
    expected=(HOME/"PLAN.sha256").read_text().strip()
    assert hashlib.sha256((HOME/"PLAN.md").read_bytes()).hexdigest()==expected
    for item,digest in json.loads((SRC/"sha256.json").read_text()).items():
        assert hashlib.sha256((SRC/item).read_bytes()).hexdigest()==digest,item
    lib=HOME/("marginal.dll" if os.name=="nt" else "marginal.so")
    subprocess.run(["rustc","--edition","2021","-O","--crate-type=cdylib",str(HOME/"marginal.rs"),"-o",str(lib)],check=True,cwd=HOME)
    fn=ct.CDLL(str(lib)).integrate
    f=np.ctypeslib.ndpointer(dtype=np.float64,flags="C_CONTIGUOUS")
    ui=np.ctypeslib.ndpointer(dtype=np.uint32,flags="C_CONTIGUOUS")
    fn.argtypes=[ct.c_size_t,ct.c_size_t,ct.c_size_t,ct.c_uint64,ct.c_double,f,f,ui,ui,f]
    fn.restype=None
    early=pd.read_csv(SRC/"early.csv",dtype={"origin":str})
    truth=pd.read_csv(SRC/"outcomes.csv",dtype={"origin":str})
    tasks=[]
    for (study,occasion,origin),g in truth.groupby(["study","occasion","origin"]):
        metadata=early[early.study==study]
        assert np.array_equal(metadata.id,np.arange(len(metadata)))
        for k in range(5):
            tasks.append((study,origin,k,occasion,metadata,g[g.fold!=k].copy(),g[g.fold==k].id.to_numpy()))
    with ThreadPoolExecutor(max_workers=4) as pool:
        outs=[]
        for i,x in enumerate(pool.map(train_one,tasks)):
            outs.append(x)
            if (i+1)%5==0: print(i+1,len(tasks),x.study.iloc[0],x.occasion.iloc[0],flush=True)
    out=pd.concat(outs,ignore_index=True)
    df=truth.merge(out,on=["study","occasion","origin","fold","id"],validate="one_to_one")
    assert len(df)==len(truth)==1756+2643*2+14085*3 and not df.isna().any().any()
    assert (df.Marginal<=df.Recovery).all() and df.query("not paired").J.sum()==0
    df.to_csv(HOME/"predictions.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    metadata=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
                  sklearn=sklearn.__version__,pandas=pd.__version__,rust=subprocess.check_output(["rustc","-V"],text=True).strip(),
                  plan_sha256=expected,rows=len(df),jobs=len(tasks))
    (HOME/"fitting.json").write_text(json.dumps(metadata,indent=2))
if __name__=="__main__":
    main()


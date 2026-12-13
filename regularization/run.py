"""Re-run a subset of the archived trials with an extra conditional predictor."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sys, subprocess, tempfile, json, os, argparse
H=Path(__file__).resolve().parent
T=H.parent/"theory"
sys.path.insert(0,str(T))
from simulate import settings, engine, sha, TRIALS
import validate
import pandas as pd
import numpy as np
from scipy.stats import t
from scipy.special import roots_jacobi, softmax

def compile_engine(folder):
    # Reuse the unmodified RNG, simulator, alpha estimation, MLE and test loss.
    src=(T/"sim.rs").read_text(encoding="utf8")
    assert src.count("let h = weight(tr, a);")==1
    src=src.replace("let h = weight(tr, a);", """let h = weight(tr, a);
            let post = beta_mean(tr, a);
            let beta = test.iter().map(|r| loss_delta(r, a, post)).sum::<f64>() / test.len() as f64;""")
    src=src.replace("delta,all_singletons","delta,post,beta,all_singletons").replace("{delta},{}","{delta},{post},{beta},{}")
    path=folder/"paired.rs"
    path.write_text(src+"\n"+(H/"posterior.rs").read_text(encoding="utf8"),encoding="utf8")
    binary=folder/("paired.exe" if os.name=="nt" else "paired")
    subprocess.run(["rustc","--edition=2021","-O",str(path),"-o",str(binary)],cwd=folder,check=True)
    return binary

def selected(s):
    return s[0]!="grid" or (s[1]==1 and s[2] in (.5,.9))

def validate_quad(raw):
    checks=[]
    for idx,setting in enumerate(settings()):
        if not selected(setting):continue
        p,a,b=[np.stack(x) for x in zip(*validate.pairs(idx,setting))]
        for saved in raw.query("setting==@idx and trial==0").itertuples():
            i,s=validate.masses(a,b,p,saved.alpha_fit)
            m=saved.m
            # Degree m+1 after multiplication by w. The weight is Beta(2,2).
            x,q=roots_jacobi((m+3)//2,1,1)
            weights=(x+1)/2
            lp=np.array([validate.mixture(i[:m],s[:m],w).sum() for w in weights])
            mean=softmax(lp+np.log(q))@weights
            delta=(validate.mixture(i[128:],s[128:],.5)-validate.mixture(i[128:],s[128:],mean)).mean()
            checks.append(dict(setting=idx,m=m,weight_error=abs(saved.post-mean),loss_error=abs(saved.beta-delta)))
    check=pd.DataFrame(checks)
    assert len(check)==50 and check[["weight_error","loss_error"]].max().max()<1e-8
    return check

def summary(data):
    rows=[]
    for key,d in data.groupby(["setting","m"]):
        assert len(d)==TRIALS
        for subset,g in [("all",d),("mle_at_one",d[d.w_fit>=1-1e-6])]:
            if g.empty:continue
            r=dict(setting=key[0],m=key[1],subset=subset,trials=len(g),mean_w=g.post.mean())
            for name,metric in [("mle_half",g.delta),("beta_half",g.beta),("beta_mle",g.beta-g.delta)]:
                mean=metric.mean()
                hw=t.ppf(.975,len(g)-1)*metric.sem() if len(g)>1 else np.nan
                r.update({name:mean,name+"_lo":mean-hw,name+"_hi":mean+hw})
            rows.append(r)
    return pd.DataFrame(rows)

def run(folder):
    folder.mkdir(exist_ok=True,parents=True)
    jobs=[(i,s) for i,s in enumerate(settings()) if selected(s)]
    with tempfile.TemporaryDirectory() as tmp:
        binary=compile_engine(Path(tmp))
        with ThreadPoolExecutor(max_workers=6) as ex:
            meta,raw=zip(*ex.map(lambda job:engine(binary,job),jobs))
    z=pd.concat(raw,ignore_index=True)
    orig=pd.read_parquet(T/"results/trials.parquet")
    g=z.merge(orig,on=["setting","m","trial"],validate="one_to_one",suffixes=("","_orig"))
    assert len(g)==len(z)==60000 and z.post.between(0,1,inclusive="neither").all()
    err={col:float((g[col]-g[col+"_orig"]).abs().max()) for col in ("delta","alpha_fit","w_fit")}
    assert err["delta"]<1e-7 and err["w_fit"]<1e-5 and err["alpha_fit"]<.1
    check=validate_quad(z)
    scores=pd.DataFrame(meta).merge(summary(z),on="setting")
    check.to_csv(folder/"checks.csv",index=False)
    scores.to_csv(folder/"scores.csv",index=False)
    z.to_parquet(folder/"trials.parquet",index=False)
    d=dict(rows=len(z),max_replay_error=err,quadrature_max_error=check[["weight_error","loss_error"]].max().to_dict(),
           inputs={p.name:sha(p) for p in (H/"PLAN.md",H/"posterior.rs",T/"sim.rs",T/"simulate.py",T/"results/trials.parquet")})
    (folder/"audit.json").write_text(json.dumps(d,indent=2)+"\n",encoding="utf8")
    print(d)
    print(scores.query("m==16")[["design","w","depth","subset","trials","mle_half","beta_half","beta_mle"]].to_string(index=False))

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=H/"results")
    run(parser.parse_args().out)
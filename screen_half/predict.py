"""Replay the shared hurdle and change only the conditional dependence law."""
import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PRE = HERE.parent / 'precapture'
INPUT = PRE / 'inputs'
BLOCK = 4096
KEYS = ['study','id','family','origin','fold','occasion']
JOBS = ['study','origin','fold','occasion']


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return pd.read_csv(p, dtype={'origin':str}, float_precision='round_trip')


def load_data():
    for name, digest in json.loads((INPUT/'sha256.json').read_text()).items():
        assert sha(INPUT/name)==digest, name
    df=read(PRE/'predictions.csv.gz')
    truth=read(INPUT/'outcomes.csv')
    pd.testing.assert_frame_equal(df[truth.columns], truth, atol=1e-13, rtol=1e-13)
    assert len(df)==49297 and not df.duplicated(KEYS).any()
    assert (df.groupby(['study','family']).fold.nunique()==1).all()
    assert np.array_equal(df.paired, (df.n1>0)&(df.n2>0))
    assert not df.loc[~df.paired,'J'].any()
    return df


def design(df):
    for (st,task,src),g in df.groupby(['study','occasion','origin']):
        for k in range(5):
            key=f'{st}_{src}_{k}_{task}'
            test = g.loc[g.fold==k, KEYS+['Recovery','q0','q1','q2','q3','q4']]
            train = g.loc[g.fold!=k,['id','n1','n2']]
            with np.load(INPUT/f'pcs_{st}_{src}_{k}.npz') as z:
                assert np.array_equal(z['train'], train.id) and np.array_equal(z['test'],test.id)
                assert not np.intersect1d(z['train'],z['test']).size
            counts=train[['n1','n2']].to_numpy()
            counts=counts[counts.min(axis=1)>0]
            mi=counts.min(axis=1)
            d=np.select([counts.max(axis=1)==1,mi==1,mi==2,mi<5],[0,1,2,3],4)
            yield key, test, counts, d


def compile_kernel():
    tmp=HERE/'tmp'
    tmp.mkdir(exist_ok=True)
    lib=tmp/('urn.dll' if os.name=='nt' else 'urn.so')
    subprocess.run(['rustc','--edition','2021','-O','--crate-type=cdylib',
                    str(HERE/'urn.rs'),'-o',str(lib)],cwd=tmp,check=True)
    fn=ct.CDLL(str(lib)).integrate
    f=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    ui=np.ctypeslib.ndpointer(dtype=np.uint32,flags='C_CONTIGUOUS')
    fn.argtypes=[ct.c_size_t,ct.c_size_t,ct.c_size_t,ct.c_uint64,ct.c_double,ct.c_size_t,f,f,ui,ui,ui]
    fn.restype=None
    return fn


def predict(job, fn, order, block=BLOCK, seed_tag='Marginal'):
    key, test, counts, d = job
    perm = order[key]
    assert np.array_equal(np.sort(perm),np.arange(len(d)))
    assert np.array_equal(d[perm],np.sort(d))
    pairs=np.ascontiguousarray(counts[perm],np.uint32)
    ptr=np.array([0,*np.bincount(d,minlength=5).cumsum()],dtype=np.uint32)
    with np.load(INPUT/f'mean_{key}.npz') as z:
        assert np.array_equal(z['test'],test.id)
        p=np.ascontiguousarray(z['p'],np.float64)
        a=z['alpha'].item()
    q=test[[f'q{j}' for j in range(5)]].to_numpy()
    assert p.ndim==2 and len(p)==len(test) and a>0 and np.isfinite(a)
    assert p.min()>0 and np.allclose(p.sum(axis=1),1)
    assert (q>=0).all() and np.allclose(q.sum(axis=1),1)
    assert (q[:,np.diff(ptr)==0]==0.).all() and (pairs>0).all()
    cdf=np.ascontiguousarray(q.cumsum(axis=1),np.float64)
    cdf[:,np.nonzero(np.diff(ptr))[0][-1]:]=1.
    assert np.all(np.diff(cdf,axis=1)>=-1e-12)
    seed=int(hashlib.sha256(f'{key}_{seed_tag}'.encode()).hexdigest()[:16],16)
    draws=np.zeros((len(test),2,2),np.uint32)
    fn(len(p),p.shape[1],len(pairs),seed,a,block,p,cdf,pairs,ptr,draws)
    out=test[KEYS].copy()
    for i,label in enumerate(('Shared','Independent')):
        for j in (0,1):
            out[f'{label}Hits{j+1}']=draws[:,j,i]
    blocks=draws*test.Recovery.to_numpy()[:,None,None]/block
    out['Independent']=blocks[:,:,1].mean(axis=1)
    out['Block1'],out['Block2']=blocks.mean(axis=2).T
    out['MarginalHalf']=out[['Block1','Block2']].mean(axis=1)
    return out


def main():
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('--order',action='store_true',help='reconstruct groupwise training row order under NumPy 1.26.4')
    arg.add_argument('--workers',default=6,type=int)
    args=arg.parse_args()
    df=load_data()
    jobs=list(design(df))
    assert len(jobs)==65
    # NumPy argsort orders equal values differently across versions. Archive
    # the original permutation within each training depth group explicitly.
    if args.order:
        assert np.__version__=='1.26.4'
        perm={k:np.argsort(d).astype(np.int32) for k,_,_,d in jobs}
        np.savez_compressed(HERE/'order.npz',**perm)
    with np.load(HERE/'order.npz') as data:
        order=dict(data)
    assert len(order)==len(jobs)
    fn=compile_kernel()
    parts=[]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for j,tmp in enumerate(pool.map(lambda a:predict(a,fn,order),jobs)):
            orig=df.loc[tmp.index]
            for r in (1,2):
                np.testing.assert_allclose(tmp[f'SharedHits{r}']*orig.Recovery/BLOCK,
                                           orig[f'Half{r}'],rtol=0,atol=1e-14)
            np.testing.assert_allclose((orig.Marginal+tmp.Independent)/2,tmp.MarginalHalf,
                                       rtol=0,atol=1e-14)
            assert tmp.MarginalHalf.between(0,orig.Recovery).all()
            parts.append(tmp)
            if (j+1)%5==0: print('Replayed',j+1,'of',len(jobs),flush=True)
    result=pd.concat(parts).sort_index()
    pd.testing.assert_frame_equal(result[KEYS],df[KEYS])
    result.to_csv(HERE/'predictions.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    metadata=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,
                  rust=subprocess.check_output(['rustc','-V'],text=True).strip(),
                  block=BLOCK,jobs=len(jobs),rows=len(result),order_numpy='1.26.4',
                  files={str(p.relative_to(HERE.parent).as_posix()):sha(p) for p in
                         (HERE/'PLAN.md', HERE/'order.npz', HERE/'urn.rs', HERE/'predict.py',
                          INPUT/'sha256.json',PRE/'predictions.csv.gz',HERE/'predictions.csv.gz')})
    (HERE/'run.json').write_text(json.dumps(metadata,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    main()

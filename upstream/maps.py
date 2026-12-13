"""Official map calls on pooled family nodes, with untouched package implementations."""
import os,sys,tempfile,warnings,random,io,contextlib
from pathlib import Path
for k in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:
    os.environ[k]='1'
os.environ['MPLBACKEND']='Agg'
from extract import U,ROOT,sha
import numpy as np
import pandas as pd
import scipy.sparse as sp

OFF=ROOT/'runs/ted_chronopool_upgrade_20261005/comparators/official_sources'
VENDOR=Path(os.environ.get('CHRONO_VENDOR',U/'vendor'))
DEPS=Path(os.environ.get('CHRONO_DEPS',Path(tempfile.gettempdir())/'chrono_upstream_20261213_deps'))
sys.path[:0]=[str(OFF/'cospar_0.5.0'),str(VENDOR/'lineageot020'),str(DEPS)]
SEED=20261213

def setup():
    global ad,cs,lot,_tmap_core
    import anndata as ad
    import cospar as cs
    from cospar.tmap import _tmap_core
    import lineageot as lot
    # On Win64, NumPy 1.x randint(2**32) requests a signed int32.
    # Only simulation.Cell's bookkeeping seed needs an explicit int64.
    import types
    class LocalNumpy:
        random=types.SimpleNamespace(randint=lambda n: np.random.randint(n,dtype=np.int64))
        def __getattr__(self,k):
            return getattr(np,k)
    lot.simulation.np=LocalNumpy()
    cs.settings.verbosity=0
    assert cs.__version__=='0.5.0'

def maps(x,z,t1,t2):
    np.random.seed(SEED)
    n=len(x)
    assert z.shape==(2*n,x.shape[1])
    names=[str(i) for i in range(n*3)]
    g=np.vstack((x,z))
    ind=np.tile(np.eye(n),(2,1))
    xc=sp.csr_matrix(np.vstack((np.eye(n),ind)))
    a=ad.AnnData(g.copy())
    a.obs['time']=np.repeat([t1,t2],[n,2*n])
    b=ad.AnnData(z.copy())
    b.obsm['X_clone']=ind
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        tree=lot.fit_tree(b,t2,method="non-nested clones")
        coupling=lot.fit_lineage_coupling(a,t1,t2,tree,epsilon=0.05,normalize_cost=True)
        assert list(coupling.obs_names)==names[:n] and list(coupling.var_names)==names[n:]
        tr=np.asarray(coupling.X)
        info={'ot_error':float(max(abs(tr.sum(1)-1/n).max(),abs(tr.sum(0)-1/(2*n)).max()))}
        info['ot_warn']=list(set(str(w.message)[:170] for w in caught if issubclass(w.category, (RuntimeWarning, UserWarning))))
    assert tr.shape==(n,2*n)
    np.random.seed(SEED)
    random.seed(SEED)
    code=_tmap_core.infer_Tmap_from_multitime_clones_private.__code__
    def profile(frame,event,arg):
        if event=='return' and frame.f_code is code:
            info['co_iter']=int(frame.f_locals.get('j',-1))+1
            info['co_corr']=float(frame.f_locals.get('corr_X',np.nan))
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings(record=True) as caught:
        cs.settings.data_path=tmp
        cs.settings.figure_path=tmp
        h=cs.pp.initialize_adata_object(adata=ad.AnnData(g.copy()),cell_names=names,
            time_info=['early']*n+['late']*(2*n),X_clone=xc,X_pca=g,X_emb=g[:,:2],
            data_des='upstream')
        h.uns['time_ordering']=np.array(['early','late'])
        old=sys.getprofile()
        try:
            sys.setprofile(profile)
            res=cs.tmap.infer_Tmap_from_multitime_clones(h,
                clonal_time_points=['early','late'],later_time_point=None,smooth_array=[5,5,5],
                CoSpar_KNN=10,sparsity_threshold=.1,intraclone_threshold=.05,normalization_mode=1,
                extend_Tmap_space=True,save_subset=True,use_full_Smatrix=True,
                trunca_threshold=[.001,.01],compute_new=True,max_iter_N=5,epsilon_converge=.05)
        finally:
            sys.setprofile(old)
        r=res.obs_names[np.asarray(res.uns['Tmap_cell_id_t1'],int)].get_indexer(names[:n])
        c=res.obs_names[np.asarray(res.uns['Tmap_cell_id_t2'],int)].get_indexer(names[n:])
        assert min(r)>=0 and min(c)>=0
        co=sp.csr_matrix(res.uns['transition_map'])[r][:,c].toarray()
        info['co_warn']=list(set(str(w.message)[:170] for w in caught if issubclass(w.category,(RuntimeWarning,UserWarning))))
    for k,graph in [('co',co),('ot',tr)]:
        assert np.isfinite(graph).all() and graph.min()>=0
        empty=graph.sum(1)==0
        info[k+'_fallback']=int(empty.sum())
        graph[empty]=1
        graph/=graph.sum(1,keepdims=True)
    return co,tr,info

if __name__=='__main__':
    import time
    setup()
    rng=np.random.default_rng(9)
    for n in [21,100,442]:
        start=time.perf_counter()
        c,o,info=maps(rng.normal(size=(n,10)),rng.normal(size=(n*2,10)),2,4)
        print(info, n, time.perf_counter()-start,flush=True)

"""CoSpar on actual LARRY training cells, followed by the same early-family extension."""
import maps
from forecast import model,cohort,ARMS,Path,os,json,pd,np,cdist,plan,sha,U,R2,DATA
from extract import h5py,get,norm,ROOT
import contextlib,io,sys,tempfile,random,warnings,time
import scipy.sparse as sp

FOLDER=Path(os.environ.get("CHRONO_CACHE",U/'cell_fits'))
FP=ROOT/'data/processed/ted_chrono_audit_20261002/larry/cells.h5ad'

def load_cells():
    m,a,b,labels,X,genes=cohort.load('LARRY')
    assert sha(FP)==json.loads((U/'inputs/LARRY.json').read_text())['inputs'][next(k for k in json.loads((U/'inputs/LARRY.json').read_text())['inputs'] if k.endswith('cells.h5ad'))]
    with h5py.File(FP) as f:
        ob=f['obs']
        d=pd.DataFrame({k:get(ob[k]) for k in ['clone_group','well_label','time_value','state_label']})
        families=m.drop_duplicates('family').set_index('family')
        early_idx=np.flatnonzero((d.time_value==2)&d.clone_group.isin(m.family))
        fam=pd.Index(families.index).get_indexer(d.clone_group.iloc[early_idx])
        assert np.array_equal(np.bincount(fam),families.n_early.to_numpy())
        link=pd.MultiIndex.from_arrays([m.family,m.day]).get_indexer(pd.MultiIndex.from_arrays([d.clone_group,d.time_value]))
        late_idx=np.flatnonzero(link>=0)
        ids=link[late_idx]
        terminal=pd.Index(labels).get_indexer(d.state_label.iloc[late_idx])
        assert min(terminal)>=0
        well=d.well_label.iloc[late_idx].to_numpy()
        assert set(well)=={'1','2'}
        cnt=np.zeros((2*len(m),len(labels)),int)
        np.add.at(cnt,(ids+len(m)*(well=='2'),terminal),1)
        assert np.array_equal(cnt,np.vstack((a,b)))
        gn=[str(k).upper().strip() for k in get(f['var/gene_symbol'])]
        cols=pd.Index(gn).get_indexer(genes)
        assert min(cols)>=0
        y=f['X']
        ctor={'csr_matrix':sp.csr_matrix,'csc_matrix':sp.csc_matrix}[y.attrs['encoding-type']]
        x=ctor((y['data'][:], y['indices'][:],y['indptr'][:]),shape=(len(d),len(gn)))[np.r_[early_idx,late_idx]][:,cols]
    z=norm(x)
    ne=len(fam)
    avg=sp.csr_matrix((1/families.n_early.to_numpy()[fam],(fam,np.arange(ne))),shape=(len(families),ne))@z[:ne]
    err=abs(avg.toarray()-X[families.xid]).max()
    print('cells',len(fam),len(ids),'early_mean_max_error',err,flush=True)
    assert err<1e-5
    return m,a,b,X,z[:ne],z[ne:],families.index.to_numpy()[fam],ids,terminal,err

if __name__=='__main__' and '--check' in sys.argv:
    load_cells()
    sys.exit()

def train_map(g,link,n,m,info):
    """Rows are early cells, columns are late cells, all in training families."""
    cs,ad=maps.cs,maps.ad
    np.random.seed(maps.SEED)
    random.seed(maps.SEED)
    names=[str(i) for i in range(len(link))]
    xc=sp.csr_matrix((np.ones(len(link)),(np.arange(len(link)),link)),shape=(len(link),m))
    code=maps._tmap_core.infer_Tmap_from_multitime_clones_private.__code__
    def profile(frame,event,arg):
        if event=='return' and frame.f_code is code:
            info['iterations']=int(frame.f_locals.get('j',-1))+1
            info['correlation']=float(frame.f_locals.get('corr_X',np.nan))
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings(record=True) as caught:
        cs.settings.data_path=tmp
        cs.settings.figure_path=tmp
        h=cs.pp.initialize_adata_object(adata=ad.AnnData(g.copy()),cell_names=names,
            time_info=['early']*n+['late']*(len(link)-n),X_clone=xc,X_pca=g,X_emb=g[:,:2],data_des='larry_cells')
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
        info['warnings']=sorted(set(str(w.message)[:170] for w in caught if issubclass(w.category,(RuntimeWarning,UserWarning))))
    assert np.isfinite(co).all() and co.min()>=0
    empty=co.sum(1)==0
    info['empty_rows']=int(empty.sum())
    co[empty]=1
    co/=co.sum(axis=1,keepdims=True)
    return co

def fit(cells,tr,te):
    m,a,b,X,early,late,efam,ids,terminal,err=cells
    assert not set(m.family.iloc[tr])&set(m.family.iloc[te]) and m.day.iloc[tr].nunique()==1
    x=X[m.xid.iloc[tr]]
    pca=model.encode(x,a[tr],b[tr])
    j=pca['j']
    def project(x):
        return (x.astype(float)-pca['center'])@pca['basis']
    z=project(x[:,j])
    v=project(X[m.xid.iloc[te].to_numpy()[:,None],j])
    e=pd.Index(m.family.iloc[tr]).get_indexer(efam)
    l=pd.Index(tr).get_indexer(ids)
    i,jj=np.flatnonzero(e>=0),np.flatnonzero(l>=0)
    assert np.array_equal(np.bincount(e[i]),m.n_early.iloc[tr])
    assert np.array_equal(np.bincount(l[jj]),m.n1.iloc[tr]+m.n2.iloc[tr])
    g=project(sp.vstack((early[i][:,j],late[jj][:,j])).toarray())
    info={'training_families':len(tr),'queries':len(te),'early_cells':len(i),'late_cells':len(jj)}
    co=train_map(g,np.r_[e[i],l[jj]],len(i),len(tr),info)
    frac=co@np.eye(a.shape[1])[terminal[jj]]
    aggregate=sp.csr_matrix((1/np.bincount(e[i])[e[i]],(e[i],np.arange(len(i)))),shape=(len(tr),len(i)))@frac
    closest=np.argsort(cdist(v,z),axis=1,kind='stable')
    pred=np.stack([aggregate[closest[:,:k]].mean(1) for k in ARMS['CoSpar']])
    assert pred.min()>=0 and np.max(abs(pred.sum(2)-1))<1e-8
    return dict(p=pred,pop=pca['pop'],train=tr,query=te,info=json.dumps(info))

def select(cells,jobs):
    m,a,b=cells[:3]
    rows,selection=[],[]
    for name,q in jobs.items():
        tr,te=np.array(q['train']),np.array(q['test'])
        fold=m.fold.iloc[tr].to_numpy()
        grid=ARMS['CoSpar']
        oof=np.zeros((len(grid),len(tr),a.shape[1]))
        pop=np.empty_like(oof[0])
        for k,h in q['inner'].items():
            ix=fold==int(k)
            with np.load(FOLDER/(h+'.npz')) as f:
                loc=pd.Index(f['query']).get_indexer(tr[ix])
                assert min(loc)>=0 and np.array_equal(f['train'],tr[~ix])
                oof[:,ix]=f['p'][:,loc]
                pop[ix]=f['pop']
        cand=[]
        for w in model.SHRINK:
            for i,param in enumerate(grid[:1] if w==1 else grid):
                p=(1-w)*oof[i]+w*pop
                alpha,nll=model.estimate(a[tr],b[tr],p)
                cand.append(dict(job=name,param=param,idx=i,shrink=w,alpha=alpha,inner_nll=nll))
        best=min(cand,key=lambda z:z['inner_nll'])
        for z in cand:
            selection.append(dict(**z,selected=z is best))
        with np.load(FOLDER/(q['outer']+'.npz')) as f:
            loc=pd.Index(f['query']).get_indexer(te)
            assert min(loc)>=0 and np.array_equal(f['train'],tr)
            p=(1-best['shrink'])*f['p'][best['idx'],loc]+best['shrink']*f['pop']
        for r,v in zip(te,p):
            t=m.iloc[r]
            rows.append(dict(job=name,study='LARRY',mode='cv',origin=t.source,family=t.family,row=r,
                day=int(t.day),fold=int(t.fold),arm='Cell-CoSpar',alpha=best['alpha'],p=json.dumps(v.tolist())))
    d=pd.DataFrame(rows)
    assert len(d)==len(m) and d.row.nunique()==503 and d.family.nunique()==371
    d.to_csv(U/'cell_predictions.csv',index=False)
    pd.DataFrame(selection).to_csv(U/'cell_selection.csv',index=False)

def main():
    FOLDER.mkdir(exist_ok=True)
    jobs,nodes=plan()
    jobs={k:q for k,q in jobs.items() if q['study']=='LARRY' and q['mode']=='cv'}
    assert len(jobs)==30
    todo=list(dict.fromkeys(k for q in jobs.values() for k in [q['outer'],*q['inner'].values()]))
    cells=load_cells()
    print(len(todo),'distinct training sets',flush=True)
    maps.setup()
    start=time.monotonic()
    diag=[]
    for i,k in enumerate(todo):
        f=FOLDER/(k+'.npz')
        study,tr,te=nodes[k]
        assert study=='LARRY'
        if not f.exists():
            np.savez_compressed(f,**fit(cells,tr,te))
        with np.load(f) as h:
            diag.append(dict(node=k,**json.loads(str(h['info']))))
        if i%5==0:
            print(i,k,round(time.monotonic()-start,1),flush=True)
    pd.DataFrame(diag).to_csv(U/'cell_diagnostics.csv',index=False)
    select(cells,jobs)
    audit={'tasks':len(jobs),'maps':len(todo),'early_cells':len(cells[6]),'late_cells':len(cells[7]),
           'early_max_error':cells[-1],'sha256':{k:sha(U/k) for k in ['cell_cospar.py','cell_predictions.csv','cell_selection.csv','cell_diagnostics.csv','maps.py','inputs/LARRY.json']}}
    (U/'cell_audit.json').write_text(json.dumps(audit,indent=2))
    print(audit)

if __name__=='__main__':
    main()

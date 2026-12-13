"""Recover per-well RNA means for training graph nodes and check exact sister counts."""
import os, sys, hashlib, json
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, csc_matrix

U = Path(__file__).resolve().parent
ROOT = Path(os.getenv('CHRONO_ROOT', 'G:/insect/MitoFormer'))
R2 = ROOT / 'runs/chrono_rep_bib_round2_20261212'
DATA = U/'inputs'
STUDIES = ['CellTag','LARRY','STRACK']

def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def get(x):
    if isinstance(x,h5py.Group):
        cats=get(x['categories'])
        return np.r_[cats, np.array([''],object)][x['codes'][:]]
    return x.asstr()[:] if x.dtype.kind in 'OS' else x[:]

def norm(mat):
    x=mat.astype('float64')
    depth=x.sum(axis=1).A1
    assert min(depth)>0
    x=x.multiply((1e4/depth)[:,None]).tocsr()
    x.data=np.log1p(x.data)
    return x

def create(s):
    path = R2/'inputs'/s.lower()
    sources=[path/i for i in ('meta.csv','early.npz','target.npz')]
    m=pd.read_csv(sources[0])
    with np.load(sources[1]) as z:
        genes=z['genes']
        assert np.array_equal(z['family'][m.xid], m.family)
    with np.load(sources[2]) as z:
        a,b,labels=z['a'],z['b'],z['labels']
    n=len(m)
    out=np.zeros((2*n,len(genes)),dtype=np.float32)
    counts=np.zeros((2*n,len(labels)),dtype=int)

    def add(mat, row, state):
        ix=pd.Index(labels).get_indexer(state)
        assert (ix>=0).all() and (row>=0).all()
        np.add.at(counts, (row,ix),1)
        total=np.r_[m.n1,m.n2]
        h=csr_matrix((1/total[row],(row,np.arange(len(row)))),shape=(2*n,len(row)))
        out[:] += (h@norm(mat)).toarray().astype(np.float32)
    if s=='CellTag':
        tab=ROOT/'runs/chrono_rep_20261003/lsk/data/CELL_MAPPING.parquet'
        sources.append(tab)
        d=pd.read_parquet(tab)
        d=d[(d.assay=='rna') & d.family_id.isin(m.family) & (d.physical_branch!='early') & d.raw_matched]
        for fp,g in d.groupby('local_file'):
            sources.append(Path(fp))
            with h5py.File(fp) as f:
                y=f['matrix']
                cols=pd.Index(get(y['features/id'])).get_indexer(genes)
                assert (cols>=0).all()
                ids=g.raw_row.to_numpy(int)
                assert np.array_equal(get(y['barcodes'])[ids],g.barcode)
                x=csr_matrix((y['data'][:], y['indices'][:], y['indptr'][:]),shape=tuple(y['shape'][:][::-1]))[ids][:,cols]
                rr=pd.Index(m.family).get_indexer(g.family_id)+(g.physical_branch=='sister_2').to_numpy()*n
                add(x,rr,g.cell_type2)
    else:
        fp=ROOT/'data/processed/ted_chrono_audit_20261002'/s.lower()/'cells.h5ad'
        sources.append(fp)
        with h5py.File(fp) as f:
            ob=f['obs']
            d=pd.DataFrame({k:get(ob[k]) for k in ['clone_group','well_label','time_value','condition','state_label']})
            if s=='STRACK':
                sources.append(path/'FAMILY_MAP.csv')
                keys=pd.read_csv(sources[-1]).set_index('family')
                fam=keys.loc[m.family,'clone_id'].to_numpy()
                ctx=m.source.str.split('_').str[-1].to_numpy()
                key=d.condition
                well='well2'
            else:
                fam=m.family
                ctx=m.day
                well='2'
                key=d.time_value
            ix=pd.MultiIndex.from_arrays([fam,ctx]).get_indexer(pd.MultiIndex.from_arrays([d.clone_group,key]))
            keep=np.flatnonzero((ix>=0) & (d.time_value> (7 if s=='STRACK' else 2)) & (d.time_value<=14))
            rr=ix[keep]+(d.well_label.to_numpy()[keep]==well)*n
            gn=get(f['var/gene_symbol'])
            if s=='LARRY':
                gn=[str(s).upper().strip() for s in gn]
            cols=pd.Index(gn).get_indexer(genes)
            assert (cols>=0).all()
            y=f['X']
            ctor={'csr_matrix':csr_matrix,'csc_matrix':csc_matrix}[y.attrs['encoding-type']]
            x=ctor((y['data'][:], y['indices'][:],y['indptr'][:]),shape=(len(d),len(gn)))[keep][:,cols]
            add(x,rr,d.state_label.to_numpy()[keep])
    assert np.array_equal(counts,np.vstack((a,b))) and np.min(out.sum(axis=1))>0
    assert np.isfinite(out).all()
    target=DATA/f'{s}.npy'
    np.save(target,out)
    log={'study':s,'rows':n,'cell_count':int(counts.sum()),'inputs':{str(p):sha(p) for p in sources},'hash':sha(target)}
    target.with_suffix('.json').write_text(json.dumps(log,indent=2))
    print(s,counts.sum(),sha(target),flush=True)

if __name__=='__main__':
    DATA.mkdir(exist_ok=True)
    for s in sys.argv[1:] or STUDIES:
        create(s)

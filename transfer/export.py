"""One-time export from the cohort's archived LARRY atlas. Normal replay uses the compact inputs."""
from pathlib import Path
import hashlib,sys,os,json
import h5py,numpy as np,pandas as pd
from scipy import sparse
D=Path(__file__).resolve().parent
L=D.parent/'biology/data/larry'
I=D/'inputs'; I.mkdir(exist_ok=True)
G=D.parent/'invivo/data'
H=Path(sys.argv[1])
expected='0acdb9af821ea2d7db3d89b049e04985fafbb3994a9caa80ef3b8d9d4fabd0e8'
def sha(f):
    h=hashlib.sha256()
    with open(f,'rb') as fd:
        for block in iter(lambda:fd.read(2**21),b''):h.update(block)
    return h.hexdigest()
audit='CSF1R CSF3R ELANE MPO LYZ2 S100A8 S100A9 PRTN3 CTSG CD14'.split()
reporters='GFP EGFP LARRY CELLTAG BARCODE TD-TOMATO TDTOMATO MSCARLET T-SAPPHIRE'.split()
def unambiguous(names):
    s=pd.Series(names).str.upper()
    return set(s[~s.duplicated(keep=False)])
with h5py.File(H,'r') as z:
    c=np.load(L/'cells.npz',allow_pickle=False)
    genes=np.char.upper(z['var/gene_symbol'].asstr()[:].astype(str))
    assert np.array_equal(np.sort(genes),c['genes'].astype(str))
    # T2 and Sample3 per-GSM matrices have the same full gene universe.
    key=unambiguous(genes)&unambiguous((G/'T1_genes.txt').read_text().splitlines())&unambiguous((I/'sample3_genes.txt').read_text().splitlines())
    assert set(audit)<=key
    wanted=[g in key and g not in reporters+audit and not g.startswith(('MT-','RPL','RPS')) for g in genes]
    obs=z['obs']
    def cat(n):
        b=obs[n]; book=np.r_[b['categories'].asstr()[:],np.array([''])]
        return book[b['codes'][:]]
    meta=pd.read_csv(L/'meta.csv')
    family=cat('clone_id'); label=cat('state_label'); day=obs['time_value'][:].astype(int)
    keep=obs['usable'][:]&np.isin(day,[4,6])&(label!='')&(family!='')
    ids=np.flatnonzero(keep)
    table=pd.DataFrame(dict(row=ids,family=family[keep],day=day[keep],label=label[keep],well=cat('well_label')[keep]))
    table['training']=~table.family.isin(meta.family)
    table['nm']=table.label.isin(['Neutrophil','Monocyte'])
    # Verify that labels of source prediction families replicate archived well counts.
    y=np.load(L/'target.npz',allow_pickle=False)
    for well,name in [('1','a'),('2','b')]:
        archived=table[table.well==well].groupby(['family','day','label']).size().unstack(fill_value=0)
        mat=archived.reindex(index=pd.MultiIndex.from_frame(meta[['family','day']]),columns=y['labels'],fill_value=0)
        assert np.array_equal(mat.to_numpy(),y[name]),(name,(mat.to_numpy()!=y[name]).sum())
    print(table.groupby(['training','day','nm']).size(),flush=True)
    x=z['X']; ind=x['indptr'][:]; n,p=x.attrs['shape']
    parts=[]
    assert len(ind)==p+1
    for start in range(0,p,1000):
        stop=min(start+1000,p)
        sl=slice(ind[start],ind[stop])
        r=x['data'][sl]
        assert (r>=0).all()
        M=sparse.csc_matrix(((r>0).astype(np.int8),x['indices'][sl],ind[start:stop+1]-ind[start]),shape=(n,stop-start))
        M.eliminate_zeros(); M.sum_duplicates(); assert M.max()==1
        parts.append(M[keep])
    M=sparse.hstack(parts,format='csr')
    assert M.shape==(len(table),len(genes))
    tr=table.training.to_numpy(); nm=table.nm.to_numpy()
    count=lambda b:M[tr&b].sum(0).A1
    counts=pd.DataFrame(dict(gene=genes,eligible=wanted,NM=count(nm),other=count(~nm)))
    f=counts.NM/sum(tr&nm); g=counts.other/sum(tr&~nm)
    h=(counts.NM+counts.other)/sum(tr)
    counts['z']=(f-g)/np.sqrt((h*(1-h)).replace(0,np.nan))
    ok=counts[ counts.eligible & counts.z.notna() ]
    cols=np.r_[ok.nlargest(100,'z').index,ok.nsmallest(100,'z').index]
    assert (counts.z[cols[:100]]>0).all() and (counts.z[cols[100:]]<0).all()
    assert sha(H)==expected
    table.to_csv(I/'larry_late.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    counts.to_csv(I/'detected.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    sparse.save_npz(I/'larry_training_and_test.npz',M[:,cols])
    (I/'features.txt').write_text('\n'.join(genes[cols])+'\n')
    (I/'audit.txt').write_text('\n'.join(audit)+'\n')
    (I/'larry.json').write_text(json.dumps(dict(source='ted_chrono_audit_20261002/larry/cells.h5ad',
        sha256=expected,all_genes=len(genes),common=len(key),eligible=int(sum(wanted)),variable=len(ok),
        excluded_families=int(meta.family.nunique()),cells=len(ids),fitting=int(tr.sum())),indent=2))
    print(genes[cols[:6]],genes[cols[-6:]],flush=True)


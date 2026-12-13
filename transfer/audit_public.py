"""Optional independent comparison to the four original public LARRY files.

The default pass uses three small files. --expression also checks 2.07 GB
of compressed Matrix Market input against the archived detection panel.
"""
from pathlib import Path
import gzip,hashlib,argparse
import numpy as np,pandas as pd
from scipy.io import mmread
from scipy import sparse
I=Path(__file__).resolve().parent/'inputs'
SHA={'metadata.txt.gz':'c88e02cc512205e7033e28bf512f5d0dd43b98ba547fdd4a196b4bd9b62d7c07',
     'clone_matrix.mtx.gz':'26258702f8ccb7c98884d4f91bdcd1d6f552d7f2dd5125358efe7ade2fdcc50d',
     'gene_names.txt.gz':'5672e137bcac196851b8dc44311b40fe61c428d6fd726dfae320b3fe5ddfffcd',
     'normed_counts.mtx.gz':'afb42ce438e271aec07819a02d46cfc1e6157c0527f18f45911c7386c3c8b45e'}
def main(path,expression):
    def checked(s):
        f=path/('stateFate_inVitro_'+s)
        with open(f,'rb') as h:assert hashlib.file_digest(h,'sha256').hexdigest()==SHA[s]
        return f
    m=pd.read_csv(checked('metadata.txt.gz'),sep='\t')
    with gzip.open(checked('clone_matrix.mtx.gz'),'rb') as h:c=mmread(h).tocsr()
    with gzip.open(checked('gene_names.txt.gz'),'rt') as h:genes=[s.upper() for s in h.read().splitlines()]
    assert c.shape==(len(m),5864) and np.max(np.diff(c.indptr))==1
    m.loc[c.nonzero()[0],'clone']=c.nonzero()[1]+1
    within=m.groupby('clone')['Starting population'].transform('nunique').eq(1)
    selected=m[within&m['Time point'].isin([4,6])]
    src=pd.read_csv(I/'larry_late.csv.gz')
    np.testing.assert_array_equal(selected.index,src.row)
    np.testing.assert_array_equal(selected['Cell type annotation'],src.label)
    np.testing.assert_array_equal(selected.Well,src.well)
    np.testing.assert_array_equal(selected['Time point'],src.day)
    np.testing.assert_array_equal(selected.clone,src.family.str[-6:].astype(int))
    detected=pd.read_csv(I/'detected.csv.gz',keep_default_na=False)
    assert genes==detected.gene.tolist()
    print('Source rows, labels, wells, days, families, genes:',len(src),len(genes),flush=True)
    if not expression:return
    f=checked('normed_counts.mtx.gz')
    row=np.full(len(m),-1,int);row[src.row]=np.arange(len(src))
    tr=src.training.to_numpy();nm=src.nm.to_numpy()
    idx=pd.Index(genes).get_indexer((I/'features.txt').read_text().splitlines())
    col=np.full(len(genes),-1,int);col[idx]=np.arange(len(idx))
    x=np.zeros((len(src),len(idx)),np.int8)
    train=np.zeros((2,len(genes)),int)
    entries=0
    stream=pd.read_csv(f,sep=r'\s+',skiprows=3,header=None,names=['i','j','v'],chunksize=1000000,
                    dtype={'i':'int32','j':'int32','v':'float32'})
    for d in stream:
        entries+=len(d)
        assert (d.v>=0).all()
        i=row[d.i.to_numpy()-1]
        keep=(i>=0)&(d.v.to_numpy()>0)
        i=i[keep];j=d.j.to_numpy()[keep]-1
        select=col[j]>=0
        x[i[select],col[j[select]]]=1
        for r in (0,1):
            train[r]+=np.bincount(j[tr[i]&(nm[i]==r)],minlength=len(genes))
    assert entries==176867560
    np.testing.assert_array_equal(train[0],detected.other)
    np.testing.assert_array_equal(train[1],detected.NM)
    np.testing.assert_array_equal(x,sparse.load_npz(I/'larry_training_and_test.npz').toarray())
    print('All detection frequencies and panel entries reproduced.')
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('path',type=Path)
    parser.add_argument('--expression',action='store_true')
    args=parser.parse_args()
    main(args.path,args.expression)


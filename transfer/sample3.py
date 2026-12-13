"""Extract the fixed Sample3 specificity panel from public UMI tables using exact keys."""
from pathlib import Path
import csv,ast,gzip,hashlib,json
import pandas as pd,numpy as np
from concurrent.futures import ThreadPoolExecutor
D=Path(__file__).resolve().parent; I=D/'inputs'; tmp=D/'tmp'
def sha(file):return hashlib.sha256(file.read_bytes()).hexdigest()
def read(key):
    f,=list(I.glob('GSE*Sample3_'+key+'.*gz'))
    return gzip.open(f,'rt').read().splitlines()
df=pd.DataFrame({'sample':read('samp_id_flat'),'cell':read('cell_bcs_flat')})
assert len(df)==4845 and not df.duplicated().any()
rows=list(csv.reader(read('projected_to_referenceclusters')))
assert ast.literal_eval(rows[0][1])==df['sample'].tolist()
d=np.asarray(ast.literal_eval(rows[1][1]),float); assert np.isfinite(d).all() and np.array_equal(d,d.astype(int))
df['cluster']=d.astype(int);df['hsc_reference']=df.cluster.isin([9,10,15,19])
genes=(I/'sample3_genes.txt').read_text().splitlines()
assert genes==(D.parent/'invivo/data/T2_genes.txt').read_text().splitlines()
cols=(I/'features.txt').read_text().splitlines()+(I/'audit.txt').read_text().splitlines()
ix=pd.Index(genes).str.upper().get_indexer(cols); assert min(ix)>=0
def parse(k):
    sample,table=k
    target,=list(tmp.glob('GSM*_'+sample+'.counts.tsv.gz'))
    block=np.zeros((len(table),len(ix)),bool)
    row_index=pd.Index(table.cell)
    seen=set();position=np.full(len(table),-1)
    with gzip.open(target,'rb') as h:
        assert h.readline().decode().rstrip().split('\t')[1:]==genes
        for j,row in enumerate(h):
            bc,line=row.split(b'\t',1);bc=bc.decode()
            assert bc not in seen
            seen.add(bc)
            if bc not in row_index:continue
            m=row_index.get_loc(bc)
            counts=np.fromstring(line.rstrip(),dtype=np.int32,sep='\t')
            assert counts.size==len(genes) and counts.min()>=0
            block[m]=counts[ix]>0;position[m]=j
    assert position.min()>=0
    name=target.name;gsm=name.split('_')[0]
    return table.index,block,position,dict(filename=name,url='https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM3940nnn/'+gsm+'/suppl/'+name,
                  raw=len(seen),selected=len(table),sample=sample,sha256=sha(target),bytes=target.stat().st_size)
if __name__=='__main__':
    x=np.empty((len(df),len(cols)),bool);src=[];df['source_row']=-1
    with ThreadPoolExecutor(max_workers=3) as pool:
        for idx,b,p,rec in pool.map(parse,df.groupby('sample')):
            x[idx]=b;df.loc[idx,'source_row']=p;src.append(rec)
    assert df.source_row.min()>=0
    pd.DataFrame(src).to_csv(I/'sample3_sources.csv',index=False)
    df.to_csv(I/'sample3.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    np.savez_compressed(I/'sample3.npz',detection=x,genes=np.asarray(cols))
    print(x.shape,df.hsc_reference.sum(),len(src))


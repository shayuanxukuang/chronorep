"""Binary recording rule for terminal cells. No target labels tune any choice."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import json
import pandas as pd
import numpy as np
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
D=Path(__file__).resolve().parent; I=D/'inputs'; G=D.parent/'invivo/data'
L=D.parent/'biology/data/larry'
def slim_target():
    """Store a compact deterministic projection to permit replay without complete late matrices."""
    genes=pd.Index((G/'T2_genes.txt').read_text().splitlines()).str.upper()
    assert np.array_equal(genes,pd.Index((I/'sample3_genes.txt').read_text().splitlines()).str.upper())
    cols=(I/'features.txt').read_text().splitlines()+(I/'audit.txt').read_text().splitlines()
    ix=genes.get_indexer(cols); assert min(ix)>=0
    z=sparse.load_npz(G/'T2_raw.npz')
    t=pd.read_csv(G/'T2_mapping.csv.gz')
    assert np.array_equal(t.index0,np.arange(z.shape[0])) and np.array_equal(z.sum(1).A1,t.umi)
    np.savez_compressed(I/'sample4.npz',detection=z[:,ix].toarray()>0,
        row=t.row.to_numpy(),sample=t['sample'].to_numpy(str),cell=t.cell.to_numpy(str),
        recipient=t.recipient.to_numpy(str),group=t.group.to_numpy(str),genes=np.asarray(cols))

def fit():
    q=pd.read_csv(I/'detected.csv.gz',keep_default_na=False,na_values={'z':['']},float_precision='round_trip')
    cells=pd.read_csv(I/'larry_late.csv.gz')
    late=sparse.load_npz(I/'larry_training_and_test.npz').astype(float)
    source=pd.read_csv(L/'meta.csv'); tr=cells.training.to_numpy(); hold=~tr
    assert np.array_equal(hold,cells.family.isin(source.family)) and not set(cells.family[tr])&set(cells.family[hold])
    assert np.array_equal(cells.nm,cells.label.isin(['Neutrophil','Monocyte']))
    y=cells.nm.to_numpy()
    p=q.NM/sum(y&tr);r=q.other/sum(~y&tr);f=(q.NM+q.other)/tr.sum()
    z=(p-r)/np.sqrt((f*(1-f)).replace(0,np.nan))
    np.testing.assert_allclose(z,q.z,equal_nan=True)
    ok=q[q.eligible & z.notna()]
    ix=np.r_[ok.nlargest(100,'z').index,ok.nsmallest(100,'z').index]
    names=(I/'features.txt').read_text().splitlines()
    assert q.gene.iloc[ix].tolist()==names and not set(names)&set((I/'audit.txt').read_text().splitlines())
    np.testing.assert_array_equal(late[tr&y].sum(0).A1,q.NM.iloc[ix])
    np.testing.assert_array_equal(late[tr&~y].sum(0).A1,q.other.iloc[ix])
    lr=LogisticRegression(C=.1,class_weight='balanced',solver='lbfgs',max_iter=1000,tol=1e-7)
    lr.fit(late[tr],y[tr])
    assert lr.n_iter_[0]<1000
    params=q.iloc[ix].copy()
    params['coefficient']=lr.coef_[0];params.to_csv(D/'annotator.csv',index=False)
    (D/'intercept.txt').write_text(str(lr.intercept_[0])+'\n')
    cells['score']=lr.predict_proba(late)[:,1];cells['positive']=cells.score>=.5
    rows=[]
    for day,g in cells[hold].groupby('day'):
        rows.append(dict(day=day,cells=len(g),families=g.family.nunique(),nm=int(g.nm.sum()),
                         auc=roc_auc_score(g.nm,g.score),sensitivity=g[g.nm].positive.mean(),
                         specificity=1-g[~g.nm].positive.mean(),nm_rate=g.positive.mean()))
    pd.DataFrame(rows).to_csv(D/'source_validation.csv',index=False)
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    h=cells[hold].groupby(['day','label']).positive.agg(['size','sum','mean'])
    h.to_csv(D/'source_validation_by_class.csv')
    return lr

def audit(j,lr):
    z=np.load(I/f'sample{j}.npz')
    cols=(I/'features.txt').read_text().splitlines()+(I/'audit.txt').read_text().splitlines()
    assert z['genes'].tolist()==cols
    if j==3:
        cells=pd.read_csv(I/'sample3.csv.gz')
        cells['group']=np.where(cells.hsc_reference,'HSC reference','other clusters')
    else:
        cells=pd.DataFrame({k:z[k] for k in ['row','sample','cell','group','recipient']})
    b=z['detection']
    assert len(b)==len(cells) and not cells.duplicated(['sample','cell']).any()
    cells['score']=lr.predict_proba(b[:,:200].astype(float))[:,1]
    cells['positive']=cells.score>=.5
    cells['audit_count']=b[:,200:].sum(1)
    cells['panel_count']=b[:,:200].sum(1)
    cells.to_csv(D/f'sample{j}_scores.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    def summary(t,group):
        m=t[t.audit_count!=1];pos=m.audit_count>=2
        auc=roc_auc_score(pos,m.score) if pos.nunique()==2 else np.nan
        return dict(sample=j,subset=group,cells=len(t),nm=int(t.positive.sum()),nm_rate=t.positive.mean(),
                    score_median=t.score.median(),ambiguous=t.score.between(.4,.6).mean(),
                    zero_markers=int((~pos).sum()),multiple_markers=int(pos.sum()),
                    positive_among_zero=m[~pos].positive.mean(),positive_among_multiple=m[pos].positive.mean(),
                    marker_auc=auc)
    rows=[summary(cells,'all')]+[summary(t,g) for g,t in cells.groupby('group')]
    if j==4:rows.extend([summary(t,' '.join(g)) for g,t in cells.groupby(['recipient','group'])])
    if j==3:cells.groupby(['cluster','hsc_reference']).positive.agg(['size','sum','mean']).to_csv(D/'sample3_clusters.csv')
    return rows
if __name__=='__main__':
    import sys
    if '--extract' in sys.argv:slim_target()
    model=fit();audit_table=pd.DataFrame(audit(3,model)+audit(4,model))
    audit_table.to_csv(D/'diagnostics.csv',index=False)
    print(audit_table.round(4).to_string(index=False))


"""Read public obs labels only; save aggregate tables, no cell, well, or clone identifiers."""
from obs_schema import HERE, URL, TAG, SIZE, HeaderReader, text
import h5py, pandas as pd, json
from hashlib import sha256
def field(group,key):
    fld=group[key]
    if isinstance(fld,h5py.Group):
        a=fld['codes'][()]
        if key in ['clone_exp_id','clone_id']:
            return pd.Series(a).where(a>=0)
        b=[text(v) for v in fld['categories'][()]]
        return pd.Series(pd.Categorical.from_codes(a,b)).astype('object')
    return pd.Series(fld[()])

def read():
    obj=HeaderReader()
    fields=['sample_day_as_int','condition','exp_id','clone_id','clone_exp_id']
    with h5py.File(obj,'r') as f:
        g=f['obs']
        data={name:field(g,name) for name in fields}
    df=pd.DataFrame(data)
    day='sample_day_as_int'
    print(df.groupby('exp_id').size().to_dict())
    result = dict(url=URL,size_bytes=SIZE,etag=TAG,metadata_bytes=obj.bytes,fields=fields,
                  rows=len(df),experiments=df.exp_id.nunique(),days=sorted(set(map(int,df[day]))),
                  known_condition_cells=int((df.condition!='unknown').sum()),unassigned_condition_cells=int((df.condition=='unknown').sum()),
                  clone_id_missing=int(df.clone_id.isna().sum()))
    for key in ('clone_id','clone_exp_id'):
        tmp=df.groupby(key).agg(n=('condition','size'),days=(day,'nunique'),exps=('exp_id','nunique'),conds=('condition','nunique'))
        result[key]=dict(groups=len(tmp),n_ge2_clones=int(sum(tmp.n>=2)),n_ge2_cells=int(tmp[tmp.n>=2].n.sum()),
               multi_day_clones=int(sum(tmp.days>=2)),multi_day_cells=int(tmp[tmp.days>=2].n.sum()),
               multiple_experiments=int(sum(tmp.exps>1)),multiple_conditions=int(sum(tmp.conds>1)),largest=int(tmp.n.max()))
    print(result)
    assert result['clone_id']['multiple_experiments']==result['clone_id']['multiple_conditions']==0
    valid=df[df.clone_id.notna()].copy()
    valid['days']=valid.groupby('clone_id')[day].transform('nunique')
    valid['cells']=valid.groupby('clone_id')[day].transform('size')
    def count(g):
        multi=g[g.days>=2]
        return dict(observed_days=g[day].nunique(),cells=len(g),clones=g.clone_id.nunique(),
                   clones_ge2=g[g.cells>=2].clone_id.nunique(),multi_day_clones=multi.clone_id.nunique(),multi_day_cells=len(multi))
    for cols,title in [(['condition'],'CONDITIONS'),(['exp_id','condition'],'EXP_CONDITION'),(['exp_id','condition',day],'EXP_CONDITION_DAY')]:
        rows=[]
        for k,g in valid.groupby(cols):
            if not isinstance(k,tuple):k=(k,)
            rows.append({**dict(zip(cols,k)),**count(g)})
        tab=pd.DataFrame(rows)
        if len(cols)==1:print(tab.to_string(index=False))
        h=tab[tab.condition!='unknown']
        result[title]=dict(non_unknown_combinations=len(h),combos_with_multi_day_clones=int((h.multi_day_clones>0).sum()))
        tab.to_csv(HERE/f'{title}.csv',index=False)
    result['script_sha256']=sha256((HERE/'coverage.py').read_bytes()).hexdigest()
    result['reader_sha256']=sha256((HERE/'obs_schema.py').read_bytes()).hexdigest()
    (HERE/'COVERAGE.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
if __name__=='__main__':read()


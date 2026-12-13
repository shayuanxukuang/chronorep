"""Check only cardinalities for anonymous labels. No exported per-donor or per-clone data."""
from obs_schema import HERE, URL, TAG, SIZE, HeaderReader
from coverage import field
import h5py, pandas as pd, json
def summary():
    src=HeaderReader()
    keys=['clone_id','vireo_donor','souporcell_donor']
    with h5py.File(src,'r') as f:
        df=pd.DataFrame({k:field(f['obs'],k) for k in keys})
    result=dict(url=URL,size=SIZE,etag=TAG,metadata_bytes=src.bytes,rows=len(df))
    for key in keys[1:]:
        levels=df.groupby('clone_id')[key].nunique()
        result[key]=dict(unique_nonmissing=df[key].nunique(),missing=int(df[key].isna().sum()),
                         clones_with_multiple_labels=int((levels>1).sum()),clones_without_labels=int((levels==0).sum()))
    print(result)
    (HERE/'DONOR_FIELD_CHECK.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
if __name__=='__main__':summary()


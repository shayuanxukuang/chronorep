"""Reconstruct public T1/T2 joint calls from the authors' prefiltered file."""
import gzip, hashlib, json, argparse
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
D=Path(__file__).resolve().parent
URL="https://dl.dropboxusercontent.com/s/h31y0fytmsj6zku/T1T2_LARRY_sorted_and_filtered_barcodes.fastq.gz"
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,'sha256').hexdigest()

def rebuild(f):
    assert f.stat().st_size==237999623
    cnt=Counter()
    pending=b''
    with gzip.open(f,'rb') as stream:
        while block:=stream.read(2**23):
            chunks=(pending+block).split(b'\n\n')
            pending=chunks.pop()
            cnt.update(chunks)
    if pending.strip():cnt.update([pending.strip()])
    total=sum(cnt.values())
    print('Records, distinct keys',total,len(cnt),flush=True)
    assert (total,len(cnt))==(33062765,3129186)
    kept=Counter()
    for x,n in cnt.items():
        if n>=10:
            header,tag=x.split(b'\n')
            lib,cell,umi=header[1:].split(b',')
            kept[lib.decode(),cell.decode(),tag.decode()]+=1
    assert sum(kept.values())==509880
    rec={'url':URL,'bytes':f.stat().st_size,'sha256':sha(f),'reads':total,'distinct':len(cnt),'retained':sum(kept.values())}
    del cnt
    print('After collapsing UMI counts',len(kept),flush=True)
    pd.DataFrame([(*k,n) for k,n in sorted(kept.items())],columns=['sample','cell','tag','umis']).to_csv(D/'support.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    rec['support_sha256']=sha(D/'support.csv.gz')
    (D/'input.json').write_text(json.dumps(rec,indent=2))

def call():
    s=json.loads((D/'input.json').read_text())
    assert s['support_sha256']==sha(D/'support.csv.gz')
    data=pd.read_csv(D/'support.csv.gz',keep_default_na=False)
    counts=data.groupby('tag').umis.sum().sort_index()
    reps=[];members=defaultdict(list)
    for tag in counts.index:
        for r in reps:
            if sum(i!=j for i,j in zip(r,tag))<=4:
                members[r].append(tag);break
        else:
            reps.append(tag);members[tag].append(tag)
    mapping={}
    for cluster in members.values():
        best=max(cluster,key=counts.__getitem__)
        mapping.update(dict.fromkeys(cluster,best))
    assert len(reps)==321,len(reps)
    data['group']=data.tag.map(mapping)
    # The authors apply the within-cell cutoff before pooling mapped variants.
    c=data[data.umis>=3].groupby(['sample','cell']).group.agg(lambda x:'_'.join(sorted(set(x))))
    samples=(D/'T1T2_samp_id_flat.txt').read_text().splitlines()
    cells=(D/'T1T2_cell_bcs_flat.txt').read_text().splitlines()
    df=pd.DataFrame(dict(row=range(len(samples)),sample=samples,cell=cells))
    assert len(df)==34435 and not df.duplicated(['sample','cell']).any()
    df=df.join(c,on=['sample','cell'])
    codes=sorted(df.group.dropna().unique())
    code={v:'T%03d'%(i+1) for i,v in enumerate(codes)}
    df['family']=df.group.map(code)
    df['part']=np.where(df['sample'].str.startswith('T1_'),'T1',df['sample'].str[:5].str[-2:])
    df['fraction']=np.where(df['sample'].str.upper().str.contains('HSC'),'HSC','Kit')
    valid=df[df.family.notna()]
    by=valid.groupby(['part','fraction']).size().unstack()
    print(by)
    nn=valid.groupby('part').family.nunique()
    f=valid.groupby('family').part.nunique()
    print('Codes',len(codes),'named cells',len(valid),'T1 and both',sum(f==3),nn.to_dict())
    assert len(codes)==485 and len(valid)==26252
    assert nn['T1']==414 and valid[valid.part!='T1'].family.nunique()==133
    assert by.loc['T1'].tolist()==[2812,4630] and by.loc['E2'].tolist()==[4868,3881] and by.loc['E3'].tolist()==[3950,6111]
    df[['row','family','sample','cell']].to_csv(D/'joint.csv',index=False)
    labels={k:i+1 for i,k in enumerate(sorted(set(mapping.values())))}
    pd.DataFrame([dict(family=v,components="|".join(str(labels[q]) for q in k.split('_'))) for k,v in code.items()]).to_csv(D/'components.csv',index=False)
    summary=dict(cell_rows=len(df),labelled=len(valid),families=len(codes),families_by_sample=nn.to_dict(),counts=by.to_dict(),triples=int(sum(f==3)),joint_sha256=sha(D/'joint.csv'))
    (D/'summary.json').write_text(json.dumps(summary,indent=2))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--filtered',type=Path)
    args=parser.parse_args()
    if args.filtered: rebuild(args.filtered)
    call()
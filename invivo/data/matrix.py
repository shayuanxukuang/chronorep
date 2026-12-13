"""Map GEO column identities to the jointly annotated cells. No fitting or scoring."""
from pathlib import Path
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
import numpy as np
import pandas as pd
from scipy import sparse

HERE = Path(__file__).resolve().parent
RAW = HERE.parent/"tmp"/"raw"
IDENTITY = HERE.parent/"identity"
TSV_URL = "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM3940nnn/"
REPORTERS = {"GFP","EGFP","LARRY","CELLTAG","BARCODE","TD-TOMATO","TDTOMATO","MSCARLET","T-SAPPHIRE"}


def sha(f):
    with open(f,"rb") as handle:
        return hashlib.file_digest(handle,"sha256").hexdigest()


def metadata():
    ref=pd.DataFrame({key:(IDENTITY/filename).read_text().splitlines() for key,filename in
                      [("sample","T1T2_samp_id_flat.txt"),("cell","T1T2_cell_bcs_flat.txt")]})
    ref["row"]=np.arange(len(ref))
    assert len(ref)==34435 and not ref.duplicated(["sample","cell"]).any()
    ref["stage"]=ref["sample"].str[:2]
    ref["recipient"]=ref["sample"].str.split("_").str[1]
    ref.loc[ref.stage=="T1","recipient"]="85"
    ref["group"]=np.where(ref["sample"].str.contains("HSC"),"HSC","Kit+")
    ref["index0"]=ref.groupby("stage").cumcount()
    return ref


def process(args):
    sample,subset=args
    file,=list(RAW.glob("GSM*_ARF2019_"+sample[3:]+".counts.tsv.gz"))
    rows=pd.Index(subset.cell)
    data=[None]*len(rows)
    all_barcodes=set()
    positions=np.full(len(rows),-1)
    with gzip.open(file,"rb") as h:
        head=h.readline().decode().rstrip().split("\t")
        assert head[0]=="barcode"
        genes=head[1:]
        assert len(genes)==len(set(genes))
        for k,row in enumerate(h):
            cell,line=row.split(b"\t",1)
            cell=cell.decode()
            assert cell not in all_barcodes
            all_barcodes.add(cell)
            if cell not in rows: continue
            i=rows.get_loc(cell)
            counts=np.fromstring(line.strip(),dtype=np.int32,sep="\t")
            assert counts.size==len(genes) and counts.min()>=0
            nonzero=np.flatnonzero(counts)
            assert len(nonzero)>0
            data[i]=(nonzero.astype(np.int32),counts[nonzero])
            positions[i]=k
    missing=rows[positions<0]
    assert not len(missing), (sample,len(missing),list(missing[:5]))
    ix,vals=zip(*data)
    matrix=sparse.csr_matrix((np.concatenate(vals),np.concatenate(ix),np.r_[0,np.cumsum(list(map(len,ix)))]),
                             shape=(len(rows),len(genes)))
    source=dict(sample=sample,file=file.name,url=TSV_URL+file.name.split("_")[0]+"/suppl/"+file.name,
                sha256=sha(file),bytes=file.stat().st_size,raw_cells=len(all_barcodes),
                joint_cells=len(rows),missing=len(missing),n_genes=len(genes),
                min_count=int(matrix.sum(axis=1).min()),max_count=int(matrix.sum(axis=1).max()))
    print(sample,source["raw_cells"],len(rows),source["n_genes"],flush=True)
    sub=subset.copy()
    sub["source_row"]=positions
    sub["GSM"]=file.name.split("_")[0]
    return sub,matrix,genes,source


def make(stage):
    meta=metadata().query("stage==@stage")
    with ThreadPoolExecutor(max_workers=3) as pool:
        results=list(pool.map(process,meta.groupby("sample",sort=False)))
    details,mats,lists,sources=zip(*results)
    genes=lists[0]
    assert all(g==genes for g in lists)
    df=pd.concat(details,ignore_index=True)
    order=df.index0.argsort().to_numpy()
    df=df.iloc[order].reset_index(drop=True)
    assert np.array_equal(df.row,meta.row)
    counts=sparse.vstack(mats).tocsr()[order]
    df["umi"]=counts.sum(axis=1).A1
    assert counts.shape==(len(meta),len(genes)) and df.umi.min()>0
    reporters=np.array([s.upper() in REPORTERS for s in genes])
    # Preserve the original gene order. Do not use barcode expression as features.
    expr=counts.astype(np.float64).multiply((~reporters)[None,:]).tocsr()
    expr.eliminate_zeros()
    totals=expr.sum(axis=1).A1
    assert totals.min()>0
    expr=expr.multiply((10000/totals)[:,None]).tocsr()
    expr.data=np.log1p(expr.data)
    expr=expr.astype(np.float32)
    df["used_umi"]=totals.astype(np.int64)
    df.to_csv(HERE/f"{stage}_mapping.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    (HERE/f"{stage}_genes.txt").write_text("\n".join(genes)+"\n",encoding="utf8")
    pd.DataFrame(sources).to_csv(HERE/f"{stage}_sources.csv",index=False)
    # Sparse matrices are per cell, in stage index0 order.
    sparse.save_npz(HERE/f"{stage}_raw.npz",counts)
    sparse.save_npz(HERE/f"{stage}.npz",expr)
    print(stage,expr.shape,expr.nnz,"reporters",list(np.array(genes)[reporters]),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["T1","T2","all"],default="all",nargs="?")
    stage=parser.parse_args().stage
    for name in ("T1","T2"):
        if stage in (name,"all"):
            make(name)


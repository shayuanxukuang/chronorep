"""Audit all named cell joins, duplicate metadata, raw matrices and family aggregation."""
import gzip
import json
import numpy as np
import pandas as pd
from scipy import sparse
from matrix import HERE, RAW, sha, IDENTITY, metadata


def geo_index(suffix):
    with gzip.open(RAW/f"GSE134242_ARF2019_Sample{suffix}.txt.gz","rt") as handle:
        return handle.read().splitlines()


def main():
    cells=metadata()
    rows=[]
    report={"exact_key":"sample + cell", "combined_rows":len(cells),
            "joint_duplicate_keys":int(cells.duplicated(["sample","cell"]).sum()),
            "cell_ids_reused_across_libraries":int((cells.groupby("cell").size()>1).sum())}
    for r in pd.read_csv(HERE/"geo_index.csv").itertuples():
        assert sha(RAW/r.file)==r.sha256
    titles=pd.read_csv(HERE/"geo_titles.csv").set_index("accession")
    for stage in ["T1","T2"]:
        df=pd.read_csv(HERE/f"{stage}_mapping.csv.gz")
        suffix="1" if stage=="T1" else "4"
        np.testing.assert_array_equal(geo_index(suffix+"_genes"),(HERE/f"{stage}_genes.txt").read_text().splitlines())
        if stage=="T1":
            assert set(df["sample"].str[3:])<=set(geo_index("1_samp_id"))
            report["Sample1_verified"]="library names and complete gene order"
        else:
            np.testing.assert_array_equal(geo_index("4_samp_id_flat"),df["sample"].str[3:])
            np.testing.assert_array_equal(geo_index("4_cell_bcs_flat"),df["cell"])
            report["Sample4_verified"]="all library names, all cell keys and complete gene order"
        sources=pd.read_csv(HERE/f"{stage}_sources.csv")
        library={}
        for r in sources.itertuples():
            file=RAW/r.file
            assert sha(file)==r.sha256
            gsm=r.file.split("_")[0]
            assert titles.loc[gsm,"supplementary_file"]==file.name
            with gzip.open(file,"rb") as handle:
                header=next(handle)
                barcode=pd.Index([s.split(b"\t",1)[0].decode() for s in handle])
            assert len(barcode)==r.raw_cells and barcode.is_unique
            sel=df[df["sample"]==r.sample]
            np.testing.assert_array_equal(barcode[sel.source_row],sel.cell)
            library[r.sample]=set(barcode)
        for sample,g in df.groupby("sample"):
            row={f"matches_{name}":len(set(g.cell)&ids) for name,ids in library.items()}
            assert row[f"matches_{sample}"]==len(g)
            assert sum(x==len(g) for x in row.values())==1
            rows.append(dict(stage=stage,sample=sample,joint_cells=len(g),**row))
        mat=sparse.load_npz(HERE/f"{stage}_raw.npz")
        norm=sparse.load_npz(HERE/f"{stage}.npz")
        assert mat.shape==norm.shape and len(df)==mat.shape[0]
        np.testing.assert_array_equal(mat.sum(1).A1,df.umi)
        assert (df.umi==df.used_umi).all()
        np.testing.assert_allclose(np.expm1(norm.astype(float)).sum(1).A1,10000,rtol=1e-6)
        report[stage]=dict(raw_cells=int(sources.raw_cells.sum()), matched_cells=len(df),
                           libraries=len(sources),features=mat.shape[1],nnz=mat.nnz,
                           positive_umi=bool(df.umi.min()>0), unique_join=True)
    pd.DataFrame(rows).to_csv(HERE/"library_identity.csv",index=False)
    record=HERE/"paired.npz"
    if record.exists():
        with np.load(record) as data:
            f=pd.read_csv(HERE/"families.csv")
            selected=f[f.included]
            np.testing.assert_array_equal(selected.family,data["family"])
            np.testing.assert_array_equal(selected.n_early,data["n_early"])
            t1=pd.read_csv(HERE/"T1.csv.gz")
            t2=pd.read_csv(HERE/"T2.csv.gz")
            assert (selected.family.to_list()==sorted(set(t1.family.dropna())&
                  set(t2.loc[t2.recipient=="E2","family"].dropna())&
                  set(t2.loc[t2.recipient=="E3","family"].dropna())))
            for name,key in [("E2","a"),("E3","b")]:
                current=t2[t2.recipient==name]
                direct=np.array([[sum((current.family==f)&(current.group==label)) for label in data["labels"]]
                                 for f in data["family"]])
                np.testing.assert_array_equal(direct,data[key])
                np.testing.assert_array_equal(data[key].sum(1),selected["n_"+name])
            report["paired_checks"]="pass"
    (HERE/"mapping_audit.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)


if __name__=="__main__":
    main()


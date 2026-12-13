"""Build the family-level T1 expression and E2/E3 HSC-versus-Kit count data.

Uses only author library + cell keys for attachment. Clone IDs are supplied by
the separate joint annotation. Family selection never uses class agreement.
"""
from matrix import HERE, IDENTITY, metadata, sha
import json
import numpy as np
import pandas as pd
from scipy import sparse


def stage_metadata(stage, joint):
    cells=pd.read_csv(HERE/f"{stage}_mapping.csv.gz",dtype={"recipient":str})
    indexed=joint[joint["sample"].str.startswith(stage+"_")].reset_index(drop=True)
    pd.testing.assert_frame_equal(cells[["row","sample","cell"]],indexed[["row","sample","cell"]])
    assert not cells.duplicated(["sample","cell"]).any()
    cells["family"]=indexed.family
    cells.to_csv(HERE/f"{stage}.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    return cells


def assemble():
    joint=pd.read_csv(IDENTITY/"joint.csv",dtype={"family":str},keep_default_na=False)
    assert not joint.duplicated(["sample","cell"]).any()
    pd.testing.assert_frame_equal(joint[["row","sample","cell"]],metadata()[["row","sample","cell"]])
    first=stage_metadata("T1",joint)
    second=stage_metadata("T2",joint)
    first_tag=first[first.family!=""]
    second_tag=second[second.family!=""]
    hsc=["HSC","Kit+"]
    samples=["E2","E3"]
    all_names=pd.Index(sorted(set(first_tag.family)|set(second_tag.family)),name="family")
    counts=pd.DataFrame(index=all_names)
    counts["n_early"]=first_tag.groupby("family").size().reindex(all_names,fill_value=0)
    for rec in samples:
        late=second_tag[second_tag.recipient==rec]
        table=pd.crosstab(late.family,late.group).reindex(index=all_names,columns=hsc,fill_value=0)
        counts[[f"{rec}_HSC",f"{rec}_Kit"]]=table[hsc].to_numpy()
        counts[f"n_{rec}"]=table.sum(axis=1)
    counts["included"]=(counts.n_early>0)&(counts.n_E2>0)&(counts.n_E3>0)
    counts.to_csv(HERE/"families.csv")
    eligible=counts.loc[counts.included]
    rows=eligible.index.get_indexer(first.family)
    keep=np.flatnonzero(rows>=0)
    early_n=np.bincount(rows[keep])
    np.testing.assert_array_equal(early_n,eligible.n_early)
    operator=sparse.csr_matrix((1/early_n[rows[keep]],(rows[keep],keep)),shape=(len(eligible),len(first)))
    expr=sparse.load_npz(HERE/"T1.npz")
    raw=sparse.load_npz(HERE/"T1_raw.npz")
    genes=np.array((HERE/"T1_genes.txt").read_text().splitlines(),str)
    assert expr.shape==raw.shape==(len(first),len(genes))
    X=(operator@expr).toarray().astype(np.float32)
    for i in range(len(eligible)):
        cells=raw[rows==i].toarray().astype(float)
        local=np.log1p(10000*cells/cells.sum(1,keepdims=True)).mean(0)
        np.testing.assert_allclose(X[i],local,rtol=2e-7,atol=1e-8)
    out=dict(X=X,genes=genes,n_early=early_n,family=eligible.index.to_numpy(str),labels=np.array(hsc))
    for key,rec in zip(("a","b"),samples):
        out[key]=eligible[[rec+"_HSC",rec+"_Kit"]].to_numpy(np.int64)
    np.savez_compressed(HERE/"paired.npz",**out)
    # Shared barcode components are a sensitivity grouping only. Do not merge families.
    components=pd.read_csv(IDENTITY/"components.csv",dtype=str)
    assert set(components.family)==set(all_names) and components.family.is_unique
    sets={r.family:set(r.components.split("|")) for r in components.itertuples()}
    assert len(set(map(frozenset,sets.values())))==len(all_names)
    grp={f:f for f in eligible.index}
    for f in grp:
        for g in grp:
            if sets[f]&sets[g] and grp[f]!=grp[g]:
                old,new=sorted([grp[f],grp[g]],reverse=True)
                for h in grp:
                    if grp[h]==old:grp[h]=new
    comp=components.set_index("family").loc[eligible.index]
    comp["cluster"]=pd.Series(grp)
    comp["direct_overlap"]=[sum(g!=f and bool(sets[f]&sets[g]) for g in grp) for f in comp.index]
    comp.to_csv(HERE/"overlap.csv")
    audit=dict(geo="GSE134242", stages=["T1","E2","E3"], classes=hsc,
               joint_sha256=sha(IDENTITY/"joint.csv"),total_cells=len(joint),unique_sample_cell=len(joint),
               labelled_first=len(first_tag),labelled_second=len(second_tag),all_families=len(counts),
               early_families=int(sum(counts.n_early>0)),both_recipients_and_early=len(eligible),
               paired_early_cells=len(keep),measured_genes=len(genes),
               component_clusters=int(comp.cluster.nunique()),component_cluster_sizes=comp.cluster.value_counts().to_list(),
               with_any_component_overlap=int(sum(comp.direct_overlap>0)),
               included_recipient_cells={r:int(eligible["n_"+r].sum()) for r in samples},
               features="Cell mean of per-cell log(1+10000 * gene UMI / cell UMI total)",
               data_sha256=sha(HERE/"paired.npz"))
    (HERE/"cohort.json").write_text(json.dumps(audit,indent=2)+"\n")
    print(audit)

if __name__=="__main__":
    assemble()


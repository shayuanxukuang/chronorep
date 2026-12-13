"""Recover existing early profiles and verify archived sister predictions.

The forward model gets only early features, historical OOF RNA means,
concentrations and family folds. No new assay is required.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "2"
import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.utils.extmath import randomized_svd

HERE = Path(__file__).resolve().parent
OUT = HERE / "inputs"
SOURCES = []


def sha(file):
    h = hashlib.sha256()
    with file.open("rb") as handle:
        for block in iter(lambda: handle.read(4<<20), b""):
            h.update(block)
    return h.hexdigest()


def src(file):
    SOURCES.append(dict(path=file.as_posix(), size=file.stat().st_size, sha256=sha(file)))
    return file


def celltag(mito, raw):
    data = pd.read_csv(src(mito/"data/raw/ted_chrono_audit_20261002/celltag_lsk/author_clone_table.csv"))
    data["family"] = "celltag_lsk:" + data["clone.id"].astype(str)
    obs = data.query("assay == 'rna' and day == 'd2'")
    # Require exact filtered-matrix barcode matches as in the historical
    # sister cohort. The author table alone would yield 525 apparent pairs.
    mapping = pd.read_parquet(src(mito/"runs/chrono_rep_20261003/lsk/data/CELL_MAPPING.parquet"))
    late = mapping.query("assay == 'rna' and day == 'd5' and raw_matched")
    late_n = pd.crosstab(late.family_id, late.physical_branch)
    meta = pd.DataFrame(dict(family=sorted(obs.family.unique()), origin="all"))
    target = late_n.reindex(meta.family, fill_value=0)[["sister_1", "sister_2"]].to_numpy()
    with h5py.File(src(raw)) as h:
        m = h["matrix"]
        b = pd.Index(m["barcodes"].asstr()[:])
        rows = b.get_indexer(obs["cell.bc"].str.split("-rna-").str[-1])
        assert rows.min() >= 0 and len(set(rows)) == len(obs) == 2409
        genes = m["features/id"].asstr()[:].astype(str)
        symbols = m["features/name"].asstr()[:].astype(str)
        x = sparse.csc_matrix((m["data"][:], m["indices"][:], m["indptr"][:]),
                              shape=tuple(m["shape"][:]))[:, rows].T.tocsr()
    keep = ~np.isin(genes, ["CellTag.UTR", "GFP.CDS"])
    idx = pd.Index(meta.family).get_indexer(obs.family)
    return meta, {"D5": target}, x[:, keep], idx, genes[keep], symbols[keep]


def from_h5ad(study, mito, r1, r2):
    base = mito/"data/processed/ted_chrono_audit_20261002"
    with h5py.File(src(base/study.lower()/"cells.h5ad")) as h:
        group = h["obs/clone_group"]
        labels = np.append(group["categories"].asstr()[:], "")
        ids = labels[group["codes"][:]]
        times = h["obs/time_value"][:]
        genes = h["var/gene_symbol"].asstr()[:].astype(str)
        x = h["X"]
        shape = tuple(x.attrs["shape"])
        if study == "LARRY":
            rec = pd.read_csv(src(r2/"inputs/larry/D2_RECOVERY.csv"))
            meta = rec.query("t1==4").rename(columns={"family_id":"family", "source":"origin"})
            meta = meta[["family", "origin"]].reset_index(drop=True)
            targets = {f"D{day}": rec[rec.t1 == day].set_index("family_id").loc[meta.family,
                        ["n1", "n2"]].to_numpy() for day in (4, 6)}
            index = pd.Index(meta.family).get_indexer(ids)
            rows = np.flatnonzero((times == 2) & (index >= 0))
            idx = index[rows]
            np.testing.assert_array_equal(np.bincount(idx), rec.query("t1==4").n_early)
            assert x.attrs["encoding-type"] == "csc_matrix"
            raw = sparse.csc_matrix((x["data"][:], x["indices"][:], x["indptr"][:]),
                                    shape=shape)[rows].tocsr()
            genes = np.char.upper(genes)
            assert len(np.unique(genes)) == len(genes) == 25289
            perm = np.argsort(genes)
            raw, genes = raw[:, perm], genes[perm]
        else:
            rows = np.flatnonzero((times == 7) & (ids != ""))
            unique, idx = np.unique(ids[rows], return_inverse=True)
            assert len(unique) == 14085
            z = np.load(src(r1/"package/strack_counts.npz"))
            sources = []
            for rep in range(2):
                names = unique[np.char.startswith(unique.astype(str), f"GSE266232::rep{rep+1}::")]
                sources.append(pd.DataFrame(dict(family=[f"{rep}_{j}" for j in range(len(names))],
                                                 origin=str(rep+1), raw_id=names)))
            meta = pd.concat(sources, ignore_index=True)
            np.testing.assert_array_equal(meta.pop("raw_id"), unique)
            np.testing.assert_array_equal(np.bincount(idx), np.r_[z["b0"], z["b1"]])
            targets = {str(c): np.concatenate([z[f"x{rep}_{j}"].sum(axis=2) for rep in range(2)])
                       for j,c in enumerate(z["conditions"])}
            assert x.attrs["encoding-type"] == "csr_matrix"
            # Read CSR chunks only where day-7 observations occur.
            parts = []
            for start in range(0, shape[0], 2000):
                subset = rows[(rows >= start) & (rows < start+2000)] - start
                if len(subset):
                    ptr = x["indptr"][start:start+2001]
                    a, b = ptr[0], ptr[-1]
                    block = sparse.csr_matrix((x["data"][a:b], x["indices"][a:b], ptr-a),
                                              shape=(len(ptr)-1, len(genes)))
                    parts.append(block[subset])
            exclude = {"egfp","gfp","mscarlet","t-sapphire","cre","flpo","tdtomato"}
            keep = np.array([g.lower() not in exclude for g in genes])
            raw, genes = sparse.vstack(parts).tocsr()[:,keep], genes[keep]
    return meta, targets, raw, idx, genes, genes


def predict(file, x, genes):
    """Project all held-out profiles through the original fold-specific E model."""
    with np.load(src(file)) as model:
        assert model["gene_digest"].item() == hashlib.sha256("\n".join(genes).encode()).hexdigest()
        j = int(model["E_index"])
        pop = model["pop"]
        if j == -1:
            p = np.tile(pop, (x.shape[0],1))
        else:
            z = (x[:, model["j"]].toarray().astype(float) - model["center"]) @ model["basis"]
            y = z @ model["coef"][j] + model["intercept"]
            u = -np.sort(-y, axis=1)
            threshold = ((u.cumsum(1)-1)/np.arange(1, y.shape[1]+1)).max(axis=1)
            q = np.maximum(y - threshold[:,None], 1e-6)
            w = float(model["E_shrink"])
            p = (1-w)*q/q.sum(1, keepdims=True) + w*pop
        return p, float(model["E_alpha"])


def features(x, train, test):
    m = x[train]
    mean = m.mean(axis=0).A1
    var = m.multiply(m).mean(axis=0).A1 - mean**2
    j = np.argsort(-var,kind="stable")[:1000]
    y = m[:,j].toarray() - mean[j]
    _, _, axes = randomized_svd(y, n_components=12, n_iter=5, random_state=1312)
    return j, (y @ axes.T), (x[test][:,j].toarray() - mean[j]) @ axes.T


def prepare(mito, raw):
    OUT.mkdir(exist_ok=True)
    r1 = mito/"runs/chrono_rep_bib_round1_20261212"
    r2 = mito/"runs/chrono_rep_bib_round2_20261212"
    fixed = pd.read_csv(src(mito/"runs/ted_multiomics_program_perturb_20261006/perturbation/MEMBER_MAPPING.csv"))
    folds = pd.read_csv(src(r1/"checks/FAMILY_FOLDS.csv"))
    records = pd.read_csv(src(r2/"results/RECORDS.csv"), low_memory=False,
                          float_precision="round_trip").query("mode=='cv' and model=='ES'")
    all_meta, all_outcomes, matched = [], [], []
    for study, n in [("CellTag",1756), ("LARRY",2643), ("STRACK",14085)]:
        print(study, "loading", flush=True)
        data = celltag(mito, raw) if study=="CellTag" else from_h5ad(study, mito, r1, r2)
        meta, targets, y, idx, genes, symbols = data
        assert idx.min() >= 0 and len(meta) == n == meta.family.nunique()
        meta["study"] = study
        historical = folds[folds.dataset == study].set_index("family").fold
        meta["fold"] = [historical.get(f, int(hashlib.sha256(("precapture:"+f).encode()).hexdigest(),16)%5)
                        for f in meta.family]
        meta["n_early"] = np.bincount(idx)
        aggregate = sparse.csr_matrix((1/meta.n_early.to_numpy()[idx], (idx, np.arange(len(idx)))),
                                      shape=(len(meta), len(idx)))
        y = y.astype(float)
        meta["complexity"] = aggregate @ np.log1p(y.getnnz(axis=1))
        total = y.sum(1).A1
        assert total.min()>0
        y = y.multiply((1e4/total)[:,None]).tocsr()
        y.data = np.log1p(y.data)
        x = (aggregate @ y).astype(np.float32)
        del y, data
        for prog, col in [("e2f_cell_cycle","E2F"),("cytosolic_ribosome","Ribosome")]:
            panel = set(fixed[fixed.program == prog].fixed_symbol.str.upper())
            use = np.isin(np.char.upper(symbols), list(panel))
            assert use.sum() > 30
            matched.extend([dict(study=study, program=prog, gene=g, symbol=s)
                            for g,s in zip(genes[use], symbols[use])])
            meta[col] = x[:,use].mean(axis=1).A1
        meta["id"] = np.arange(len(meta))
        all_meta.append(meta)
        print(study, len(meta), len(idx), x.shape, flush=True)
        for origin, g in meta.groupby("origin"):
            for k in range(5):
                train = g[g.fold != k].index.to_numpy()
                test = g[g.fold == k].index.to_numpy()
                j, z, zt = features(x, train, test)
                key = f"{study}_{origin}_{k}"
                np.savez_compressed(OUT/f"pcs_{key}.npz", train=train, test=test, z=z, zt=zt, genes=genes[j])
        for task, size in targets.items():
            truth = meta[["study","id","family","origin","fold"]].copy()
            truth["occasion"] = task
            truth["n1"], truth["n2"] = size.T
            truth["paired"] = size.min(axis=1) > 0
            rows = records[records.study == study]
            if study == "LARRY":
                rows = rows[rows.day == int(task[1:])]
            if study == "STRACK":
                rows = rows[rows.source.str.endswith("_" + task)]
            rows = rows.set_index("family", verify_integrity=True)
            keep = truth.loc[truth.paired].set_index("family")
            assert len(rows) == len(keep)
            np.testing.assert_array_equal(keep[["n1","n2","fold"]], rows.loc[keep.index, ["n1","n2","fold"]])
            np.testing.assert_array_equal(meta.set_index("family").loc[keep.index, "n_early"], rows.loc[keep.index, "n_early"])
            truth["J"] = truth.family.map(rows.event).fillna(0).astype(int)
            truth["Oracle"] = truth.family.map(rows.prob).fillna(0)
            all_outcomes.append(truth)
            err = []
            for (origin,k), g in meta.groupby(["origin","fold"]):
                day = 14 if study=="STRACK" else int(task[1:])
                source = f"{origin}_{task}" if study=="STRACK" else origin
                file = r2/f"results/models/{study}_{source}_{day}_cv_{k}.npz"
                p, alpha = predict(file, x[g.index], genes)
                present = g.family.isin(rows.index)
                h = rows.loc[g.loc[present,"family"]]
                err.append(abs(p[present] - np.stack(h.p.map(json.loads))).max())
                np.testing.assert_allclose(alpha, h.alpha)
                np.savez_compressed(OUT/f"mean_{study}_{origin}_{k}_{task}.npz", test=g.index.to_numpy(),
                                    p=p, alpha=alpha)
            print(study, task, len(rows), "mean max error", max(err), flush=True)
            assert max(err)<1e-5
    pd.concat(all_meta,ignore_index=True).to_csv(OUT/"early.csv",index=False)
    pd.concat(all_outcomes,ignore_index=True).to_csv(OUT/"outcomes.csv",index=False)
    pd.DataFrame(matched).to_csv(OUT/"genes.csv",index=False)
    pd.DataFrame(SOURCES).to_csv(OUT/"sources.csv",index=False)
    manifest = {f.name:sha(f) for f in sorted(OUT.iterdir()) if f.name != "sha256.json"}
    (OUT/"sha256.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mito", type=Path, default=Path("G:/insect/MitoFormer"))
    parser.add_argument("--celltag", type=Path, default=Path(
        "G:/pyfgsea/data/priority_datasets/celltag_multi_GSE216521/raw_extracted/GSM6681127_d2_5_filtered_feature_bc_matrix.h5"))
    args = parser.parse_args()
    prepare(args.mito, args.celltag)

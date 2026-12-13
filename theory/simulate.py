"""Replay the locked paired experiment. No original cohort fitting."""
import argparse
import hashlib
import io
import itertools
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
import pandas as pd
from scipy.stats import t

HERE = Path(__file__).resolve().parent
ALPHAS = (.2, .5, 1., 2., 5., 10.)
WEIGHTS = (.2, .35, .5, .65, .75, .9)
DEPTHS = (2, 5, 15, 50)
SEED = 2026121331
TRIALS = 1200


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def extract(parent):
    """Save only the p and depth pairs needed for synthetic projections."""
    inp = parent / "data/records.csv"
    fitted = parent / "tables/fits.parquet"
    g = pd.read_csv(inp, usecols=["study", "n1", "n2", "p"])
    g.to_csv(HERE / "design.csv", index=False)
    f = pd.read_parquet(fitted, columns=["study", "m", "regime", "w", "alpha", "edge"],
                        filters=[("m", "==", 16)])
    markers = []
    for (study, regime), group in f.groupby(["study", "regime"]):
        h = g[g.study == study]
        q = np.stack(h.p.map(json.loads))
        n = h[["n1", "n2"]].to_numpy()
        a, w = group.alpha, group.w
        assert len(group) == (300 if regime == "point" else 9000)
        boundary = (a <= .0051) | (a >= 99000) | (w <= 1e-6) | (w >= 1-1e-6)
        assert (boundary == group.edge).all()
        markers.append(dict(study=study, regime=regime, m=16, records=len(n), K=q.shape[1],
                            depth=n.mean(), median_depth=np.median(n), mean_product=n.prod(1).mean(),
                            mean_hhi=(q*q).sum(1).mean(), n_11=int((n == 1).all(1).sum()),
                            fits=len(group), alpha=a.median(), a25=a.quantile(.25), a75=a.quantile(.75),
                            w=w.median(), w25=w.quantile(.25), w75=w.quantile(.75),
                            w_panel=min(WEIGHTS, key=lambda v:abs(v-w.median())),
                            edge_n=boundary.sum(), edge_rate=boundary.mean(),
                            w_edge=((w <= 1e-6) | (w >= 1-1e-6)).mean()))
    pd.DataFrame(markers).to_csv(HERE / "markers.csv", index=False)
    (HERE / "inputs.json").write_text(json.dumps({
        "path": str(parent), "sha256": {str(path.relative_to(parent)): sha(path) for path in (inp, fitted)},
        "extracted": {name: sha(HERE/name) for name in ["markers.csv", "design.csv"]}
    }, indent=2))


def settings():
    for a, w, n in itertools.product(ALPHAS, WEIGHTS, DEPTHS):
        yield "grid", a, w, n, [(n, n, [q] + [(1-q)/7]*7) for q in (.125, .4, .7)]
    raw = pd.read_csv(HERE / "design.csv")
    for row in pd.read_csv(HERE / "markers.csv", float_precision="round_trip").itertuples():
        if row.regime == "point":
            h = raw[raw.study == row.study]
            yield row.study, row.alpha, row.w, row.depth, [(r.n1, r.n2, json.loads(r.p)) for r in h.itertuples()]


def executable(dest):
    binary = dest / ("sim.exe" if os.name == "nt" else "sim")
    subprocess.run(["rustc", "--edition=2021", "-O", str(HERE/"sim.rs"), "-o", str(binary)],
                   cwd=dest, check=True)
    return binary


def engine(binary, job):
    idx, (name, alpha, w, depth, rows) = job
    seed = int.from_bytes(hashlib.sha256(f"{SEED}|{idx}".encode()).digest()[:8], "little")
    design = "".join(" ".join(map(str, [n, m, *p])) + "\n" for n, m, p in rows)
    out = subprocess.run([str(binary), str(alpha), str(w), str(seed), str(TRIALS)],
                         input=design, capture_output=True, text=True, check=True)
    z = pd.read_csv(io.StringIO(out.stdout), float_precision="round_trip")
    assert len(z) == TRIALS*5 and not z.duplicated(["trial", "m"]).any()
    z.insert(0, "setting", idx)
    return dict(setting=idx, design=name, alpha=alpha, w=w, depth=depth, seed=seed), z


def summarize(meta, raw):
    out = []
    for (idx, m), g in raw.groupby(["setting", "m"]):
        d = g.delta
        n = len(g)
        assert n == TRIALS
        se = d.std() / np.sqrt(n)
        h = se*t.ppf(.975, n-1)
        a, w = g.alpha_fit, g.w_fit
        wa = (w <= 1e-6) | (w >= 1-1e-6)
        aa = (a <= .0051) | (a >= 99000)
        out.append(dict(setting=idx, m=m, trials=n, delta=d.mean(), se=se,
                        lo=d.mean()-h, hi=d.mean()+h, upper5=d.mean()+se*t.ppf(.99,n-1),
                        median=d.median(), p025=d.quantile(.025), p975=d.quantile(.975),
                        favor=(d<0).mean(), edge=(wa|aa).mean(), w_edge=wa.mean(), a_edge=aa.mean(),
                        w0=(w<=1e-6).mean(), w1=(w>=1-1e-6).mean(),
                        w_mean=w.mean(), w_sd=w.std(), a_median=a.median(), flat=g.all_singletons.sum()))
    scores = meta.merge(pd.DataFrame(out), on="setting", validate="one_to_many")
    phase = []
    for idx, g in scores.groupby("setting"):
        g = g.sort_values("m")
        ok = g.upper5 < 0
        settled = ok.iloc[::-1].cummin().iloc[::-1]
        phase.append(dict(setting=idx, first_negative=g.loc[g.delta<0, "m"].min(),
                          m_star=g.loc[settled, "m"].min(), resolved=bool(settled.any())))
    return scores, meta.merge(pd.DataFrame(phase), on="setting", validate="one_to_one")


def run(workers, out):
    checks = json.loads((HERE / "inputs.json").read_text())["extracted"]
    for file, digest in checks.items():
        assert sha(HERE/file) == digest
    assert sha(HERE/"PLAN.md") == json.loads((HERE/"FREEZE.json").read_text(encoding="utf-8-sig"))["Hash"].lower()
    out.mkdir(exist_ok=False, parents=True)
    jobs = list(enumerate(settings()))
    assert len(jobs) == 146
    info = dict(python=platform.python_version(), rust=subprocess.check_output(["rustc","-V"],text=True).strip(),
                workers=workers, trials=TRIALS, seed=SEED,
                sha256={f:sha(HERE/f) for f in ("PLAN.md", "sim.rs", "simulate.py", "inputs.json")})
    (out/"run.json").write_text(json.dumps(info, indent=2))
    records, tables = [], []
    start = time.monotonic()
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        binary = executable(Path(tmp))
        with ThreadPoolExecutor(workers) as pool:
            for i, (record, table) in enumerate(pool.map(lambda x: engine(binary, x), jobs), 1):
                records.append(record)
                tables.append(table)
                if i % 10 == 0:
                    print(i, "of", len(jobs), round(time.monotonic()-start, 2), "s", flush=True)
    meta = pd.DataFrame(records)
    raw = pd.concat(tables, ignore_index=True)
    scores, phase = summarize(meta, raw)
    raw.to_parquet(out/"trials.parquet", compression="zstd", index=False)
    scores.to_csv(out/"scores.csv", index=False)
    phase.to_csv(out/"phase.csv", index=False)
    (out/"complete.json").write_text(json.dumps(dict(
        fits=len(raw), elapsed=time.monotonic()-start,
        sha256={f:sha(out/f) for f in ("run.json", "scores.csv", "phase.csv", "trials.parquet")}), indent=2))
    print("Finished", len(raw), "fits", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract", type=Path, help="Original chrono_integrated_20261213 directory")
    ap.add_argument("--out", type=Path, default=HERE/"results")
    ap.add_argument("--workers", type=int, choices=range(1,9), default=8)
    args = ap.parse_args()
    if args.extract:
        extract(args.extract)
    run(args.workers, args.out.resolve())

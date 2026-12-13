"""Paired replay on the archived calibration schedules. See README.md."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import time

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"
import numpy as np
import pandas as pd
import scipy

import estimation as adapt
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"software/src/chronorep"))
import event_kernel


DATA = ROOT / "data"
POINT = list(range(2026121300, 2026121310))
REFIT = list(range(2026121400, 2026121700))
SCORES = ("nll", "composition", "brier", "prob")
JOBS = {}
INPUT = None


def key(*args):
    return int.from_bytes(hashlib.sha256("|".join(map(str, args)).encode()).digest()[:8], "little")


def load_input():
    global INPUT
    INPUT = pd.read_csv(DATA/"records.csv", dtype={"origin": str}, float_precision="round_trip")
    for job, g in INPUT.groupby("job"):
        with np.load(HERE / f"gram/{job}.npz") as gram:
            assert np.array_equal(g.row, gram["row"])
            G = gram["gram"]
        p, a, b = [np.stack(g[col].map(json.loads)) for col in ("p", "a", "b")]
        n1, n2 = a.sum(1), b.sum(1)
        seed = np.array([key("20261212", job, row) for row in g.row], dtype=np.uint64)
        assert g.family.is_unique and g.origin.nunique()==1 and g.study.nunique()==1
        fold = g.fold.to_numpy()
        JOBS[job] = dict(study=g.study.iloc[0], origin=g.origin.iloc[0], family=g.family.to_numpy(),
                         row=g.row.to_numpy(), idx=g.index.to_numpy(), fold=fold,
                         max_budget=len(g)-np.bincount(fold).max(), n1=n1, n2=n2, seed=seed,
                         args=(p, a, b, G, g.event.to_numpy()))


def calibration(obj, k, m, seed):
    eligible = np.flatnonzero(obj["fold"] != k)
    priority = np.array([key("priority", seed, k, obj["study"], obj["origin"], f)
                         for f in obj["family"][eligible]], dtype=np.uint64)
    cal = eligible[np.argsort(priority, kind="stable")[:m]]
    te = np.flatnonzero(obj["fold"] == k)
    assert len(cal) == m and not set(obj["family"][cal]).intersection(obj["family"][te])
    return cal, te



ARMS = ("Shrink-half", "Mean-half-T", "Fitted", "Beta-mean",
        "Local-pop", "Local-pop-half", "Offset-RNA", "Offset-RNA-half")


def evaluate(obj, cal, test):
    p, a, b, G, event = obj["args"]
    arms, info, log_ratio = adapt.fit(p, a, b, G, cal, test)
    n1, n2 = obj["n1"][test], obj["n2"][test]
    a, b = a[test], b[test]
    y1, y2 = a / n1[:, None], b / n2[:, None]
    out = np.empty((len(test), len(ARMS), len(SCORES)))
    cache = {}
    for j, method in enumerate(ARMS):
        pred, alpha, w = arms[method]
        assert np.all(pred > 0.) and np.isfinite(alpha) and 0 <= w <= 1.
        token = (alpha, pred.tobytes())
        if token not in cache:
            cache[token] = (*event_kernel.blocks(pred, alpha, n1, n2, obj["seed"][test], 8192),
                            *adapt.loglik(a, b, pred, alpha))
        pi, ps, li, ls = cache[token]
        blocks = (1-w)*pi + w*ps
        residual = blocks - event[test,None]
        out[:,j,0] = -adapt.mixture(li, ls, w)
        out[:,j,1] = .5*(((pred-y1)**2 + (pred-y2)**2).sum(1))
        out[:,j,2] = (residual.sum(-1)**2 - (residual**2).sum(-1))/56
        out[:,j,3] = blocks.mean(-1)
    assert np.isfinite(out).all() and out[:,:,3].min() >= 0 and out[:,:,3].max() <= 1
    return out, info, log_ratio


def work(m, seed, dest):
    arr = np.full((len(INPUT), len(ARMS), len(SCORES)), np.nan)
    covered = np.zeros(len(INPUT), dtype=int)
    params = []
    for job, obj in JOBS.items():
        if obj["max_budget"] < m:
            continue
        for k in range(5):
            cal, te = calibration(obj, k, m, seed)
            idx = obj["idx"][te]
            arr[idx], info, ratios = evaluate(obj, cal, te)
            covered[idx] += 1
            params.append(dict(job=job, study=obj["study"], origin=obj["origin"], fold=k,
                               seed=seed, m=m, ntest=len(te), cal_rows=obj["row"][cal].tolist(),
                               log_S_over_I=ratios.tolist(), **info))
    assert covered.max() == 1 and covered.sum() == (1424 if m == 32 else 1462)
    keep = np.flatnonzero(covered)
    np.savez(dest/f"m{m}_{seed}.npz", idx=keep, scores=arr[keep], params=json.dumps(params),
             metrics=SCORES, methods=ARMS)
    return m,seed


def run(dest, workers, smoke):
    dest.mkdir(exist_ok=False, parents=True)
    event_kernel.prepare()
    schedule = [(m, s) for m in (16, 8, 32) for s in POINT] + [(16, s) for s in REFIT]
    if smoke:
        schedule = [(m, POINT[0]) for m in (16, 8, 32)]
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=workers, initializer=load_input) as pool:
        jobs = [pool.submit(work, m, s, dest) for m, s in schedule]
        for i, job in enumerate(as_completed(jobs), 1):
            m, seed = job.result()
            if i<=3 or i%10==0:
                print(i, "of", len(jobs), m, seed, round(time.monotonic()-start,1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--draws", type=Path, default=HERE/"tmp"/"draws")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run(args.draws.resolve(), args.workers, args.smoke)
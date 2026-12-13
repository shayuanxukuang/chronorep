"""Rebuild the worked example from the independent ChronoRep analysis archive."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
JOB = "LARRY_LSK_prefixed_4_transfer_-1"
SEED, M, FOLD = 2026121300, 16, 0
SOURCES = (
    "data/records.csv", "tables/calibration.csv", "tables/predictions.parquet",
    "biology/data/larry/target.npz", "biology/data/larry/meta.csv",
)


def save(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        out = csv.writer(stream, lineterminator="\n")
        out.writerow(header)
        out.writerows(rows)


def extract(root, dest):
    dest.mkdir(parents=True, exist_ok=True)
    records = pd.read_csv(root / SOURCES[0], float_precision="round_trip")
    larry = records.loc[records.study == "LARRY"]
    assert larry.groupby("family").origin.nunique().eq(1).all()
    src = larry.loc[(larry.origin != "LSK_prefixed") & (larry.day == 4)]
    assert len(src) == src.family.nunique() == 186
    pool = larry.loc[larry.job == JOB].set_index("row", verify_integrity=True)
    assert pool["mode"].eq("transfer").all() and pool.alpha.nunique() == 1
    assert len(pool) == pool.family.nunique() == 110
    assert set(src.family).isdisjoint(pool.family)

    roles = pd.read_csv(root / SOURCES[1])
    roles = roles.loc[(roles.m == M) & (roles.seed == SEED) &
                      (roles.job == JOB) & (roles.fold == FOLD)]
    roles = roles.sort_values("rank_in_calibration")
    np.testing.assert_array_equal(roles.rank_in_calibration, np.arange(M))
    np.testing.assert_array_equal(roles.inner_fold, np.arange(M) % 4)
    cal = pool.loc[roles.row]
    np.testing.assert_array_equal(cal.family, roles.family)
    test = pool.loc[pool.fold == FOLD].sort_index()
    assert cal.fold.ne(FOLD).all() and len(test) == 24
    both = pd.concat([cal, test], verify_integrity=True)
    assert both.family.is_unique
    assert max(test.n1.max(), test.n2.max()) == 5

    meta = pd.read_csv(root / SOURCES[4])
    np.testing.assert_array_equal(meta.loc[both.index, "family"], both.family)
    np.testing.assert_array_equal(meta.loc[both.index, "fold"], both.fold)
    with np.load(root / SOURCES[3], allow_pickle=False) as raw:
        labels = raw["labels"].tolist()
        assert len(labels) == 11
        for key in ("p", "a", "b"):
            matrix = [json.loads(v) for v in both[key]]
            if key != "p":
                np.testing.assert_array_equal(raw[key][both.index], matrix)
            save(dest / (key + ".csv"), ["family", *labels],
                 ([family, *values] for family, values in zip(both.family, matrix)))
    rows = ([row.family, "calibration" if i < M else "test", row.Index, row.fold]
            for i, row in enumerate(both.itertuples()))
    save(dest / "split.csv", ["family", "role", "archive_row", "outer_fold"], rows)
    (dest / "source_alpha.txt").write_text(str(pool.alpha.iloc[0]) + "\n",
                                              encoding="utf-8", newline="\n")
    meta = dict(study="GSE140802", job=JOB, calibration_seed=SEED, fold=FOLD,
                source_families=src.family.nunique(), calibration_families=M,
                test_families=len(test), source_origins=sorted(src.origin.unique()),
                target_origin="LSK_prefixed", day=4,
                archive_sha256={f: hashlib.sha256((root / f).read_bytes()).hexdigest()
                                for f in SOURCES})
    (dest / "provenance.json").write_text(json.dumps(meta, indent=2) + "\n",
                                          encoding="utf-8", newline="\n")
    return test


def verify_reference(root, test, results):
    ref = pd.read_parquet(root / SOURCES[2])
    ref = ref.loc[(ref.study == "LARRY") & (ref.m == M) & (ref.seed == SEED) &
                  (ref.method == "Shrink-half")].set_index("row", verify_integrity=True)
    ref = ref.loc[test.index]
    np.testing.assert_array_equal(ref.family, test.family)
    scores = pd.read_csv(results / "predictions.csv")
    for method, reference in (("Shrink-half", ref), ("Frozen shared", test)):
        sub = scores.loc[scores.method == method].set_index("family", verify_integrity=True)
        sub = sub.loc[test.family]
        np.testing.assert_array_equal(sub.observed_j, reference.event)
        np.testing.assert_array_equal(sub.observed_u, 1 - test.tie)
        np.testing.assert_allclose(sub.nll, reference.nll, atol=1e-9, rtol=1e-9)
        if method == "Shrink-half":
            np.testing.assert_allclose(sub.prob_j, ref.prob, atol=1e-10, rtol=0)
            np.testing.assert_allclose(sub.brier_j, ref.brier, atol=1e-10, rtol=0)
            np.testing.assert_allclose(sub.composition_error, ref.composition, atol=1e-10)
            p = pd.read_csv(results / "adjusted_p.csv").set_index("family")
            np.testing.assert_allclose(p.loc[test.family],
                                       ref[[f"mean_{j}" for j in range(11)]], atol=1e-10)
    print("Verified the 24 held-out families against the archive.")
    controls = root / "controls/predictions.parquet"
    if controls.exists():
        data = pd.read_parquet(controls, filters=[
            ("job", "==", JOB), ("seed", "==", SEED), ("m", "==", M), ("fold", "==", FOLD)])
        for method in ("Local-pop-half", "Shrink-half"):
            other = data.loc[data.method == method].set_index("family", verify_integrity=True)
            own = scores.loc[scores.method == method].set_index("family", verify_integrity=True)
            for field, key in (("nll", "nll"), ("composition_error", "composition"),
                               ("brier_j", "brier"), ("prob_j", "prob")):
                np.testing.assert_allclose(own.loc[test.family, field], other.loc[test.family, key],
                                           rtol=1e-7, atol=1e-7)
        print("Both fixed-half methods match the independent benchmark on all 24 records.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Root of the extracted analysis archive")
    parser.add_argument("--out", type=Path, default=HERE / "input")
    parser.add_argument("--verify", type=Path, help="Compare run.py results against original records")
    args = parser.parse_args()
    test = extract(args.archive, args.out)
    if args.verify:
        verify_reference(args.archive, test, args.verify)

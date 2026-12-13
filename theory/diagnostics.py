"""Describe observed and synthetic diagnostics without any new fitting."""
from pathlib import Path
from argparse import ArgumentParser
import hashlib
import json
import pandas as pd

HERE = Path(__file__).resolve().parent


def observed(parent):
    src = parent / "tables/both_minus.csv"
    g = pd.read_csv(src)
    q = g[(g.scope=="origin_equal") & (g.m==16) & (g.comparator=="Mean-half-T")]
    assert set(q.study) == {"LARRY", "STRACK"} and len(q)==2
    q[["study","m","nll","nll_lo","nll_hi"]].to_csv(HERE/"same_mean.csv",index=False)
    info = dict(source=str(src),sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
                scope="origin_equal", m=16, comparator="Mean-half-T",
                contrast="Fitted mixture minus fixed half, local concentration. Same corrected mean.")
    (HERE/"same_mean.json").write_text(json.dumps(info,indent=2))


def describe(folder):
    trials = pd.read_parquet(folder/"trials.parquet")
    settings = pd.read_csv(folder/"phase.csv")
    z = trials.assign(upper_w=trials.w_fit>=1-1e-6)
    d = z.groupby(["setting","m","upper_w"]).agg(
        trials=("delta","size"), mean=("delta","mean"), median=("delta","median"))
    settings[["setting","design","alpha","w","depth"]].merge(d.reset_index(),on="setting").to_csv(
        folder/"upper_boundary.csv", index=False)


if __name__ == "__main__":
    parser=ArgumentParser()
    parser.add_argument("--extract", type=Path)
    parser.add_argument("--results", type=Path, default=HERE/"results")
    args=parser.parse_args()
    if args.extract:
        observed(args.extract)
    describe(args.results)


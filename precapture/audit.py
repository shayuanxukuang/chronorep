"""Verify fold isolation, Monte Carlo agreement, cost and joint binary outcome."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
from score import ranker

root=Path(__file__).resolve().parent
src=root/"inputs"
for name,digest in json.loads((src/"sha256.json").read_text()).items():
    assert hashlib.sha256((src/name).read_bytes()).hexdigest()==digest
g=pd.read_csv(root/"predictions.csv.gz",dtype={"origin":str},float_precision="round_trip")
s=pd.read_csv(root/"scores.csv")
e=pd.read_csv(src/"early.csv",dtype={"origin":str})
d=pd.read_csv(root/"diagnostics.csv")
truth=pd.read_csv(src/"outcomes.csv",dtype={"origin":str},float_precision="round_trip")
pd.testing.assert_frame_equal(g[truth.columns], truth, atol=1e-13, rtol=1e-13)
assert (g.groupby(["study","family"]).fold.nunique()==1).all()
assert len(g)==1756+2*2643+3*14085
assert e.groupby("study").size().tolist()==[1756,2643,14085]
assert not g.loc[~g.paired,["Oracle","J"]].to_numpy().any()
assert (g.Oracle[g.paired]>0).all()
assert np.allclose(g.Marginal, (g.Half1+g.Half2)*.5)
assert (g.Marginal<=g.Recovery).all()
assert ((g.Marginal>=0)&(g.Recovery<=1)).all()
assert np.allclose(g[[f"q{i}" for i in range(5)]].sum(1),1)
assert np.isclose(ranker(np.array([3,2,2,1,0,0,0,0,0,0]),np.array([1,1,0,0,0,0,0,0,0,0]))(np.ones(10)),.75)
nfold=0
for (study,origin,fold,task),h in g.groupby(["study","origin","fold","occasion"]):
    code=f"{study}_{origin}_{fold}"
    with np.load(src/f"pcs_{code}.npz") as z, np.load(src/f"mean_{code}_{task}.npz") as m:
        ids=e[(e.study==study)&(e.origin==origin)]
        assert np.array_equal(z["train"],ids[ids.fold!=fold].id)
        assert np.array_equal(z["test"],h.id) and np.array_equal(z["test"],m["test"])
        assert np.allclose(m["p"].sum(1),1) and (m["p"]>0).all()
        assert z["z"].shape[1]==z["zt"].shape[1]==12
        nfold+=1
for (study,occasion),h in g.groupby(["study","occasion"]):
    summary=s[(s.study==study)&(s.occasion==occasion)].set_index("method")
    ordered=h.sort_values("Marginal",ascending=False)
    budget=.2*len(h)
    idx=int(np.ceil(budget))-1
    threshold=ordered.Marginal.iloc[idx]
    tied=ordered.Marginal==threshold
    chosen=ordered.Marginal>threshold
    total=ordered.loc[chosen,"J"].sum()+(budget-chosen.sum())*ordered.loc[tied,"J"].mean()
    assert abs(total/budget-summary.loc["Marginal","hit"])<1e-10
    if h.paired.sum()<budget:
        assert abs(h.J.sum()/budget-summary.loc["Oracle","hit"])<1e-10
assert nfold==65
report=dict(jobs=nfold,rows=len(g),early_families=len(e),min_half_rank_correlation=d.mc_correlation.min(),
            max_hit_change_between_halves=float(abs(d.mc_half1-d.mc_half2).max()),
            inputs_sha256="pass",fold_isolation="pass",zero_capture="pass",
            historical_probability_support="pass",ranking_recalculation="pass")
print(report)
(root/"audit.json").write_text(json.dumps(report,indent=2))

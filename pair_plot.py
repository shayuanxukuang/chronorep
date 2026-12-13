"""Render Figure 2 from archived pairing controls, outcomes and out-of-fold probabilities.

The original dominance panel used J_sim, the same draws as the uniqueness
and conditional agreement estimates. J_hat is a second random stream used
for the Brier calculation. No probabilities or interval estimates are refit.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import journal_style as js

ROOT = Path(__file__).resolve().parent
T = ROOT / "tables"
STUDIES = ["CellTag", "LARRY", "STRACK"]
COLORS = [js.GRAY, js.BLUE, js.RED]
SHAPES = ["o", "s", "^"]


def source(name):
    return pd.read_csv(T / ("history_" + name + ".csv"))


def distances():
    obs = pd.read_csv(ROOT / "biology/records.csv").query("minimum >= 2").copy()
    tab = source("disagreement").query("minimum == 2").set_index("study").loc[STUDIES]
    assert len(obs) == 930 and (obs.D < -1e-12).sum() == 244
    assert not obs.duplicated(["study", "row"]).any()
    for st, r in tab.iterrows():
        h = obs[obs.study == st]
        assert len(h) == r.records and h.family.nunique() == r.families
        assert (h.D < -1e-12).sum() == r.fine_neg
        np.testing.assert_allclose(h.groupby("family").D.mean().mean(), r.fine_D, atol=1e-12)
    return obs, tab


def calibration():
    # Each family has ONE x and y coordinate, even at multiple sampling times.
    cols = ["study", "family", "mode", "arm", "policy", "row", "n1", "n2", "J", "J_sim"]
    raw = pd.read_parquet(ROOT / "upstream/records.parquet", columns=cols)
    x = raw.query("mode=='cv' and arm=='Ridge' and policy=='Shared' and n1>=5 and n2>=5")
    assert not x.duplicated(["study", "row"]).any()
    assert x.J.isin([0, 1]).all() and x.J_sim.between(0, 1).all()
    hist = source("deep_rates").query("event=='J' and mode=='cv' and model=='ES'").set_index("study")
    out, groups = [], []
    for st in STUDIES:
        a = x[x.study == st]
        g = (a.groupby("family", as_index=False)
               .agg(records=("J","size"), predicted=("J_sim","mean"), observed=("J","mean")))
        assert len(a) == hist.loc[st,"records"] and len(g) == hist.loc[st,"families"]
        np.testing.assert_allclose([g.predicted.mean(),g.observed.mean()],
                                   hist.loc[st,["prob","observed"]].to_numpy(float), atol=1e-12)
        # Descriptive within-study quantile bins use forecasts only. No smoothing.
        g["tertile"] = 1 + pd.qcut(g.predicted, 3, labels=False)
        g["study"] = st
        groups.append(g[["study","family","records","tertile","predicted","observed"]])
        for rank, h in g.groupby("tertile"):
            out.append(dict(study=st, tertile=rank, families=len(h), records=h.records.sum(),
                            min_prediction=h.predicted.min(), max_prediction=h.predicted.max(),
                            predicted=h.predicted.mean(), observed=h.observed.mean()))
    b = pd.DataFrame(out)
    assert b.families.to_list() == [49,50,49,22,21,21,10,10,10] and b.records.sum() == 257
    b.to_csv(T / "fig2c_bins.csv", index=False)
    fam = pd.concat(groups, ignore_index=True)
    fam.to_csv(T / "fig2c_families.csv", index=False)
    return b, fam


def zero(ax):
    ax.axhline(0, color="#666666", lw=.65, ls=(0, (3, 3)), zorder=0)


def interval(ax, x, m, lo, hi, color, marker):
    ax.errorbar(x, m, yerr=[[m-lo],[hi-m]], fmt=marker, ms=3.65, color=color,
                markeredgewidth=.8, capsize=2.2, elinewidth=.85, zorder=5, clip_on=False)


def figure2(t=None):
    js.setup()
    fig = plt.figure(figsize=(7.1, 5.22))
    a = fig.add_axes([.082,.585,.28,.337])
    b = fig.add_axes([.455,.585,.226,.337])
    zoom = fig.add_axes([.779,.585,.21,.337])
    c = fig.add_axes([.088,.095,.293,.398])
    d = fig.add_axes([.461,.095,.528,.398])
    for ax, lab, off in [(a,"a",-.275),(b,"b",-.278),(c,"c",-.275),(d,"d",-.118)]:
        js.panel(ax, lab, x=off, y=1.023)
    legend = [Line2D([], [], marker=m, lw=0, color=k, label=n, ms=4.3)
              for m,k,n in zip(SHAPES,COLORS,STUDIES)]
    fig.legend(handles=legend, ncol=3, loc="lower center", bbox_to_anchor=(.52,.965),
               markerscale=1, columnspacing=2, handlelength=1.2, borderpad=0, fontsize=7.6)
    control = source("pairs_strata")
    assert len(control) == 13 and (control.exact_size_true>0).all() and (control.exact_size_wrong<0).all()
    obs, estimates = distances()
    bins, fam = calibration()
    scores = source("rna_differences").query("mode=='cv' and metric=='brier'")
    for ax in [a,b,zoom,d]:
        zero(ax)
    c.plot([.25,1],[.25,1],lw=.7,color="#666666",ls=(0,(3,3)),zorder=0)
    rng = np.random.default_rng(9311)  # purely horizontal display jitter for panel b
    for i, (st, color, marker) in enumerate(zip(STUDIES, COLORS, SHAPES)):
        strata = control[control.study == st].sort_values("exact_size_true")
        # Offset coincident horizontal positions slightly for adjacent strata.
        delta = np.linspace(-.085,.085,len(strata)) if len(strata)>1 else [0.]
        for dx, row in zip(delta,strata.itertuples()):
            a.plot([0+dx,1+dx], [row.exact_size_true,row.exact_size_wrong], color=color,
                   lw=.8, marker=marker, ms=3.5, mew=.25, alpha=.88)
        vals = obs.loc[obs.study == st,"D"].to_numpy()
        b.scatter(i+rng.uniform(-.345,.345,len(vals)), vals, color=color, marker="o",
                  alpha=.28, s=4.7, linewidths=0, zorder=2)
        r = estimates.loc[st]
        interval(b, i, r.fine_D, r.fine_D_lo, r.fine_D_hi, js.BLACK, "D")
        for j, val in enumerate(("fine_D","fine_residual","coarse_residual")):
            interval(zoom, j+(i-1)*.21, r[val], r[val+"_lo"], r[val+"_hi"], color, marker)
        q = bins[bins.study == st]
        c.plot(q.predicted, q.observed, color=color, marker=marker, mew=.25, ms=4.2, lw=1.05)
        rug = fam[fam.study == st]
        c.plot(rug.predicted, np.full(len(rug),.266+i*.017), marker="|", lw=0,
               color=color, ms=3.1, mew=.48, alpha=.62)
        for j, contrast in enumerate(["ES-EI","ES-PS","ES-D"]):
            row = scores[(scores.study == st) & (scores.contrast == contrast)].iloc[0]
            interval(d, j+(i-1)*.185, -row.delta, -row.hi, -row.lo, color, marker)
    a.set(xticks=[0,1],xticklabels=["Sister wells","Matched swap"], xlim=(-.30,1.30),
          ylim=(-3.88,1.06), yticks=[-3,-2,-1,0,1], ylabel="Independent − shared NLL (nats)")
    b.set(xticks=range(3),xticklabels=STUDIES, xlim=(-.52,2.52), ylim=(-1.12,2.13),
          yticks=[-1,0,1,2], ylabel="Corrected distance, $D$")
    b.tick_params(axis='x', labelsize=6.85)
    zoom.set(xticks=range(3),xticklabels=["Fine","Adjusted","Grouped"], xlim=(-.52,2.52),
             ylim=(-.015,.335),yticks=[0,.1,.2,.3],ylabel="Mean $D$")
    zoom.tick_params(axis='x',labelsize=6.85)
    c.set(xlim=(.25,1.0),ylim=(.25,1.0),xticks=[.3,.5,.7,.9,1],
          yticks=[.3,.5,.7,.9,1],xlabel="Predicted probability of $J$",ylabel="Observed frequency of $J$")
    d.set(xticks=range(3),xticklabels=["Independent RNA","Shared population","Depth only"],
          xlim=(-.46,2.46),ylim=(-.023,.145),yticks=[-.02,0,.04,.08,.12],
          ylabel="Brier score reduction for $J$",xlabel="Reference model")
    js.save(fig, ROOT / "figures/fig2")
    plt.close(fig)


def main():
    figure2()


if __name__ == "__main__":
    main()

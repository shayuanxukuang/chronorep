"""Figure 7 from saved GSE134242 counts, diagnostics and transfer draws."""
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

R = Path(__file__).resolve().parent
sys.path.insert(0, str(R.parent))
import journal_style as js

js.setup()
obs = pd.read_csv(R / "observations.csv").merge(
    pd.read_csv(R / "data/overlap.csv", dtype={"components": str}),
    on="family", validate="one_to_one")
p = obs.loc[obs.minimum >= 5, ["family", "components", "n", "m", "x", "y", "U", "J"]].copy()
p["E2_HSC_pct"] = 100 * p.x / p.n
p["E3_HSC_pct"] = 100 * p.y / p.m
p["cells"] = p.n + p.m
p["tag241"] = p.components.map(lambda v: "241" in v.split("|"))
p["tie"] = (2*p.x == p.n) | (2*p.y == p.m)
p["discordant"] = ((2*p.x-p.n) * (2*p.y-p.m)) < 0
assert (len(p), p.tie.sum(), p.discordant.sum(), p.tag241.sum()) == (16, 2, 4, 7)
assert ((p.U == 1) == ~p.tie).all() and ((p.J == 1) == (~p.discordant & ~p.tie)).all()
assert p.loc[p.discordant, "tag241"].all()
assert np.isclose(round((p.E2_HSC_pct-p.E3_HSC_pct).mean(), 1), 12.8)
p.sort_values("family").to_csv(R.parent / "tables" / "fig7a_codes.csv", index=False)

fig = plt.figure(figsize=(7.1, 4.20))
def panel(x, y, w, h, letter):
    ax = fig.add_axes([x, y, w, h])
    js.panel(ax, letter, x=-.068/w, y=1.035)
    return ax

def reference(ax):
    ax.axhline(0, color="#666666", ls="--", lw=.65, zorder=0)

a = panel(.078, .155, .438, .438*7.1/4.20, "a")
a.set(xlim=(-2, 104), ylim=(-2, 104), xticks=[0, 25, 50, 75, 100],
      yticks=[0, 25, 50, 75, 100], xlabel="E2 HSC fraction (%)", ylabel="E3 HSC fraction (%)")
a.set_aspect("equal")
a.plot([0, 100], [0, 100], color="#AAAAAA", lw=.65, zorder=0)
a.axvline(50, color="#666666", ls="--", lw=.65, zorder=0)
a.axhline(50, color="#666666", ls="--", lw=.65, zorder=0)

def area(total):
    # The two capture totals span two orders of magnitude.
    return .81 * np.sqrt(total)

for rec in p.sort_values("cells", ascending=False).itertuples():
    color = js.RED if rec.tag241 else "#CACACA"
    a.scatter(rec.E2_HSC_pct, rec.E3_HSC_pct, color=color, s=area(rec.cells),
              marker="o", edgecolors=js.BLACK, linewidths=.34, zorder=4)
    if rec.discordant:
        dx, dy = {"T342": (2, -9), "T034": (4, -1), "T051": (4, -1), "T053": (4, -3)}[rec.family]
        a.annotate(rec.family, (rec.E2_HSC_pct, rec.E3_HSC_pct), xytext=(dx, dy),
                   textcoords="offset points", fontsize=6.6, va="center", zorder=5)
# Show both exact ties at their true coordinates, without jitter.
for rec in p[p.tie].itertuples():
    a.annotate("", xy=(rec.E2_HSC_pct, rec.E3_HSC_pct), xytext=(76.8, 57.5),
               arrowprops=dict(arrowstyle="-", lw=.45, color=js.GRAY,
                               shrinkA=0, shrinkB=1.2), zorder=2)
a.text(78, 58, "E3 ties", ha="left", va="center", fontsize=6.6)
shift = (p.E2_HSC_pct-p.E3_HSC_pct).mean()
a.text(74, 6, f"Mean E2 − E3 = {shift:.1f} pp", fontsize=7,
       ha="center", va="center")
# A legend in the unoccupied upper-left quadrant leaves both axes unobscured.
handles = [Line2D([], [], ls="", marker="o", mec=js.BLACK, mew=.34, ms=4.9, mfc=c)
           for c in (js.RED, "#CACACA")]
l1 = a.legend(handles, ["Tag 241", "Other codes"], loc="upper left",
              bbox_to_anchor=(.018, .999), borderaxespad=0, handlelength=1.1)
a.add_artist(l1)
key = [50, 500, 4000]
l2 = a.legend([a.scatter([], [], s=area(v), facecolors="none", edgecolors=js.BLACK, lw=.48)
               for v in key], ["50", "500", "4,000"], title="Total cells",
              loc="upper left", bbox_to_anchor=(.022, .831), borderaxespad=0,
              handlelength=1.1, labelspacing=.5)
l2.set_alignment("left")

b = panel(.622, .586, .364, .319, "b")
reference(b)
s = pd.read_csv(R / "summary.csv").query(
    "model=='observed' and split=='family' and metric=='D'").set_index("minimum")
h = pd.read_csv(R / "margins.csv").query("metric=='D'").set_index("minimum")
for i, cut in enumerate([2, 5]):
    assert int(s.loc[cut, "n"]) == int(h.loc[cut, "n"]) == int((obs.minimum>=cut).sum())
    for j, (df, color, marker, label) in enumerate([
        (s, js.BLUE, "o", "Observed"), (h, js.GRAY, "s", "Common odds shift")]):
        q = df.loc[cut]
        b.errorbar(i+(j-.5)*.30, q["mean"], yerr=[[q["mean"]-q.lo], [q.hi-q["mean"]]],
                   fmt=marker, markerfacecolor=color if j==0 else "white",
                   color=color, markersize=4.8, capsize=3, lw=1, capthick=.8,
                   label=label if i==0 else None)
b.set(xlim=(-.53, 1.53), xticks=[0, 1], xticklabels=["≥2  (23 codes)", "≥5  (16 codes)"],
      xlabel="Cells per recipient", ylabel="Mean corrected distance, D",
      ylim=(-.044, .146), yticks=[-.04, 0, .04, .08, .12])
b.legend(loc="upper center", ncol=2, handlelength=1.1, columnspacing=1.5, borderaxespad=.25, fontsize=6.65)

c = panel(.622, .105, .364, .290, "c")
reference(c)
q = pd.read_csv(R / "sensitivity.csv").query("cut==5").set_index("rule")
z = 100 * np.array([q.loc["all","gap"], q.loc["all","purged_gap"],
                    q.loc["omit_241","gap"], q.loc["single","gap"]])
counts = q.loc[["all","all","omit_241","single"], "resolved"].astype(int).to_numpy()
assert counts.tolist() == [14, 14, 8, 6]
labels = ["All", "Purged fit", "Omit tag 241", "Single tag"]
c.bar(np.arange(4), z, width=.54, color=[js.RED if v>0 else js.BLUE for v in z],
      edgecolor=js.BLACK, linewidth=.45, zorder=2)
c.tick_params(axis="x",labelsize=6.7)
c.set(xticks=range(4), xticklabels=[f"{n}\n({k})" for n,k in zip(labels,counts)],
      ylabel="S | U bias (percentage points)", xlim=(-.55,3.55), ylim=(-6.5,26),
      yticks=[-5,0,5,10,15,20,25])

js.save(fig, R / "fig_recipients")
plt.close(fig)
fig=plt.figure(figsize=(4.6,2.75))
d=fig.add_axes([.175,.159,.80,.80])
reference(d)
t = pd.read_csv(R.parent / "transfer/contrasts.csv").query("metric=='nll'").set_index("reference")
draws = pd.read_csv(R.parent / "transfer/resamples.csv")
assert len(draws)==300
for i,key in enumerate(["frozen_shared","frozen_half","population_half"]):
    contrast = t.loc[key]
    delta = draws.shrink_half_nll - draws[key+"_nll"]
    assert np.allclose(np.quantile(delta, [.025,.975]), [contrast.q025, contrast.q975])
    # A fixed sequence offsets points horizontally only. No resampling is done here.
    jitter = .36 * ((np.arange(len(delta)) * .61803398875) % 1.0 - .5)
    d.scatter(i+jitter, delta, color=js.BLUE, edgecolors="none", s=4, alpha=.22, zorder=1)
    d.errorbar(i, contrast.point, yerr=[[contrast.point-contrast.q025],
               [contrast.q975-contrast.point]], color=js.BLACK, lw=1, capsize=3,
               capthick=.85, fmt="D", markersize=3.9, zorder=3)
d.set(xlim=(-.47,2.47), xticks=[0,1,2], xticklabels=["Frozen\nshared","Frozen\nhalf","Local population\nhalf"],
      ylim=(-4.15,1.65), yticks=[-4,-3,-2,-1,0,1],
      ylabel="Δ NLL (nats per code)")
js.save(fig, R.parent / "transfer/fig_proxy")
plt.close(fig)

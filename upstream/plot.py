"""Figure 4. Show saved contrasts and their original confidence intervals."""
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

U = Path(__file__).resolve().parent
sys.path.insert(0, str(U.parent))
import journal_style as js

js.setup()
arms = ["Ridge", "MLP", "CoSpar", "LineageOT", "KNN"]
labels = ["Ridge", "MLP", "CoSpar-\nderived", "LineageOT-\nderived", "kNN"]
studies = {"CellTag": (js.GRAY, "o"), "LARRY": (js.BLUE, "s"), "STRACK": (js.RED, "^")}
paired = pd.read_csv(U / "paired.csv").query(
    "setting=='Within' and aggregation=='family_equal' and scope=='all' "
    "and reference=='Ridge' and metric in ['composition','J_brier']"
).set_index(["study", "arm", "metric"], verify_integrity=True)
scores = pd.read_csv(U / "summary.csv")
conditional = scores.query(
    "setting=='Within' and aggregation=='family_equal' and scope=='conditional_deep' and metric=='SU_gap'"
).set_index(["study", "arm"], verify_integrity=True)
deep = scores.query(
    "setting in ['Transfer','Shrink-half'] and aggregation=='origin_equal' and scope=='deep' and metric=='J_gap'"
).set_index(["study", "arm", "setting"], verify_integrity=True)
change = pd.read_csv(U / "adaptation.csv").query(
    "aggregation=='origin_equal' and metric=='nll'"
).set_index(["study", "arm"], verify_integrity=True)
draws = pd.read_csv(U / "by_draw.csv").query(
    "aggregation=='origin_equal' and setting in ['Transfer','Shrink-half']"
)
assert (len(paired), len(conditional), len(change), len(deep)) == (24, 15, 10, 20)
assert conditional.groupby("study").families.first().to_dict() == {"CellTag": 118, "LARRY": 60, "STRACK": 25}
assert deep.groupby("study").families.first().to_dict() == {"LARRY": 64, "STRACK": 30}

fig = plt.figure(figsize=(7.12, 5.30))

def panel(x, y, w, h, label, ylabel, limits, ticks, ref=True):
    ax = fig.add_axes([x, y, w, h])
    js.panel(ax, label, x=-.068/w, y=1.02)
    xt = np.arange(0 if ref else 1, 5)
    ax.set(xlim=(xt[0]-.51, 4.51), ylim=limits, ylabel=ylabel, yticks=ticks)
    short = label in "abc"
    ax.set_xticks(xt, [labels[i] for i in xt], rotation=46 if short else 0, fontsize=6.7 if short else 7.15,
                  ha="right" if short else "center", rotation_mode="anchor")
    ax.axhline(0, color="#666666", ls="--", lw=.65, zorder=0)
    return ax

a = panel(.080, .622, .240, .297, "a", "Composition error difference", (-.066, .099),
          [-.05, 0, .05], False)
b = panel(.415, .622, .240, .297, "b", "J Brier difference (×1,000)",
          (-11.7, 11.7), [-10, -5, 0, 5, 10], False)
c = panel(.747, .622, .240, .297, "c", "S | U bias (percentage points)",
          (-2, 41), [0, 10, 20, 30, 40])
d = panel(.080, .085, .405, .298, "d", "Δ NLL (nats per family)",
          (-.855, .055), [-.8, -.6, -.4, -.2, 0])
e = panel(.583, .085, .404, .298, "e", "J bias (percentage points)",
          (-12, 26), [-10, 0, 10, 20])

def interval(ax, x, row, field, color, marker, scale=1.):
    value = row[field]
    ax.errorbar(x, value*scale, yerr=np.array([[value-row.low],[row.high-value]])*scale,
                fmt=marker, color=color, markersize=4.0 if marker == "^" else 3.5,
                capsize=1.8, capthick=.68, lw=.82, markeredgewidth=.68, zorder=3)

for j, (study, (color, marker)) in enumerate(studies.items()):
    for i, arm in enumerate(arms):
        if i:
            for ax, measure, scale in [(a, "composition", 1), (b, "J_brier", 1000)]:
                interval(ax, i+(j-1)*.235, paired.loc[study, arm, measure],
                         "difference", color, marker, scale)
        interval(c, i+(j-1)*.236, conditional.loc[study, arm], "mean", color, marker, 100)
        if study == "CellTag":
            continue
        # Each draw reuses the same held-out families and frozen comparison.
        rows = draws[(draws.study == study) & (draws.arm == arm)]
        base = rows.loc[rows.setting == "Transfer", "nll"].item()
        delta = rows.query("setting=='Shrink-half'").sort_values("seed").nll.to_numpy() - base
        mean = change.loc[study, arm]
        assert len(delta) == 10 and np.isclose(delta.mean(), mean.shrink_minus_shared)
        x = i+(j-1.5)*.415
        offset = np.array([-.5, .05, .4, -.15, .5, -.25, .25, -.4, .15, -.05])
        d.scatter(x-.08+.19*offset, delta, s=7, color=color, marker=marker,
                  edgecolors="none", alpha=.45, zorder=1)
        interval(d, x+.095, mean, "shrink_minus_shared", color, marker)
        # Each pair of endpoints refers to the same predictor and study.
        shared = 100*deep.loc[study, arm, "Transfer"]["mean"]
        calibrated = 100*deep.loc[study, arm, "Shrink-half"]["mean"]
        x0, x1 = x-.105, x+.105
        e.plot([x0, x1], [shared, calibrated], color=color, lw=.95, zorder=1)
        for xx, bias, face in [(x0, shared, "white"), (x1, calibrated, color)]:
            e.plot(xx, bias, marker=marker, markerfacecolor=face, markeredgecolor=color,
                   markeredgewidth=.95, markersize=4.6 if marker=="^" else 4.05, zorder=3)

fig.legend([Line2D([], [], ls="", marker=m, color=color, markersize=4.5) for color,m in studies.values()],
           list(studies), loc="upper center", ncol=3, bbox_to_anchor=(.535, 1.02),
           borderpad=0, handlelength=1, columnspacing=2.4, fontsize=7.6)
for ax, proxies, names in [
    (d, [Line2D([], [], ls="", marker="o", markeredgewidth=0, color="#999999", markersize=3.1),
         Line2D([], [], ls="", marker="o", color=js.BLACK, markersize=3.9)],
     ["Calibration draw", "Mean with 95% interval"]),
    (e, [Line2D([], [], ls="", marker="o", markerfacecolor=face, color=js.BLACK, markersize=4.2)
         for face in ("white", js.BLACK)], ["Frozen shared", "Shrink-half"])]:
    ax.legend(proxies, names, loc="lower center", bbox_to_anchor=(.51, 1.021), ncol=2,
              borderpad=0, borderaxespad=0, handlelength=1.1, columnspacing=1.35)
js.save(fig, U / "fig_upstream")
plt.close(fig)

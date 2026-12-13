"""Figure 6. Evaluate additional budgets on frozen out-of-fold ranks only.

The 20% estimates and intervals are the archived primary analysis.
The additional budget curves are descriptive. No fitting or resampling occurs.
"""
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import journal_style as js

TASKS = [("CellTag", "D5"), ("LARRY", "D4"), ("STRACK", "WT")]
METHODS = {
    "Random": ("Chance", js.GRAY, (0, (1.1, 1.3)), "o"),
    "SizeLogit": ("Size", js.PURPLE, (0, (3, 1.5)), "^"),
    "Recovery": ("Recovery", js.GREEN, (0, (4, 1.6)), "s"),
    "Direct": ("Direct", js.RED, (0, (5, 1.5, 1, 1.5)), "v"),
    "Marginal": ("Shared", js.GRAY, (0, (3, 1)), "D"),
    "Oracle": ("Known totals", js.BLACK, "-", "D"),
}


def cumulative(score, y, paired, budgets):
    """Linearly allocate the tied score group at each fractional cutoff."""
    _, group = np.unique(-score, return_inverse=True)
    group = group.ravel()
    n = np.bincount(group)
    x = np.r_[0, n.cumsum()]
    def weight(values):
        total = np.r_[0, np.bincount(group, weights=values).cumsum()]
        return np.interp(budgets, x, total)
    np.testing.assert_allclose(weight(np.ones(len(y))), budgets)
    return weight(y), weight(paired)


def source_table():
    frozen = pd.read_csv(HERE/"predictions.csv.gz", dtype={"origin":str},
                         float_precision="round_trip")
    scores = pd.read_csv(HERE/"scores.csv").set_index(["study","occasion","method"])
    rows = []
    for study, occasion in TASKS:
        g = frozen.query("study==@study and occasion==@occasion")
        n = len(g)
        assert g.family.nunique() == n and g.fold.nunique() == 5
        y = g.J.to_numpy(dtype=float)
        paired = g.paired.to_numpy(dtype=float)
        np.testing.assert_array_equal(g.Oracle.to_numpy()>0, paired > 0)
        assert (y <= paired).all()
        # Pool held-out predictions across folds exactly as in score.py.
        # Add the exact exhaustion point where it falls in the requested range.
        cut = 100 * paired.mean()
        pct = np.arange(5., 50.001, .25)
        if 5 <= cut <= 50:
            pct = np.unique(np.r_[pct, cut])
        k = n * (pct / 100)
        for method in METHODS:
            z = np.zeros(n) if method == "Random" else g[method].to_numpy()
            assert np.isfinite(z).all()
            hits, recovered = cumulative(z, y, paired, k)
            rate = hits / k
            lift = rate / y.mean()
            if method == "Oracle":
                exhausted = pct >= cut
                np.testing.assert_allclose(hits[exhausted], y.sum())
                np.testing.assert_allclose(lift[exhausted], 100 / pct[exhausted])
            point = scores.loc[(study, occasion, method)]
            assert (n, int(paired.sum()), int(y.sum())) == (point.families, point.paired, point.hits)
            ix = np.flatnonzero(pct == 20).item()
            np.testing.assert_allclose([k[ix], rate[ix], lift[ix]],
                                       [point.cost, point.hit, point.lift], atol=1e-12, rtol=0)
            rows.append(pd.DataFrame(dict(
                study=study, occasion=occasion, method=method, families=n, paired=int(paired.sum()),
                hits=int(y.sum()), prevalence=y.mean(), recovery_percent=cut, budget_percent=pct,
                selected_weight=k, selected_paired_weight=recovered, selected_hit_weight=hits,
                hit=rate, lift=lift)))
    out = pd.concat(rows, ignore_index=True)
    assert len(out.query("budget_percent==20")) == len(TASKS) * len(METHODS)
    dest = HERE.parent/"tables"/"fig6_budget_curves.csv"
    dest.parent.mkdir(exist_ok=True)
    out.to_csv(dest, index=False, lineterminator="\n")
    print(f"Figure 6: {len(out)} plotted values. All 18 rates and lifts match the archived 20% estimates.")
    return out


DISPLAY = dict(METHODS)
DISPLAY.pop("SizeLogit")
DISPLAY["MarginalHalf"] = ("Half", js.BLUE, "-", "o")

def top_row(fig, source):
    axes = [fig.add_axes([.084+.308*j,.533,.267,.338]) for j in range(3)]
    js.panel(axes[0], "a", x=-.30, y=1.07)
    for j, ((study, occasion), title, ax) in enumerate(zip(
            TASKS, ["CellTag day 5", "LARRY day 4", "STRACK WT"], axes)):
        g = source.query("study==@study and occasion==@occasion")
        cutoff = g.recovery_percent.iloc[0]
        ax.axvline(20, color="#666666", lw=.65, ls="--", zorder=0)
        for name, (label, color, style, sym) in DISPLAY.items():
            h = g[g.method == name]
            ax.plot(h.budget_percent, h.lift, color=color, ls=style,
                    lw=1.1 if name in ("Oracle", "MarginalHalf") else .95,
                    label=label, solid_capstyle="round")
        if cutoff >= 5:
            ax.plot(cutoff, 100/cutoff, marker="D", ls="none", ms=3.7, color=js.BLACK)
        ax.set_title(title, pad=5)
        ax.set_xbound(5, 50)
        ax.set_xticks([5,10,20,30,40,50])
        ax.set_yscale("log", base=2)
        ax.set_ylim(.7, 22)
        ax.set_yticks([1,2,4,8,16], ["1","2","4","8","16"])
        ax.minorticks_off()
    axes[0].set_ylabel("Hit rate / population rate")
    axes[1].set_xlabel("Selected fraction of early families (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.52,.948),
               ncol=len(DISPLAY), handlelength=2.4, columnspacing=1.6, borderaxespad=.1)


def paired_panels(fig):
    paired = pd.read_csv(HERE.parent/"screen_half/paired.csv").set_index(["study","occasion","reference"])
    left = fig.add_axes([.084,.093,.495,.245])
    right = fig.add_axes([.708,.093,.26,.245])
    for ax, label, refs, step in [
            (left, "b", ["Random","Recovery","Direct","Marginal"], .155),
            (right,"c", ["Oracle"], 0.)]:
        js.panel(ax,label,x=-.08/ax.get_position().width,y=1.09)
        ax.axhline(0, color="#666666", lw=.65, ls="--", zorder=0)
        for i, ref in enumerate(refs):
            title, color, _, sym = METHODS[ref]
            h = paired.loc[[(s, t, ref) for s,t in TASKS]]
            x = np.arange(3) + (i-(len(refs)-1)/2)*step
            ax.errorbar(x, 100*h.hit_delta, yerr=[100*(h.hit_delta-h.lo), 100*(h.hi-h.hit_delta)],
                        ls="none", color=color, marker=sym, ms=3.6, mew=.65,
                        capsize=2, elinewidth=.9, label=title)
        ax.set_xticks(np.arange(3), [k for k, t in TASKS])
        ax.set_xlim(-.49, 2.49)
        ax.set_ylabel("Half − reference (pp)")
        ax.legend(loc="lower center", bbox_to_anchor=(.5,1.03),
                  ncol=len(refs), columnspacing=1.15, handlelength=1.2, borderaxespad=.05)
    left.set(ylim=(-8.5,11), yticks=[-8,-4,0,4,8])
    right.set(ylim=(-42,3), yticks=[-40,-30,-20,-10,0])


def main():
    js.setup()
    old=source_table()
    new=pd.read_csv(HERE.parent/"screen_half/curves.csv")
    assert len(new)==545 and set(new.method)=={"MarginalHalf"}
    source=pd.concat([old,new],ignore_index=True)
    fig = plt.figure(figsize=(7.1, 4.63))
    top_row(fig, source)
    paired_panels(fig)
    js.save(fig, HERE/"fig_pre")
    plt.close(fig)


if __name__ == "__main__":
    main()
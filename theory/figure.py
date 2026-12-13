"""Render Figure 5 from the locked phase grid and predictive score intervals."""
from pathlib import Path
import argparse
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import journal_style as js

STUDIES = {"LARRY": (js.BLUE, "s"), "STRACK": (js.RED, "^")}
BUDGETS = [8, 16, 32, 64, 128]


def bounds(x):
    """Geometric midpoint boundaries preserve log depth and concentration coordinates."""
    lx = np.log(x)
    return np.exp(np.r_[1.5*lx[0] - .5*lx[1], .5*(lx[1:]+lx[:-1]), 1.5*lx[-1] - .5*lx[-2]])


def phase_map(fig, grid, observed):
    # Only the five tested budgets lie on the sequential scale.
    # Unresolved settings occupy a separate gray key.
    colors = ["#f5faff", "#dbe9f6", "#b9d5ee", "#8dbce3", "#639dce"]
    unresolved = "#e5e5e5"
    cmap = ListedColormap(colors)
    cmap.set_bad(unresolved)
    norm = BoundaryNorm(np.arange(6) - .5, cmap.N)
    x = np.sort(grid.depth.unique())
    y = np.sort(grid.alpha.unique())
    assert len(grid) == 144 and grid.resolved.sum() == 118
    assert set(grid.m_star.dropna()) == set(BUDGETS)
    for panel, (w, group) in enumerate(grid.groupby("w")):
        row, col = divmod(panel, 3)
        ax = fig.add_axes([.087 + .264*col, .728 - .286*row, .229, .218])
        if not panel:
            js.panel(ax, "a", x=-.365, y=1.045)
        ax.set_xscale("log")
        ax.set_yscale("log")
        tab = group.pivot(index="alpha", columns="depth", values="m_star").loc[y, x]
        arr = np.where(np.isfinite(tab), np.searchsorted(BUDGETS, tab), np.nan)
        mesh = ax.pcolormesh(bounds(x), bounds(y), arr, cmap=cmap, norm=norm,
                             edgecolors="white", linewidth=.48, antialiased=True)
        for i, alpha in enumerate(y):
            for k, depth in enumerate(x):
                val = tab.loc[alpha, depth]
                ax.text(depth, alpha, str(int(val)) if np.isfinite(val) else "–",
                        ha="center", va="center", fontsize=7.4)
        for r in observed.loc[observed.w_panel == w].itertuples():
            color, sym = STUDIES[r.study]
            ax.plot(r.depth, r.alpha, marker=sym, color=color, mec=js.BLACK,
                    mew=.45, ms=4.0, ls="none", zorder=5)
        ax.set_xticks(x, [f"{v:g}" for v in x])
        ax.set_yticks(y, [f"{v:g}" for v in y])
        ax.tick_params(labelleft=(col == 0), labelbottom=(row == 1), pad=2)
        ax.minorticks_off()
        ax.set_title(f"$w$ = {w:.2f}", pad=4)
    fig.text(.015, .696, "Concentration, α", rotation=90, va="center", ha="center")
    fig.text(.465, .383, "Cells per well", ha="center", va="center")
    cax = fig.add_axes([.886, .655, .025, .24])
    cb = fig.colorbar(mesh, cax=cax, ticks=np.arange(5), drawedges=True)
    cb.ax.minorticks_off()
    cb.set_ticklabels([str(b) for b in BUDGETS])
    cb.dividers.set_color(js.GRAY)
    cb.dividers.set_linewidth(.4)
    cb.outline.set_linewidth(.6)
    fig.text(.913, .913, "Families, m*", ha="center", va="bottom")
    key = [
        Line2D([], [], marker="s", markerfacecolor=unresolved, mec=js.GRAY,
               mew=.45, ls="none", ms=6, label="Unresolved"),
        *[Line2D([], [], marker=sym, color=color, mec=js.BLACK, mew=.45,
                 ls="none", ms=4.0, label=name) for name, (color, sym) in STUDIES.items()]
    ]
    fig.legend(handles=key, loc="upper left", bbox_to_anchor=(.865, .625),
               labelspacing=1.15, handlelength=1, borderaxespad=0)


def curve(ax, s, x, color, marker, label=None):
    ax.errorbar(x, s.delta, yerr=[s.delta-s.lo, s.hi-s.delta],
                color=color, marker=marker, ms=3.8, mec=color, mew=.65, lw=1.1,
                capsize=2.1, elinewidth=.8, label=label)


def main(folder, out):
    js.setup()
    phase = pd.read_csv(folder/"phase.csv")
    score = pd.read_csv(folder/"scores.csv")
    observed = pd.read_csv(HERE/"markers.csv").query("regime=='point'")
    fig = plt.figure(figsize=(7.1, 5.64))
    phase_map(fig, phase[phase.design == "grid"], observed)
    left = fig.add_axes([.087,.070,.368,.228])
    right = fig.add_axes([.597,.070,.37,.228])
    for ax, label in zip((left, right), "bc"):
        js.panel(ax, label, x=-.227, y=1.04)
        ax.axhline(0, color="#666666", lw=.65, ls="--", zorder=0)
        ax.set_ylabel("ΔNLL (nats per family)")
        ax.set_xscale("log")
    ex = score.query("design=='grid' and alpha==1 and w==.9 and m==16").sort_values("depth")
    g=pd.read_csv(HERE.parent/"regularization/results/scores.csv").query(
        "design=='grid' and alpha==1 and w==.9 and m==16 and subset=='all'").sort_values("depth")
    np.testing.assert_allclose(g.mle_half,ex.delta)
    g=g.rename(columns={"beta_half":"delta","beta_half_lo":"lo","beta_half_hi":"hi"})
    curve(left, ex, ex.depth, js.BLACK, "o", "MLE")
    curve(left, g, g.depth, js.GREEN, "D", "Beta(2,2)")
    left.legend(loc="upper left", bbox_to_anchor=(.012,.844), handlelength=1.32, labelspacing=.2, fontsize=6.8)
    left.set_xticks(ex.depth, [str(int(x)) for x in ex.depth])
    left.set(xlim=(1.62, 62), ylim=(-.359,.533), yticks=[-.3,-.15,0,.15,.30,.45])
    left.set_xlabel("Cells per well")
    left.text(.05, .93, "m = 16, α = 1, w = 0.9", va="top", transform=left.transAxes,
              fontsize=7.4)
    for name, (color, marker) in STUDIES.items():
        s = score[score.design == name].sort_values("m")
        curve(right, s, s.m, color, marker, name)
    right.set_xticks(BUDGETS, [str(v) for v in BUDGETS])
    right.set(xlim=(6.7, 153), ylim=(-.052,.14), yticks=[-.04,0,.04,.08,.12])
    right.set_xlabel("Calibration families, m")
    for ax in (left, right):
        ax.minorticks_off()
    right.legend(loc="upper right", labelspacing=.32, handlelength=1.7)
    js.save(fig, out/"fig_info")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=HERE/"results")
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    main(args.results, args.out)
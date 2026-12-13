"""Plot predeclared crossover maps and two distinct simulation diagnostics."""
from pathlib import Path
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap

HERE = Path(__file__).resolve().parent
INK = "#182F46"
TEAL = "#007F79"
RUST = "#BF562F"
GRID = "#C5D3DB"

plt.rcParams.update({
    "font.family":"DejaVu Sans", "font.size":8.2, "text.color":INK, "axes.labelcolor":INK,
    "xtick.color":INK, "ytick.color":INK, "axes.edgecolor":INK, "axes.linewidth":.6,
    "axes.spines.top":False, "axes.spines.right":False, "pdf.fonttype":42,
    "xtick.major.width":.5, "ytick.major.width":.5, "xtick.major.size":2, "ytick.major.size":2,
    "mathtext.fontset":"dejavusans", "axes.unicode_minus":True,
})


def bounds(x):
    """Midpoints on the log scale, keeping nominal depths and alpha exact."""
    lx = np.log(x)
    return np.exp(np.r_[1.5*lx[0]-.5*lx[1], .5*(lx[1:]+lx[:-1]), 1.5*lx[-1]-.5*lx[-2]])


def main(folder, out):
    score = pd.read_csv(folder/"scores.csv")
    phase = pd.read_csv(folder/"phase.csv")
    grid = phase[phase.design=="grid"]
    markers = pd.read_csv(HERE/"markers.csv").query("regime=='point'")
    colors = ["#075755","#118277","#86C4B8","#BCDFD6","#E6F3EF","#E5E9ED"]
    cmap = ListedColormap(colors)
    codes = {8:0, 16:1, 32:2, 64:3, 128:4, -1:5}
    fig = plt.figure(figsize=(6.5, 6.35), facecolor="white")
    fig.text(.009, .973, "A", weight="bold", fontsize=12)
    fig.text(.054, .973, "Smallest supported calibration budget", weight="bold", fontsize=10)
    fig.text(.99, .974, "—  Unresolved through 128", ha="right", fontsize=7.8)
    y = np.sort(grid.alpha.unique())
    x = np.sort(grid.depth.unique())
    for j, (w, group) in enumerate(grid.groupby("w")):
        row, col = divmod(j, 3)
        ax = fig.add_axes([.095+.305*col,.694-.255*row,.28,.213])
        ax.set_xscale("log")
        ax.set_yscale("log")
        tab = group.pivot(index="alpha", columns="depth", values="m_star").loc[y,x].fillna(-1)
        arr = np.vectorize(codes.get)(tab.to_numpy())
        ax.pcolormesh(bounds(x), bounds(y), arr, cmap=cmap, vmin=-.5, vmax=5.5,
                      edgecolors="white", linewidth=.8, antialiased=True)
        for i, alpha in enumerate(y):
            for k, depth in enumerate(x):
                val = tab.loc[alpha, depth]
                ax.text(depth, alpha, str(int(val)) if val>0 else "—", ha="center", va="center",
                        color="white" if arr[i,k]<2 else INK, fontsize=8.1)
        marked = markers[markers.w_panel==w]
        for marker in marked.itertuples():
            ax.scatter(marker.depth, marker.alpha, zorder=5, s=25,
                       marker="D" if marker.study=="LARRY" else "o",
                       facecolor=RUST, edgecolor="white", linewidth=.8)
        ax.set_xticks(x, [f"{v:g}" for v in x] if row else [])
        ax.set_yticks(y, [f"{v:g}" for v in y] if col==0 else [])
        ax.tick_params(which="both", length=0, pad=2)
        ax.minorticks_off()
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(f"True $w={w:.2f}$", fontsize=8.5, pad=3)
    fig.text(.015,.675,"Concentration $\\alpha$", ha="center", va="center", rotation=90,fontsize=8.5)
    fig.text(.54,.393,"Captured counts per well", ha="center",fontsize=8.5)
    fig.text(.109,.359, "At $m=16$", ha="left", fontsize=8.1)
    fig.text(.334,.359, "◆  LARRY  (5.41, 0.71)           ●  STRACK  (2.30, 3.14)",
             ha="left", color=RUST, fontsize=8.1, weight="bold")
    fig.add_artist(plt.Line2D([.015,.99],[.337,.337],transform=fig.transFigure,color=GRID,lw=.6))
    for label, xpos, title in [("B",.009,"Depth and predictive loss"),("C",.506,"Resampled designs")]:
        fig.text(xpos,.299,label,weight="bold",fontsize=12)
        fig.text(xpos+.045,.3,title,weight="bold",fontsize=9.6)
    left = fig.add_axes([.10,.081,.36,.176])
    right = fig.add_axes([.597,.081,.38,.176])
    for ax in (left,right):
        ax.set_axisbelow(True)
        ax.grid(axis="y",color=GRID,lw=.45)
        ax.axhline(0,color=INK,lw=.75,ls=(0,(4,3)))
        ax.set_ylabel("NLL difference (nats)",fontsize=8)
        ax.tick_params(axis="both",labelsize=7.6,pad=2)
    def curve(ax, x, g, color, marker, label=None):
        ax.errorbar(x, g.delta, yerr=[g.delta-g.lo, g.hi-g.delta],
                    color=color, marker=marker, ms=4, lw=1.3, capsize=2., elinewidth=.9, label=label)
    ex = score.query("design=='grid' and alpha==1 and w==.9 and m==16").sort_values("depth")
    curve(left, np.arange(4), ex, TEAL, "o")
    left.set_xticks(np.arange(4), [2,5,15,50])
    left.set(xlim=(-.25,3.25),ylim=(-.22,.54),yticks=[-.2,0,.2,.4])
    left.set_xlabel("Counts per well")
    left.text(.045,.93,"$m=16$, $\\alpha=1$\nTrue $w=0.90$",va="top",transform=left.transAxes,
              linespacing=1.35,fontsize=8,bbox=dict(fc="white",ec="none",pad=1))
    for j,(name, color, marker) in enumerate([("LARRY",TEAL,"o"),("STRACK",RUST,"s")]):
        s = score[score.design==name].sort_values("m")
        curve(right, np.arange(5)+(.035 if j else -.035), s, color, marker, name)
    right.set_xticks(np.arange(5),[8,16,32,64,128])
    right.set(xlim=(-.3,4.3),ylim=(-.052,.145),yticks=[-.04,0,.04,.08,.12])
    right.set_xlabel("Calibration families")
    right.legend(loc="upper right",frameon=True,edgecolor="none",framealpha=1.,
                 fontsize=7.7,labelspacing=.3,borderpad=.25,handlelength=1.8)
    fig.savefig(out/"fig_info.pdf")
    fig.savefig(out/"fig_info.png", dpi=320)
    plt.close(fig)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=HERE/"results")
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    main(args.results,args.out)

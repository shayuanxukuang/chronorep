"""Render family-weighted pair rates and count outcomes from the archived tables."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib import colors
from matplotlib.patches import Rectangle

P = Path(__file__).resolve().parent
sys.path.insert(0, str(P.parent))
import journal_style as js

STUDIES = ["CellTag", "LARRY", "STRACK"]
COLORS = [js.GRAY, js.BLUE, js.RED]
SHAPES = ["o", "s", "^"]
EXAMPLES = [
    ("CellTag", "Mono", "Unk_3"), ("CellTag", "Mono", "Neutro"),
    ("LARRY", "Monocyte", "Neutrophil"), ("LARRY", "Undifferentiated", "Monocyte"),
    ("STRACK", "HSC", "MPP"), ("STRACK", "MPP", "Mk"),
]
SHORT = {"Undifferentiated":"Undiff.", "Neutrophil":"Neutro", "Monocyte":"Mono",
         "Basophil":"Baso", "Baso/Eos/Mast":"B/E/M", "Erythroid":"Ery", "Lymphoid":"Lym",
         "Ccr7_DC":"Ccr7 DC", "Unk_1":"Unk 1", "Unk_2":"Unk 2", "Unk_3":"Unk 3"}


def label(x):
    return SHORT.get(x, x)


def read(name):
    return pd.read_csv(P / (name + ".csv"))


def pairs_and_terms():
    h = read("pairs").query("minimum==2 and scope=='overall'").copy()
    totals = read("summary").query("minimum==2 and scope=='overall'").set_index("study")
    labels = pd.read_csv(P.parent / "tables/history_labels.csv")
    out = []
    rows = []
    for st in STUDIES:
        order = labels.loc[labels.study == st, "fine"].tolist()
        q = h[h.study == st]
        ref = totals.loc[st]
        assert len(q) == len(order)*(len(order)-1)//2
        assert q.discordant.sum() == ref.discordant_records
        np.testing.assert_allclose(q.pair_rate.sum(), ref.discord)
        np.testing.assert_allclose(q.signed_D.sum(), ref.D)
        # The i,j cell combines either possible orientation of the two leaders.
        a = np.full((len(order)-1,len(order)-1), np.nan)
        for row in q.itertuples():
            i, j = sorted([order.index(row.left), order.index(row.right)])
            assert i<j and np.isnan(a[j-1,i])
            a[j-1,i] = 100*row.pair_rate
            rows.append(dict(study=st, x=order[i], y=order[j], records_with_U=ref.unique_records,
                             families_with_U=ref.unique_families,
                             discordant_records=row.discordant, family_weighted_percent=a[j-1,i]))
        assert np.isfinite(a).sum() == len(q)
        out.append((order,a,ref))
    assert len(rows) == 174
    pd.DataFrame(rows).to_csv(P.parent / "tables/fig3a_matrix.csv", index=False)
    return out, h


def main():
    js.setup()
    matrix, pair = pairs_and_terms()
    fig=plt.figure(figsize=(7.1,5.25))
    axes=[fig.add_axes([x,.627,.239,.323]) for x in [.085,.421,.755]]
    js.panel(axes[0],"a",x=-.34,y=1.038)
    # The first class has no lower-triangle row; the last has no column.
    # Lighter nonzero percentages remain visible with square-root intensity.
    cmap=colors.LinearSegmentedColormap.from_list("pair",["#e8edf1","#96c8e2",js.BLUE,"#00365a"])
    norm=colors.PowerNorm(.5,vmin=0,vmax=16)
    for ax,st,(order,vals,tot) in zip(axes,STUDIES,matrix):
        n=len(order)-1
        mesh=ax.pcolormesh(vals, cmap=cmap, norm=norm, edgecolors="white", lw=.38)
        ax.set(xlim=(0,n),ylim=(n,0),xticks=np.arange(n)+.5,yticks=np.arange(n)+.5)
        ax.set_xticklabels([label(k) for k in order[:-1]], rotation=60, ha="right",
                           va="top", rotation_mode="anchor")
        ax.set_yticklabels([label(k) for k in order[1:]])
        ax.tick_params(labelsize=6.35, length=2.1, pad=1.6, width=.55)
        ax.set_title(f"{st}  (n = {int(tot.unique_records)})", pad=5.5)
        for s,l,r in EXAMPLES:
            if s!=st:continue
            i,j=sorted([order.index(l),order.index(r)])
            ax.add_patch(Rectangle((i,j-1),1,1,fill=False,ec=js.BLACK,lw=.72))
    cax=fig.add_axes([.354,.489,.35,.018])
    bar=fig.colorbar(mesh,cax=cax,orientation="horizontal",ticks=[0,1,4,9,16])
    bar.outline.set_linewidth(.55)
    cax.tick_params(pad=1.5,labelsize=6.85,length=2.5)
    bar.set_label("Leader pair among records with two unique leaders (%)",fontsize=7.4,labelpad=1.5)
    b=fig.add_axes([.238,.088,.616,.263])
    js.panel(b,"b",x=-.37,y=1.065)
    sf=plt.figure(figsize=(6.5,2.23))
    c=sf.add_axes([.09,.135,.39,.75])
    d=sf.add_axes([.614,.135,.37,.75])
    for ax,lab in [(c,"a"),(d,"b")]:
        js.panel(ax,lab,x=-.222,y=1.046)
    b.axvline(0,color="#666666",ls=(0,(3,3)),lw=.65,zorder=0)
    ys=[5.75,4.75,3.375,2.375,1,0]
    for i,((st,l,r),y) in enumerate(zip(EXAMPLES,ys)):
        row=pair[(pair.study==st)&(((pair.left==l)&(pair.right==r))|
                                   ((pair.right==l)&(pair.left==r)))].iloc[0]
        x=row.signed_D
        b.errorbar(x,y,xerr=[[x-row.D_lo],[row.D_hi-x]],fmt=SHAPES[i//2],ms=3.7,
                   color=COLORS[i//2],mew=.8,capsize=2.15,lw=.9)
        if i%2==0:
            b.text(-.29,y-.5,st,transform=b.get_yaxis_transform(),rotation=90,
                   fontsize=6.5,ha='center',va='center')
    b.set(yticks=ys,yticklabels=[label(l)+" / "+label(r) for st,l,r in EXAMPLES],
          ylim=(-.6,6.4),xlim=(-.05,.121),xticks=[-.04,0,.04,.08,.12],xlabel="Signed term in $D$")
    b.tick_params(labelsize=6.95)
    for ax in [c,d]:
        ax.axhline(0,color="#666666",lw=.65,ls=(0,(3,3)),zorder=0)
    cond=read("summary").query("minimum==2 and scope=='condition'").set_index("group")
    raw=read("records").query("study=='STRACK' and minimum>=2")
    rng=np.random.default_rng(3314)  # horizontal jitter only
    assert len(raw)==314
    for i,name in enumerate(["WT","Dnmt3a","Npm1c"]):
        row=cond.loc[name]
        g=raw[raw.condition==name]
        assert g.family.is_unique and len(g)==row.families
        np.testing.assert_allclose(g.D.mean(),row.D,atol=1e-12)
        c.scatter(i+rng.uniform(-.32,.32,len(g)),g.D,s=5.4,c=js.RED,lw=0,alpha=.33)
        c.errorbar(i,row.D,yerr=[[row.D-row.D_lo],[row.D_hi-row.D]],fmt="D",ms=3.6,
                   mew=.8,lw=.95,capsize=2.4,color=js.BLACK,zorder=4)
    c.set(xlim=(-.50,2.50),xticks=range(3),xticklabels=["WT","Dnmt3a","Npm1c"],
          yticks=[-1,0,1,2],ylim=(-1.14,2.17),ylabel="Corrected distance, $D$")
    c.tick_params(axis='x',labelsize=6.95)
    for tick in c.get_xticklabels()[1:]:tick.set_fontstyle('italic')
    ent=read("association").query("minimum==5 and feature=='entropy'").set_index("study")
    for i,st in enumerate(STUDIES):
        t=ent.loc[st]
        d.errorbar(i,t.difference*1000,yerr=[[(t.difference-t.lo)*1000],[(t.hi-t.difference)*1000]],
                   color=COLORS[i],fmt=SHAPES[i],ms=3.9,lw=.9,capsize=2.4,mew=.8)
    d.set(xticks=range(3),xticklabels=STUDIES,xlim=(-.47,2.47),ylim=(-8,15),
          yticks=[-5,0,5,10,15],ylabel="Entropy difference (×$10^{-3}$)")
    d.tick_params(axis="x",labelsize=6.95)
    js.save(fig, P / "fig_bio")
    js.save(sf, P / "fig_explore")
    plt.close(sf)
    plt.close(fig)


if __name__ == "__main__":
    main()
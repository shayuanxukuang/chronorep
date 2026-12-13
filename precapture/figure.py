"""Plot complete early-cohort rankings and paired intervals."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

root=Path(__file__).resolve().parent
blue,green,red,grid="#182F46","#007F79","#BF562F","#DCE4EA"
plt.rcParams.update({"pdf.fonttype":42,"font.family":"DejaVu Sans","font.size":8.8,
                     "text.color":blue,"xtick.color":blue,"ytick.color":blue,"axes.labelcolor":blue})
summary=pd.read_csv(root/"scores.csv")
contrasts=pd.read_csv(root/"paired.csv")
tasks=[("CellTag","D5"),("LARRY","D4"),("STRACK","WT")]
fig=plt.figure(figsize=(6.5,3.68))
def title(x,y,label,text):
    fig.text(x,y,label,ha="left",va="top",weight="bold",color=green,size=11)
    fig.text(x+.034,y-.003,text,ha="left",va="top",weight="bold",size=9.6)
title(.005,.992,"A","Agreement among the top 20% of early families")
table=fig.add_axes([.005,.589,.99,.325])
table.set_xlim(0,1)
table.set_ylim(4,0)
table.axis("off")
pos=[.004,.245,.37,.488,.611,.75,.91]
for j,(x,label) in enumerate(zip(pos,["Occasion","Families","Chance","Size","Direct","Marginal","Oracle"])):
    table.text(x,.5,label,va="center",ha="left" if j==0 else "center",weight="bold",
               color=green if j==5 else red if j==6 else blue)
for i,(s,t) in enumerate(tasks):
    frame=summary.query("study==@s and occasion==@t").set_index("method")
    row=[f"{s} {t}",f"{frame.families.iloc[0]:,}"]+[
        f"{100*frame.loc[m,'hit']:.2f}%" for m in ("Random","SizeLogit","Direct","Marginal","Oracle")]
    table.axhline(i+1,color=grid,lw=.75)
    if i%2==0:
        table.axhspan(i+1,i+2,fc="#F1F5F7",zorder=-2)
    for j,(x,label) in enumerate(zip(pos,row)):
        table.text(x,i+1.5,label,va="center",ha="left" if j==0 else "center",
                   color=green if j==5 else red if j==6 else blue,weight="bold" if j in [5,6] else "normal")
title(.005,.531,"B","Marginal vs early baselines")
title(.564,.531,"C","Marginal vs known totals")
for col in range(2):
    ax=fig.add_axes([[.112,.142,.406,.25],[.672,.142,.301,.25]][col])
    refs=["Random","SizeLogit","Direct"] if col==0 else ["Oracle"]
    colors=[blue,"#687E90",green] if col==0 else [red]
    markers=["o","s","D"] if col==0 else ["o"]
    handles=[Line2D([],[],marker=m,color=c,linestyle="",ms=4.5) for c,m in zip(colors,markers)]
    fig.legend(handles,["Chance","Size","Direct"] if col==0 else ["Oracle"],frameon=False,
               borderaxespad=0,borderpad=0,handlelength=1,handletextpad=.35,columnspacing=1.55,
               loc="upper left",bbox_to_anchor=(.04 if col==0 else .598,.46),ncol=len(refs),fontsize=8.4)
    ax.set_ylim(2.52,-.52)
    ax.set_yticks(np.arange(3),[s for s,t in tasks])
    ax.set_xticks([-8,-4,0,4,8] if col==0 else [-40,-30,-20,-10,0])
    ax.set_xlim(*([ -8.5,11] if col==0 else [-42,2]))
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0,pad=3)
    ax.grid(axis="x",color=grid,lw=.6)
    ax.axvline(0,color="#627484",lw=.8)
    for y in [.5,1.5]:
        ax.axhline(y,color=grid,lw=.6)
    for i,(s,t) in enumerate(tasks):
        for j,ref in enumerate(refs):
            r=contrasts.query("study==@s and occasion==@t and reference==@ref").iloc[0]
            y=i+(j-(len(refs)-1)/2)*.265
            ax.plot([r.lo*100,r.hi*100],[y,y],color=colors[j],lw=1.15)
            ax.plot(r.hit_delta*100,y,marker=markers[j],ms=4.5,color=colors[j],mec="white",mew=.45)
fig.text(.5,.012,"Difference in hit rate (percentage points)",ha="center",va="bottom")
fig.savefig(root/"fig_pre.pdf",metadata={"CreationDate":None})
fig.savefig(root/"fig_pre.png",dpi=300)

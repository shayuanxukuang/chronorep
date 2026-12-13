"""Rebuild the four descriptive panels from the family-weighted tables."""
from pathlib import Path
import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
p=Path(__file__).resolve().parent
def read(name): return pd.read_csv(p/(name+".csv"))
ink="#182F46"; green="#007F79"; ochre="#BF562F"; blue="#42689B"
plt.rcParams.update({"font.size":8,"text.color":ink,"axes.labelcolor":ink,"xtick.color":ink,"ytick.color":ink,
    "pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False,"axes.edgecolor":"#B8CBD0"})
fig=plt.figure(figsize=(6.55,4.3))
axes=[fig.add_axes(v) for v in [[.24,.555,.305,.335],[.645,.555,.332,.335],[.157,.13,.31,.255],[.66,.13,.316,.255]]]
for a,lab,x,y in zip(axes,["A   Discordant leaders","B   Contribution to distance","C   STRACK background","D   Early transcript entropy"],[.012,.575,.012,.535],[.953,.953,.439,.439]):
    fig.text(x,y,lab,weight="bold",fontsize=9.4)
    a.tick_params(length=0,pad=3,labelsize=7.2)
    a.set_axisbelow(True)
    a.grid(axis="x",color="#E2E9EF",linewidth=.65)
    a.axvline(0,c="#91A4B3",lw=.8,zorder=0)
def plot(a,y,r,cols,col,scale=1):
    m,l,h=[scale*r[k] for k in cols]
    a.plot([l,h],[y,y],lw=1.6,c=col,solid_capstyle="round")
    a.scatter([m],[y],s=24,color=col,edgecolor="white",linewidth=.5,zorder=3)
pairs=read("pairs").query("scope=='overall' and minimum==2")
pick=[("CellTag","Mono","Unk_3","Mono / Unk 3"),("CellTag","Mono","Neutro","Mono / Neutro"),
      ("LARRY","Neutrophil","Monocyte","Mono / Neutro"),("LARRY","Undifferentiated","Monocyte","Undiff. / Mono"),
      ("STRACK","HSC","MPP","HSC / MPP"),("STRACK","MPP","Mk","MPP / Mk")]
ys=[5.5,4.5,3.25,2.25,1,0]
for i,((st,l,r,name),y) in enumerate(zip(pick,ys)):
    row=pairs[(pairs.study==st)&(((pairs.left==l)&(pairs.right==r))|((pairs.left==r)&(pairs.right==l)))].iloc[0]
    col=[green,blue,ochre][i//2]
    plot(axes[0],y,row,["pair_rate","rate_lo","rate_hi"],col,100)
    plot(axes[1],y,row,["signed_D","D_lo","D_hi"],col)
    if i%2==0:axes[0].text(-.775,y-.5,st,ha="left",va="center",transform=axes[0].get_yaxis_transform(),rotation=90,color=col,weight="bold",fontsize=6.65)
for k,a in enumerate(axes[:2]):
    a.set_ylim(-.6,6.1)
    a.set_yticks(ys,[s[-1] for s in pick] if k==0 else [""]*6)
    for y in [1.62,3.87]: a.axhline(y,lw=.6,color="#D8E5E6",zorder=0)
axes[0].set(xlim=(-.5,25),xticks=[0,5,10,15,20,25],xlabel="Among unique pairs (%)")
axes[1].set(xlim=(-.05,.122),xticks=[-.04,0,.04,.08,.12],xlabel=r"Signed term in $D$")
t=read("summary").query("scope=='condition' and minimum==2")
for i,s in enumerate(["WT","Dnmt3a","Npm1c"]):plot(axes[2],2-i,t[t.group==s].iloc[0],["D","D_lo","D_hi"],ochre)
axes[2].set(yticks=[2,1,0],yticklabels=["WT","Dnmt3a","Npm1c"],ylim=(-.52,2.52),xlim=(-.07,.29),xticks=[0,.1,.2],xlabel=r"Mean $D$ at ≥2 cells per well")
e=read("association").query("feature=='entropy' and minimum==5")
for i,(_,s) in enumerate(e.iterrows()):plot(axes[3],2-i,s,["difference","lo","hi"],[green,blue,ochre][i],1000)
axes[3].set(yticks=[2,1,0],yticklabels=e.study,ylim=(-.52,2.52),xlim=(-8,15),xticks=[-5,0,5,10,15],xlabel=r"Discordant − concordant ($10^{-3}$)")
for ext in ["pdf","png"]:fig.savefig(p/f"fig_bio.{ext}",dpi=210,bbox_inches="tight",pad_inches=.045)
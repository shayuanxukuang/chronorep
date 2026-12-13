"""Analytical schematic and count example. Each displayed mark is specified here."""
from pathlib import Path
from matplotlib import pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle, Circle, FancyBboxPatch
import numpy as np
plt.rcParams.update({"pdf.fonttype":42,"font.size":8,"mathtext.fontset":"dejavusans"})
fig=plt.figure(figsize=(6.55,4.42))
ax=fig.add_axes([0,0,1,1],xlim=(0,655),ylim=(0,442))
ax.axis("off")
ink="#182F46";green="#007F79";blue="#41688A";ochre="#BE552D";border="#CAD9E0"; muted="#486277"
def txt(x,y,s,size=8,c=ink,b=False,ha='left'):
 ax.text(x,y,s,ha=ha,va='center',weight="bold" if b else "normal",color=c,fontsize=size)
def box(x,y,w,h,c="#F0F5F7",e="none",r=5):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f"round,pad=0,rounding_size={r}",edgecolor=e,facecolor=c,lw=.65))
def arrow(x,y,x1,y1,c=muted):
 ax.add_patch(FancyArrowPatch((x,y),(x1,y1),arrowstyle="-|>",mutation_scale=8,lw=.9,color=c,shrinkA=0,shrinkB=0))
def cell(x,y,c):
 ax.add_patch(Circle((x,y),6.1,facecolor=c,edgecolor='white',lw=.7))
 ax.add_patch(Circle((x+1,y+.8),2,facecolor='white',alpha=.6))
def bar(x,y,r,width=60):
 for u,v,c in [(0,r,green),(r,1-r,ochre)]:ax.add_patch(Rectangle((x+width*u,y),width*v,9,facecolor=c))
def title(i,y,s):
 txt(4,y,i,10,green,True);txt(26,y,s,9.8,ink,True)
title("A",427,"One early family, two sister cultures")
box(3,310,127,91)
txt(66,385,"Early RNA",8,ink,True,"center")
for x,y in [(49,358),(65,363),(81,357),(65,348)]:cell(x,y,blue)
txt(66,324,r"Predict mean $p_i$",7.6,muted,False,"center")
for y,z,n in [(375,"Well 1",3),(332,"Well 2",2)]:
 arrow(133,355,180,y)
 txt(190,y,z,7.7,ink,True)
 box(242,y-14,105,28,"#F8FBFC",border,14)
 for j in range(5):cell(261+16.5*j,y,[green,ochre][j>=n])
 txt(362,y,"(%s, %s)"%(n,5-n),8.2,ink,True)
txt(292,401,"Two observed classes",7.1,muted,False,"center")
box(435,310,216,91,"#E8F5F1")
txt(450,382,r"Average fractions  $(0.5,\,0.5)$",8.1,ink,True)
txt(450,357,r"Two unique leaders   $U=1$",8)
txt(450,334,r"Same unique leader   $J=0$",8)
title("B",281,"Identical marginal predictions, different joint distributions")
for x,head,q in [(4,"Separate compositions",False),(335,"Shared composition",True)]:
 box(x,165,316,95,"#F2F6F9" if not q else "#E8F5F1")
 txt(x+12,244,head,8.1,ink,True)
 txt(x+301,244,r"$w$" if q else r"$1-w$",9,green,True,"right")
 txt(x+14,201,r"$\alpha p_i$",10,ink)
 for j,y in enumerate([216,185]):
  z=201 if q else y
  if j==0 or not q:
   arrow(x+52,201,x+96,z)
   bar(x+104,z-4.5,.67 if j==0 else .38,70)
  arrow(x+182,z,x+223,y)
  txt(x+234,y,r"$a,\ n_1$" if j==0 else r"$b,\ n_2$",8.5)
txt(327.5,149,r"One mixture choice per pair    $\Pr(a,b\mid p_i,n_1,n_2)=(1-w)P_I+wP_S$",8,muted,False,"center")
title("C",118,"Transfer to a held-out source")
for x,w,c,l,txt1,txt2 in [(4,171,"#F2F6F9","Source families","Train on early RNA","Freeze predictions"),
  (205,202,"#E8F5F1","Target calibration","16 families per stratum",r"Adjust $p_i$, fit $\alpha$, fix or fit $w$"),
  (437,214,"#F9F1EA","Other target families","Score counts and agreement","Keep each family in one fold")]:
 box(x,17,w,79,c);txt(x+11,80,l,8,ink,True);txt(x+11,56,txt1,7.6);txt(x+11,35,txt2,7.6)
for x in [179,411]:arrow(x,56,x+21,56)
for ext in ['pdf','png']:fig.savefig(Path(__file__).resolve().parent/'figures'/('design.'+ext),dpi=240)
"""GSE134242 figure. Counts on panels A-C refer only to sampled compartments."""
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path
r=Path(__file__).resolve().parent
navy='#182F46';teal='#007F79';red='#B64A2A';muted='#496577';grid='#DFE8ED'
mpl.rcParams.update({'pdf.fonttype':42,'font.size':7.2,'axes.labelcolor':navy,
   'text.color':navy,'xtick.color':navy,'ytick.color':navy,'axes.edgecolor':'#BDCCD4','axes.spines.left':False,
   'axes.spines.top':False,'axes.spines.right':False})
fig=plt.figure(figsize=(6.54,4.99))
def panel(rect,lab,x,y):
    a=fig.add_axes(rect)
    fig.text(x,y,lab,fontsize=8.9,fontweight='bold')
    a.tick_params(length=0,pad=3,labelsize=7)
    a.set_axisbelow(True)
    a.grid(axis='x',color=grid,lw=.6)
    return a
a=panel([.105,.375,.347,.476],'A   HSC fractions in two recipients',.003,.962)
obs=pd.read_csv(r/'observations.csv').merge(pd.read_csv(r/'data/overlap.csv'),on='family')
v=obs.query('minimum>=5').copy()
v['f2']=v.x/v.n;v['f3']=v.y/v.m
v=v.sort_values('f2')
a.axvline(.5,color='#8DA0AE',zorder=0,lw=.85,ls=(0,(3,2)))
labs=[]
for y,(_,q) in enumerate(v.iterrows()):
    dis=(q.U==1 and q.J==0)
    labs.append(q.family+('  *' if dis else ''))
    c=red if dis else '#A2B5BF'
    a.plot([q.f2,q.f3],[y,y],c=c,lw=1.35,zorder=1)
    a.scatter(q.f2,y,s=18,color=teal,edgecolor='white',lw=.35,zorder=2,label='E2' if not y else None)
    a.scatter(q.f3,y,s=18,color=navy,edgecolor='white',lw=.4,marker='s',zorder=3,label='E3' if not y else None)
a.set(xlim=(-.025,1.025),xticks=[0,.25,.50,.75,1],xticklabels=['0','25','50','75','100'],xlabel='HSC fraction (%)',ylim=(-.62,15.65),yticks=range(len(v)),yticklabels=labs)
for t in a.get_yticklabels():
    if '*' in t.get_text():t.set_color(red);t.set_weight('bold')
a.legend(frameon=False,ncol=2,bbox_to_anchor=(-.08,1.043),loc='lower left',handletextpad=.1,borderpad=0,columnspacing=.65)
fig.text(.243,.882,'* Different leaders',color=red,fontsize=7.1)

b=panel([.679,.709,.302,.158],'B   Corrected distance',.525,.962)
s=pd.read_csv(r/'summary.csv').query("model=='observed' and split=='family' and metric=='D'").set_index("minimum")
h=pd.read_csv(r/'margins.csv').query("metric=='D'").set_index("minimum")
b.axvline(0,color='#91A3B0',lw=.85)
for y,k in enumerate([5,2]):
    for j,(q,c) in enumerate([(s.loc[k],teal),(h.loc[k],muted)]):
        z=y+.122*(1-2*j)
        b.plot([q.lo,q.hi],[z,z],c=c,lw=1.25)
        b.scatter(q['mean'],z,c=c,s=20,edgecolor='white',lw=.4,zorder=3,marker=['o','D'][j],label=['Observed','Common shift'][j] if y==0 else None)
b.set(xlim=(-.052,.132),ylim=(-.45,1.45),yticks=[0,1],yticklabels=['≥5  (16)','≥2  (23)'],xticks=[-.04,0,.04,.08,.12],xlabel='Mean $D$')
b.legend(frameon=False,ncol=2,bbox_to_anchor=(-.54,1.022),loc='lower left',handletextpad=.15,borderpad=0,columnspacing=.6)

c=panel([.699,.375,.282,.164],'C   Agreement bias at ≥5 cells',.525,.583)
g=pd.read_csv(r/'sensitivity.csv').query("cut==5").set_index('rule')
values=100*np.array([g.loc['all','gap'],g.loc['all','purged_gap'],g.loc['omit_241','gap'],g.loc['single','gap']])
c.axvline(0,c=muted,lw=.8)
for j,x in enumerate(values):
    y=3-j
    c.plot([0,x],[y,y],lw=1.8,c=teal if x>0 else red)
    c.scatter(x,y,c=teal if x>0 else red,s=15,zorder=3)
    c.text(x+1.8 if x>0 else 2.0,y,f"{x:+.1f}",va="center",color=teal if x>0 else red,fontsize=7.2,weight='bold')
c.set(xlim=(-7,38),ylim=(-.5,3.5),xticks=[0,10,20,30],yticks=[3,2,1,0],yticklabels=['All  (14)','Purged fit  (14)','Omit tag 241  (8)','One tag  (6)'],xlabel='Predicted − observed (pp)')

d=panel([.254,.089,.714,.149],'D   Transfer from LARRY using RNA-derived labels',.003,.265)
t=pd.read_csv(r.parent/'transfer/contrasts.csv').query("metric=='nll'").set_index("reference")
d.axvline(0,c=muted,lw=.85)
for j,(key,lab) in enumerate([('frozen_shared','Frozen shared'),('frozen_half','Frozen half'),('population_half','Local population half')]):
    v=t.loc[key];y=2-j
    d.plot([v.q025,v.q975],[y,y],lw=1.55,c=teal if j<2 else navy)
    d.scatter(v.point,y,c=teal if j<2 else navy,edgecolor='white',lw=.6,s=28,zorder=3)
    d.text(1.38,y,f'{v.point:+.2f}',va='center',ha='right',weight='bold')
d.set(ylim=(-.5,2.5),xlim=(-3.28,1.45),yticks=[2,1,0],yticklabels=['Frozen shared','Frozen half','Local population half'],xticks=[-3,-2,-1,0,1],xlabel='Shrink-half minus reference NLL (nats per code)')
for ext in ['pdf','png']:fig.savefig(r/f'fig_recipients.{ext}',dpi=260,bbox_inches='tight',pad_inches=.05)
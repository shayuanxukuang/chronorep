"""Vector figure of paired comparisons and high-capture event calibration."""
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path

U=Path(__file__).resolve().parent
S=pd.read_csv(U/'summary.csv')
D=pd.read_csv(U/'paired.csv')
C=pd.read_csv(U/'adaptation.csv')
navy,teal,orange='#182F46','#007F79','#BF562F'
light='#EEF3F6'
grey='#53697C'
mpl.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'font.size':8,'axes.labelcolor':navy,
    'text.color':navy,'xtick.color':grey,'ytick.color':navy,'axes.edgecolor':'#BBC8D1','axes.linewidth':.6,
    'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
    'xtick.major.size':2.3,'ytick.major.size':0,'xtick.labelsize':7,'ytick.labelsize':7.35})
studies=['CellTag','LARRY','STRACK']
arms=['Ridge','MLP','CoSpar','LineageOT','KNN']
labels={'KNN':'kNN','Ridge':'Ridge','MLP':'MLP','LineageOT':'LineageOT†','CoSpar':'CoSpar†'}
fig=plt.figure(figsize=(6.5,5.85))
def axis(pos,x,xt,n,name,desc):
    ax=fig.add_axes(pos)
    ax.set_xlim(x);ax.set_xticks(xt)
    ax.set_ylim(n-.4,-.6)
    ax.set_yticks([])
    ax.axvline(0,color='#9FADB8',lw=.85,zorder=-1)
    fig.text(pos[0],pos[1]+pos[3]+.049,name,ha='left',fontsize=8.6,weight='bold')
    fig.text(pos[0],pos[1]+pos[3]+.019,desc,ha='left',fontsize=7.3,color=grey)
    return ax
def dot(ax,y,row,field,color,scale=1.,marker='o'):
    ax.plot(np.array([row.low,row.high])*scale,[y,y],color=color,lw=.94,solid_capstyle='round')
    ax.scatter([row[field]*scale],[y],s=14,marker=marker,color=color,edgecolors='white',linewidths=.28,zorder=4)
def annotate(ax,yy,study):
    ax.text(-.115,yy+.15,study,ha='right',va='center',weight='bold',transform=ax.get_yaxis_transform(),fontsize=7.6)
    for j,a in enumerate(arms):
        ax.text(-.115,yy+j+1.28,labels[a],ha='right',va='center',transform=ax.get_yaxis_transform(),fontsize=7.25,color=(teal if a=='MLP' else grey),weight='bold' if a=='MLP' else 'normal')

top=[axis([.157,.487,.239,.425],[-.064,.098],[-.05,0,.05],18.8,'A   Composition','Error minus ridge'),
     axis([.446,.487,.239,.425],[-.011,.012],[-.01,0,.01],18.8,'B   Agreement','J Brier minus ridge'),
     axis([.736,.487,.239,.425],[-4,42],[0,20,40],18.8,'C   Deep capture','S | U bias (pp)')]
for i,study in enumerate(studies):
    yy=i*6.4
    annotate(top[0],yy,study)
    for ax in top:
        ax.axhspan(yy-.36,yy+.65,color=light,zorder=-2,lw=0)
    for j,arm in enumerate(arms):
        y=yy+j+1.28
        if j:
            for ax,metric in zip(top[:2],['composition','J_brier']):
                r=D[(D.aggregation=='family_equal')&(D.study==study)&(D.setting=='Within')&
                    (D.arm==arm)&(D.scope=='all')&(D.metric==metric)&(D.reference=='Ridge')].iloc[0]
                dot(ax,y,r,'difference',teal if arm=='MLP' else navy)
        else:
            for ax in top[:2]:
                ax.text(.02,y,'Reference',ha='left',va='center',fontsize=6.6,color=grey,transform=ax.get_yaxis_transform())
        r=S[(S.aggregation=='family_equal')&(S.study==study)&(S.setting=='Within')&(S.arm==arm)&(S.metric=='SU_gap')].iloc[0]
        dot(top[2],y,r,'mean',teal if arm=='MLP' else orange,100)

bottom=[axis([.157,.077,.355,.275],[-.85,.15],[-.8,-.6,-.4,-.2,0],12.4,'D   Transfer with 16 labels','Joint NLL change after Shrink-half'),
        axis([.581,.077,.394,.275],[-13,28],[-10,0,10,20],12.4,'E   Deep capture after transfer','J bias (pp)')]
for i,study in enumerate(studies[1:]):
    yy=i*6.4
    annotate(bottom[0],yy,study)
    for ax in bottom:
        ax.axhspan(yy-.36,yy+.65,color=light,zorder=-2,lw=0)
    for j,arm in enumerate(arms):
        y=yy+j+1.28
        r=C[(C.aggregation=='origin_equal')&(C.study==study)&(C.arm==arm)&(C.metric=='nll')].iloc[0]
        dot(bottom[0],y,r,'shrink_minus_shared',teal if arm=='MLP' else navy)
        biases=[]
        for setting in ['Transfer','Shrink-half']:
            h=S[(S.aggregation=='origin_equal')&(S.study==study)&(S.setting==setting)&(S.arm==arm)&(S.scope=='deep')&(S.metric=='J_gap')]
            biases.append(100*h['mean'].iloc[0])
        bottom[1].plot(biases,[y,y],lw=1,color='#B2C3CB')
        bottom[1].scatter(biases[0],y,s=15,c=orange,marker='s',zorder=4)
        bottom[1].scatter(biases[1],y,s=18,c=teal,marker='o',zorder=4)
bottom[1].scatter([],[],s=16,color=orange,marker='s',label='Shared')
bottom[1].scatter([],[],s=18,color=teal,marker='o',label='Shrink-half')
bottom[1].legend(loc='lower right',bbox_to_anchor=(1.04,1.005),frameon=False,ncol=2,handlelength=.6,
                 columnspacing=.9,handletextpad=.4,fontsize=6.9)
fig.savefig(U/'fig_upstream.pdf',metadata={'CreationDate':None,'Title':'Early predictors after MLP convergence'})
fig.savefig(U/'fig_upstream.png',dpi=270)

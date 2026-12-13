"""Make the conditional score table and the pre-capture decomposition."""
import pandas as pd, numpy as np
from pathlib import Path
here=Path(__file__).resolve().parent
s=pd.read_csv(here.parent/'tables'/'summary.csv').query("m==16").set_index(['method','study','scope'])
new=pd.read_csv(here.parent/'controls'/'summary.csv').query("m==16 and method in ['Beta-mean','Local-pop-half','Offset-RNA-half']").set_index(['method','study','scope'])
s=pd.concat([s,new])
models=['Frozen' ,'Mean','Both','Mean-half-S','Mean-half-T','Mean-half-CV','Beta-mean','Shrink-half','Offset-RNA','Offset-RNA-half','Local-RNA','Local-pop','Local-pop-half','Direct-J','Depth']
lines=[]
for m in models:
 if m in ['Mean-half-S','Shrink-half','Direct-J']:lines.append(r'\midrule')
 cells=[m if m!='Both' else 'Fitted mixture']
 for st in ('LARRY','STRACK'):
  a=s.loc[(m,st,'origin_equal')];b=s.loc[(m,st,'family_equal')]
  cells.extend([f"{v:.3f}" if np.isfinite(v) else "--" for v in (a.nll,a.composition)])
  cells.extend([f"{b.brier:.4f}",f"{100*b.hit20:.1f}"])
 lines.append(" & ".join(cells)+r" \\")
(here/'values.tex').write_text("\n".join(lines)+"\n")
s=pd.read_csv(here.parent/'screen_half'/'yield.csv').set_index(['study','occasion','method'])
lines=[]
for m,l in zip(['Random','Recovery','Marginal','MarginalHalf','Direct','Oracle'],['Full cohort','Recovery only','Shared','Half','Direct logistic','Known totals']):
 vals=[l]
 for st,occ in [('CellTag','D5'),('LARRY','D4'),('STRACK','WT')]:
  a=s.loc[(st,occ,m)]
  assert np.isclose(a.recovered*a.agreement_if_recovered,a.hit)
  vals+=[f"{100*x:.2f}" for x in (a.recovered,a.agreement_if_recovered,a.hit)]
 lines.append(" & ".join(vals)+r" \\")
(here/'yield_values.tex').write_text("\n".join(lines)+"\n")
def read(k):
    return pd.read_csv(here.parent/(k+'.csv'),float_precision="round_trip")
def emit(name,lines):
    (here/(name+'.tex')).write_text('\n'.join(lines)+'\n',encoding='utf8',newline='\n')
def row(*head):
    return ' & '.join(str(n) for n in head)+r' \\'
def interval(r,key='nll',f=1,d=3):
    return "$%+.*f$ ($%+.*f$, $%+.*f$)" % (d,r[key]*f,d,r[key+'_lo']*f,d,r[key+'_hi']*f)
studies=('LARRY','STRACK')
pairs=read("controls/paired").query("scope=='origin_equal'").set_index(['study','m','method','reference'])
lines=[]
for m,ref in [('Shrink-half','Local-pop-half'),('Shrink-half','Offset-RNA-half'),
              ('Local-pop-half','Local-pop'),('Offset-RNA-half','Offset-RNA'),
              ('Beta-mean','Mean-half-T'),('Beta-mean','Fitted'),('Beta-mean','Shrink-half')]:
    lines.append(row(m,ref,*[interval(pairs.loc[st,16,m,ref]) for st in studies]))
emit("contrasts",lines)
s=read("controls/summary").query("scope=='origin_equal'").set_index(['study','m','method'])
lines=[]
for st in studies:
    for m in (8,16,32):
        values=[s.loc[st,m,p].nll for p in ('Fitted','Mean-half-T','Beta-mean')]
        delta=[pairs.loc[st,m,'Beta-mean',ref].nll for ref in ('Fitted','Mean-half-T')]
        assert np.allclose(delta,np.array(values[2])-values[:2])
        lines.append(row(st,m,*[f"{x:.4f}" for x in values],*["$%+.4f$"%d for d in delta]))
emit("budgets",lines)
s=read("screen_half/paired").rename(columns={"lo":"hit_delta_lo","hi":"hit_delta_hi"}).set_index(['study','occasion','reference'])
lines=[]
for st,occ in s.index.droplevel(-1).unique():
    name=st+' '+occ.replace('Dnmt3a',r'\textit{Dnmt3a}').replace('Npm1c',r'\textit{Npm1c}')
    lines.append(row(name,*[interval(s.loc[st,occ,k],'hit_delta',100,2) for k in ('Recovery','Direct','Marginal')]))
emit('screen_contrasts',lines)

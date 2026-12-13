"""Apply the shared model to the 30 LARRY single-cell map tasks."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

U=Path(__file__).resolve().parent

def score():
    from evaluate import evaluate
    df=pd.read_csv(U/'cell_predictions.csv',float_precision='round_trip')
    q=pd.concat([evaluate((g,-1)) for _,g in df.groupby('job')],ignore_index=True)
    assert len(q)==503 and q.family.nunique()==371
    q.to_parquet(U/'cell_records.parquet',index=False)

def summarize():
    q=pd.read_parquet(U/'cell_records.parquet')
    r=pd.read_parquet(U/'records.parquet',filters=[('study','==','LARRY'),('mode','==','cv')])
    join=['study','job','family','row','fold','n1','n2','deep','J','U']
    for arm,g in r.groupby('arm'):
        assert len(q.merge(g,on=join,validate='one_to_one'))==503
    t=pd.concat([r,q])
    t['SU_obs']=t.J.where(t.U)
    rows=[]
    for sub,y in [('all_cv',t),('first_fold',t[t.job=='LARRY_LK_original_d_4_cv_0'])]:
        for scope,d,metrics in [('all',y,['composition','nll','J_brier','J_gap']),
            ('deep',y[y.deep],['U_gap','J_gap','J_brier']),
            ('conditional_deep',y[y.deep&y.U],['SU_gap','SU_brier'])]:
            if d.empty:
                continue
            for metric in metrics:
                x=d.groupby(['origin','family','arm'])[metric].mean().unstack()
                assert x.notna().all().all()
                for arm in x.columns:
                    rows.append(dict(subset=sub,scope=scope,metric=metric,families=len(x),
                        records=d.row.nunique(),arm=arm,mean=x[arm].mean(),
                        difference_from_aggregate=(x[arm]-x.CoSpar).mean()))
    report=pd.DataFrame(rows)
    report.to_csv(U/'cell_summary.csv',index=False)
    print(report[(report.subset=='all_cv') & report.arm.isin(['Ridge','CoSpar','Cell-CoSpar'])].to_string(index=False))

if __name__=='__main__':
    if '--summary-only' not in sys.argv:
        score()
    summarize()

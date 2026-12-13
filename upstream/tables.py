"""Family-paired percentile intervals, stratified by observed source."""
import os
for var in ["OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"]:
    os.environ[var]='1'
from pathlib import Path
import numpy as np
import pandas as pd
import json
from hashlib import sha256

U=Path(__file__).resolve().parent
READERS=['Ridge','MLP','CoSpar','LineageOT','KNN']
METRICS=['composition','nll','J_brier','J_gap','J_hat','J','D_err','D_mse','U_gap','U','U_hat','SU_gap','SU_hat','SU_obs','SU_brier','J_MC']
B=5000
sums=[]
pairs=[]
sens=[]

def analysis(d,setting,s,scope):
    arms=d.arm.unique()
    metrics=METRICS[:6] if scope=='all' else METRICS[6:8] if scope=='D' else METRICS[8:11]+METRICS[2:6]+['J_MC'] if scope=='deep' else METRICS[11:15]
    obs=d.groupby(['seed','origin','family','arm'],sort=True)[metrics].mean()
    seeds=obs.groupby(['seed','origin','arm']).mean().groupby(['seed','arm']).mean()
    for mode in ['family_equal','origin_equal']:
        per_draw=obs.groupby(['seed','arm']).mean() if mode=='family_equal' else seeds
        if scope=='all':
            for idx,x in per_draw.iterrows():
                sens.append(dict(study=s,setting=setting,aggregation=mode,seed=idx[0],arm=idx[1],**x.to_dict()))
        frame=obs.groupby(['origin','family','arm']).mean().unstack('arm')
        assert frame.notna().all().all()
        obs_mean=np.zeros(len(frame.columns))
        resample=np.zeros((B,len(frame.columns)))
        for origin,g in frame.groupby('origin'):
            key=f'{s}_{mode}_{scope}_{origin}_20261213'
            rng=np.random.default_rng(int.from_bytes(sha256(key.encode()).digest()[:8],'little'))
            w=(len(g)/len(frame) if mode=='family_equal' else 1/frame.index.get_level_values(0).nunique())
            obs_mean+=w*g.mean().to_numpy()
            resample+=w*rng.multinomial(len(g),np.full(len(g),1/len(g)),size=B) @ g.to_numpy()/len(g)
        low,high=np.percentile(resample,[2.5,97.5],axis=0)
        for j,(metric,arm) in enumerate(frame.columns):
            base=dict(study=s,setting=setting,scope=scope,aggregation=mode,
                      families=len(frame),records=d.row.nunique(),metric=metric,arm=arm)
            est=obs_mean[j]
            sums.append(dict(**base,mean=est,low=low[j],high=high[j]))
            for control in ['Ridge','KNN']:
                if arm==control:
                    continue
                k=frame.columns.get_loc((metric,control))
                limits=np.percentile(resample[:,j]-resample[:,k],[2.5,97.5])
                pairs.append(dict(**base,reference=control,difference=est-obs_mean[k],low=limits[0],high=limits[1]))

def run():
    d=pd.read_parquet(U/'records.parquet')
    d['setting']=np.where(d['mode']=='cv','Within',np.where(d.policy=='Shared','Transfer','Shrink-half'))
    d['SU_obs']=d.J.where(d.U)
    d['J_MC']=d.J_sim-d.J_hat
    for (setting,s),g in d.groupby(['setting','study']):
        for name,sub in [('all',g),('D',g[g.D.notna()]),('deep',g[g.deep]),('conditional_deep',g[g.deep&g.U])]:
            assert sub.origin.nunique()==g.origin.nunique(),(setting,s,name)
            analysis(sub,setting,s,name)
    t=pd.DataFrame(sums)
    t.to_csv(U/'summary.csv',index=False)
    pp=pd.DataFrame(pairs)
    pp.to_csv(U/'paired.csv',index=False)
    pd.DataFrame(sens).to_csv(U/'by_draw.csv',index=False)
    # Absolute values and drift under identical capture endpoints.
    for metric in ['composition','nll','J_brier','J_gap','SU_gap','U_gap']:
        small=t[(t.metric==metric)&(t.scope==('deep' if metric in ['J_gap','U_gap'] else 'conditional_deep' if metric=='SU_gap' else 'all'))]
        small=small[small.aggregation==np.where(small.setting=='Within','family_equal','origin_equal')]
        print(metric,small.pivot(index=['setting','study'],columns='arm',values='mean')[READERS].round(4).to_string(),sep='\n')
    tr=d[d.setting=='Transfer'].set_index(['study','origin','family','row','arm'])
    sh=d[d.setting=='Shrink-half'].groupby(['study','origin','family','row','arm'])[METRICS[:6]].mean()
    delta=(sh-tr[METRICS[:6]]).groupby(['study','origin','family','arm']).mean()
    assert delta.notna().all().all()
    result=[]
    for s,g in delta.groupby('study'):
        for arm,v in g.groupby('arm'):
            for mode in ['family_equal','origin_equal']:
                mu=np.zeros(len(v.columns)); res=np.zeros((B,len(v.columns)))
                for ori,h in v.groupby('origin'):
                    key=f'{s}_{mode}_all_{ori}_20261213'
                    rng=np.random.default_rng(int.from_bytes(sha256(key.encode()).digest()[:8],'little'))
                    wt=(len(h)/len(v) if mode=='family_equal' else 1/v.index.get_level_values('origin').nunique())
                    mu+=wt*h.mean().to_numpy()
                    res+=wt*rng.multinomial(len(h),np.full(len(h),1/len(h)),size=B)@h.to_numpy()/len(h)
                l,u=np.percentile(res,[2.5,97.5],axis=0)
                for j,metric in enumerate(v.columns):
                    result.append(dict(study=s,arm=arm,metric=metric,aggregation=mode,
                                       shrink_minus_shared=mu[j],low=l[j],high=u[j]))
    pd.DataFrame(result).to_csv(U/'adaptation.csv',index=False)

if __name__=='__main__':
    run()

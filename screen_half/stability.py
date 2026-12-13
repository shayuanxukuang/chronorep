"""Supplementary numerical check using fresh draws for the primary occasions."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from predict import HERE, PRE, KEYS, predict, load_data, compile_kernel, design, read
from audit import select

PER_BLOCK=32768
PRIMARY=[('CellTag','D5'),('LARRY','D4'),('STRACK','WT')]


def main():
    base=load_data()
    only=pd.concat([base[(base.study==s)&(base.occasion==t)] for s,t in PRIMARY])
    jobs=list(design(only))
    with np.load(HERE/'order.npz') as z:
        order=dict(z)
    fn=compile_kernel()
    with ThreadPoolExecutor(max_workers=6) as pool:
        parts=list(pool.map(lambda job:predict(job,fn,order,block=PER_BLOCK,
                                              seed_tag='Stability65536'),jobs))
    revised=pd.concat(parts).sort_index()
    assert len(revised)==18484
    revised['Marginal']=only.loc[revised.index,'Recovery']*(
        revised.SharedHits1+revised.SharedHits2)/(2*PER_BLOCK)
    frozen=only.merge(read(HERE/'predictions.csv.gz')[KEYS+['MarginalHalf']],
                      on=KEYS,validate='one_to_one')
    df=frozen.merge(revised[KEYS+['Marginal','MarginalHalf']],on=KEYS,
                    validate='one_to_one',suffixes=('_primary','_fresh'))
    report=[]
    for s,t in PRIMARY:
        g=df[(df.study==s)&(df.occasion==t)]
        y=g.J.to_numpy()
        for m in ('Marginal','MarginalHalf'):
            old=g[m+'_primary'].to_numpy()
            new=g[m+'_fresh'].to_numpy()
            report.append(dict(study=s,occasion=t,method=m,families=len(g),
                               primary_draws=8192,fresh_draws=2*PER_BLOCK,
                               primary_hit=select(old,y),fresh_hit=select(new,y),
                               rank_correlation=spearmanr(old,new).statistic,
                               mean_abs_error=np.mean(np.abs(old-new))))
    out=pd.DataFrame(report)
    out.to_csv(HERE/'stability.csv',index=False,lineterminator='\n')
    print(out.to_string(index=False))


if __name__=='__main__':
    main()

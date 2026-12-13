"""Independent score, input and split checks for the archived transfer run."""
from pathlib import Path
import hashlib,json
import numpy as np,pandas as pd
from scipy.special import betaln,gammaln,expit
D=Path(__file__).resolve().parent
def check():
    assert hashlib.sha256((D/'PLAN.md').read_bytes()).hexdigest()=='671cfe8d60bbe9da30221639a9edbc4d6f13bff26d5437e9599afd318e6304c7'
    for r in json.loads((D/'cluster_source.json').read_text())['metadata']:
        assert hashlib.sha256((D/'inputs'/r['file']).read_bytes()).hexdigest()==r['sha256']
    for j in (3,4):
        z=np.load(D/'inputs'/f'sample{j}.npz')
        scores=pd.read_csv(D/f'sample{j}_scores.csv.gz')
        features=pd.read_csv(D/'annotator.csv',keep_default_na=False)
        assert features.gene.tolist()==z['genes'][:200].tolist()
        probs=expit(z['detection'][:,:200]@features.coefficient.to_numpy()+float((D/'intercept.txt').read_text()))
        np.testing.assert_allclose(scores.score,probs,atol=1e-12)
        assert np.array_equal(scores.positive,probs>=.5)
    target=pd.read_csv(D/'target_counts.csv',dtype={'components':str}).set_index('family')
    source=pd.read_csv(D/'source_counts.csv')
    assert len(target)==27 and len(source)==296 and source.family.is_unique
    assert target.cluster.value_counts().tolist()==[24,2,1]
    y=np.load(D.parent/'invivo/data/paired.npz')
    assert y['family'].tolist()==target.index.tolist()
    for r,k in [('E2','a'),('E3','b')]:
        np.testing.assert_array_equal(target[r+'_nm']+target[r+'_other'],y[k].sum(1))
    splits=pd.read_csv(D/'schedules.csv');pred=pd.read_csv(D/'predictions.csv.gz')
    for (rule,s),t in splits.groupby(['rule','schedule']):
        seen=[]
        for r in t.itertuples():
            tr=r.calibration.split();te=r.test.split();seen.extend(te)
            assert len(set(tr))==16 and not set(tr)&set(te)
            p=pred[(pred.rule==rule)&(pred.schedule==s)&(pred.fold==r.fold)]
            assert len(p)==7*len(te) and set(p.family)==set(te)
            if rule!='code':
                def union(ix):return set('|'.join(target.loc[ix,'components']).split('|'))
                assert not union(tr)&union(te)
            if rule=='cluster':
                assert not set(target.loc[tr,'cluster'])&set(target.loc[te,'cluster'])
        assert len(set(seen))==len(seen)==dict(code=27,component=12,cluster=3)[rule]
    for rule,g in pred.groupby('rule'):
        assert (g.groupby(['method','family']).size()==10).all()
    t=target.loc[pred.family]
    x,u,y,v=[t[k].to_numpy() for k in ['E2_nm','E2_other','E3_nm','E3_other']]
    a=(pred.alpha*pred.nm).to_numpy();b=(pred.alpha*(1-pred.nm)).to_numpy()
    logc=lambda x,y:gammaln(1+x+y)-gammaln(1+x)-gammaln(1+y)
    base=logc(x,u)+logc(y,v)
    logm=lambda x,y:betaln(a+x,b+y)-betaln(a,b)
    shared=base+logm(x+y,u+v)
    independent=base+logm(x,u)+logm(y,v)
    w=pred.w.to_numpy()
    with np.errstate(divide='ignore'):
        mass=np.logaddexp(shared+np.log(w),independent+np.log1p(-w))
    np.testing.assert_allclose(-mass,pred.nll,atol=1e-8,rtol=0)
    np.testing.assert_allclose((x/(x+u)-pred.nm)**2+(y/(y+v)-pred.nm)**2,pred.mse,atol=1e-12)
    summary=pred.groupby(['rule','method'])[['nll','mse']].mean()
    saved=pd.read_csv(D/'scores.csv',index_col=[0,1])
    np.testing.assert_allclose(summary,saved[['nll','mse']])
    frozen=summary.loc['code'].loc[['frozen_shared','shrink_half','population_half'],'nll']
    np.testing.assert_allclose(frozen,[7.384,5.638,5.549],atol=.00051,rtol=0)
    print(len(pred),'paired forecasts;',len(splits),'calibration sets; maximum log mass error',float(abs(mass+pred.nll).max()))
if __name__=='__main__':check()


"""Post-hoc description of the selected families. No new model fitting."""
from pathlib import Path
import numpy as np
import pandas as pd
from score import OCCASIONS
root=Path(__file__).resolve().parent
pred=pd.read_csv(root/"predictions.csv.gz",float_precision="round_trip",dtype={"origin":str})
table=pd.read_csv(root/"scores.csv").set_index(["study","occasion","method"])
rows=[]
for study,occasion in OCCASIONS:
    g=pred[(pred.study==study)&(pred.occasion==occasion)]
    for method in ['Random','Recovery','Marginal','Direct','Oracle']:
        x=g[method].to_numpy() if method!="Random" else np.zeros(len(g))
        target=.2*len(g)
        t=np.sort(x)[::-1][int(np.ceil(target))-1]
        w=np.where(x==t,(target-np.sum(x>t))/np.sum(x==t),(x>t).astype(float))
        assert np.isclose(w.sum(),target)
        n=w@g.paired.to_numpy(float)
        r=n/target
        h=w@g.J.to_numpy(float)/target
        assert np.isclose(h,table.loc[(study,occasion,method),"hit"])
        rows.append([study,occasion,method,target,n,r,h/r,h])
s=pd.DataFrame(rows,columns=["study","occasion","method","budget","dual_weight","recovered","agreement_if_recovered","hit"])
s.to_csv(root/"yield.csv",index=False)
print(s.iloc[:15,[0,1,2,5,6,7]].round(4).to_string(index=False))
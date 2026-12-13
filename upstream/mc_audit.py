"""Higher precision numerical check of within-source MLP deep event probabilities."""
from evaluate import U,np,pd,json,event_kernel,ProcessPoolExecutor,sim,sha
from hashlib import sha256

def audit(r):
    row,job,n,m,p,alpha=r
    p=np.array(json.loads(p))
    seed=int.from_bytes(sha256(f'{job}_{row}_audit'.encode()).digest()[:8],'little')
    ss=np.random.SeedSequence(seed).generate_state(17,dtype=np.uint64)
    # Replicate the unchanged ratio calculation in independent blocks.
    sims=np.array([sim(p,alpha,1.,n,m,v) for v in ss[1:]])
    u,_,j=sims.mean(0)
    _,k=event_kernel.blocks(p[None],alpha,np.array([n]),np.array([m]),ss[:1],draws=131072)
    return dict(row=row,job=job,U_large=u,SU_large=j/u,J_large=j,kernel_large=k.mean())

if __name__=='__main__':
    event_kernel.prepare()
    d=pd.read_parquet(U/'records.parquet',filters=[('arm','==','MLP'),('mode','==','cv'),('deep','==',True)])
    with ProcessPoolExecutor(max_workers=4) as executor:
        q=pd.DataFrame(executor.map(audit,d[['row','job','n1','n2','p','alpha']].itertuples(index=False,name=None)))
    out=d[['row','job','study','origin','family','U','J_sim','J_hat','U_hat','SU_hat']].merge(q,on=['row','job'],validate='one_to_one')
    out['difference_large']=out.J_large-out.kernel_large
    out['difference_first']=out.J_sim-out.J_hat
    out['SU_change']=(out.SU_large-out.SU_hat).where(out.U)
    out.to_csv(U/'mc_audit.csv',index=False)
    family=out.groupby(['study','origin','family'])[['difference_first','difference_large','SU_change']].mean()
    print(family.groupby('study').mean())
    print(family.groupby(['study','origin']).mean().groupby('study').mean())

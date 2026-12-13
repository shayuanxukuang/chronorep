"""Audit the first 500-step implementation against the complete converged refit."""
from pathlib import Path
import os,ast,hashlib,json
import pandas as pd
import numpy as np
U=Path(__file__).resolve().parent
PREV=Path(os.environ.get('CHRONO_PREVIOUS','G:/pyfgsea/chronorep_revision_20261213/upstream'))

def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def diagnostics(root):
    d=pd.read_csv(root/'solver_diagnostics.csv')
    return {(r.node,lam):ast.literal_eval(r[f'MLP{lam}']) for _,r in d.iterrows() for lam in [.001,.01]}

def selected(root):
    q=pd.read_csv(root/'selection.csv',float_precision='round_trip')
    return q[(q.arm=='MLP') & q.selected].set_index('job')

def run():
    oldplan=json.loads((PREV/'plan.json').read_text())
    plan=json.loads((U/'plan.json').read_text())
    assert plan['jobs']==oldplan['jobs'] and plan['nodes']==oldplan['nodes']==237
    assert sha(PREV/'protocol.md')==sha(U/'prior_protocol.md')
    old,new=diagnostics(PREV),diagnostics(U)
    assert old.keys()==new.keys() and len(new)==474
    x,y=selected(PREV),selected(U)
    jobs=plan['jobs']
    assert len(x)==len(y)==len(jobs)==77
    outer={q['outer']:k for k,q in jobs.items()}
    assert len(outer)==77
    rows=[]
    for (node,penalty),r in new.items():
        assert r['converged'] and np.isfinite(r['loss'])
        job=outer.get(node)
        earlier=old[node,penalty]
        chosen=job is not None and y.loc[job,'param']==penalty
        before=job is not None and x.loc[job,'param']==penalty
        rows.append(dict(node=node,job=job,role='outer' if job else 'inner',penalty=penalty,
            prior_selected=before,selected=chosen,active=chosen and y.loc[job,"shrink"]<1,prior_iterations=earlier['it'],
            prior_converged=earlier['converged'],iterations=r['it'],retry=r['it']>5000,
            loss=r['loss'],gradient_max=r['gradient_max'],converged=r['converged'],message=r['message']))
    diag=pd.DataFrame(rows)
    diag.to_csv(U/'mlp_diagnostic.csv',index=False)
    def source(root):
        return pd.read_csv(root/'source_predictions.csv',float_precision='round_trip').sort_values(['job','arm','row']).reset_index(drop=True)
    oldp,newp=source(PREV),source(U)
    cols=['job','row','family','arm','day','fold']
    assert oldp[cols].equals(newp[cols])
    assert oldp[oldp.arm!='MLP'].equals(newp[newp.arm!='MLP'])
    z=oldp[oldp.arm=='MLP'].copy()
    f=newp[newp.arm=='MLP']
    z['TV']=[np.abs(np.array(a)-np.array(b)).sum()/2 for a,b in zip(z.p.map(json.loads),f.p.map(json.loads))]
    c=x[['param','shrink','alpha','inner_nll']].add_prefix('prior_').join(y[['param','shrink','alpha','inner_nll']])
    c['choice_changed']=(c.prior_param!=c.param)|(c.prior_shrink!=c.shrink)
    c['mean_TV']=z.groupby('job').TV.mean()
    c['max_TV']=z.groupby('job').TV.max()
    c.to_csv(U/'mlp_reselection.csv')
    t=pd.read_parquet(U/'records.parquet')
    r=pd.read_parquet(PREV/'records.parquet')
    assert t[t.arm!='MLP'].equals(r[r.arm!='MLP'])
    def key_table(root):
        d=pd.read_csv(root/'summary.csv',float_precision='round_trip')
        d=d[(d.arm=='MLP')&(d.metric.isin(['composition','nll','J_brier','J_gap','SU_gap','SU_brier','U_gap']))]
        return d.set_index(['study','setting','scope','aggregation','metric'])['mean']
    metrics=pd.concat([key_table(PREV).rename('prior_500'),key_table(U).rename('converged')],axis=1)
    metrics['change']=metrics.converged-metrics.prior_500
    assert metrics.notna().all().all()
    metrics.to_csv(U/'mlp_score_changes.csv')
    print(diag.groupby(['role','penalty'])[['iterations','retry','converged']].agg(['sum','max']))
    print(c[c.choice_changed].to_string())
    prior_files=['plan.json','protocol.md','freeze.json','solver_diagnostics.csv','selection.csv','source_predictions.csv','records.parquet','summary.csv']
    audit=dict(outer=len(jobs),candidates=len(new),converged=int(diag.converged.sum()),
        retry=int(diag.retry.sum()),max_iter=int(diag.iterations.max()),max_selected=int(diag[diag.selected].iterations.max()),
        active_networks=int(diag.active.sum()),max_active=int(diag[diag.active].iterations.max()),
        max_gradient=float(diag.gradient_max.max()),prior_capped=int((~diag.prior_converged).sum()),
        prior_selected_capped=int((~diag.prior_converged&diag.prior_selected).sum()),
        changed_selections=int(c.choice_changed.sum()),median_job_TV=float(c.mean_TV.median()),
        max_job_TV=float(c.mean_TV.max()),max_record_TV=float(c.max_TV.max()),
        unchanged_other_scores=int((t.arm!='MLP').sum()),prior_sha256={p:sha(PREV/p) for p in prior_files},
        current_sha256={p:sha(U/p) for p in ['mlp_diagnostic.csv','mlp_reselection.csv','mlp_score_changes.csv',*prior_files]})
    (U/'convergence.json').write_text(json.dumps(audit,indent=2))
    print(audit)

if __name__=='__main__':
    run()

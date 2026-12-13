"""Check exported rows and single-objective calculations independently of the fit."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
U=Path(__file__).resolve().parent

def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def verify():
    for path in ['plan.json','checks.json']:
        for full,expected in json.loads((U/path).read_text())['hashes'].items():
            local=U/full.replace('\\','/').split('/')[-1]
            if local.exists():
                assert sha(local)==expected,local.name
    assert sha(U/'protocol.md')==json.loads((U/'freeze.json').read_text())['Hash'].lower()
    assert sha(U/'prior_protocol.md')==json.loads((U/'freeze.json').read_text())['PriorHash'].lower()
    conv=json.loads((U/'convergence.json').read_text())
    for k,h in conv['current_sha256'].items():
        assert sha(U/k)==h,k
    assert conv['candidates']==conv['converged']==474
    assert conv['max_selected']<=5000 and conv['max_active']==1276 and conv['active_networks']==72
    assert conv['changed_selections']==0 and conv['unchanged_other_scores']==72272
    diag=pd.read_csv(U/'mlp_diagnostic.csv')
    assert diag.groupby('node').size().eq(2).all() and diag.converged.all()
    assert len(diag)==474 and diag.selected.sum()==77
    assert (diag['iterations'].le(5000)==~diag.retry).all()
    assert diag[diag.selected]['role'].eq('outer').all()
    grid=pd.read_csv(U/'selection.csv',float_precision='round_trip')
    for (job,arm),g in grid.groupby(['job','arm']):
        assert g.selected.sum()==1
        assert g.loc[g.selected,'inner_nll'].iat[0]==g.inner_nll.min()
    audit=json.loads((U/'cell_audit.json').read_text())
    for k,h in audit['sha256'].items():
        assert sha(U/k)==h,k
    assert audit['tasks']==30 and audit['maps']==90 and audit['early_cells']==561 and audit['late_cells']==5439
    assert audit['early_max_error']<1e-5
    cell_diag=pd.read_csv(U/'cell_diagnostics.csv')
    assert len(cell_diag)==90 and cell_diag.empty_rows.sum()==0 and cell_diag.correlation.min()>.95
    cell=pd.read_parquet(U/'cell_records.parquet')
    assert len(cell)==cell.row.nunique()==503 and cell.family.nunique()==371 and cell.job.nunique()==30
    assert cell[cell.deep].family.nunique()==64 and cell[cell.deep&cell.U].family.nunique()==60
    assert abs(cell[cell.deep].SU_hat*cell[cell.deep].U_hat-cell[cell.deep].J_sim).max()<1e-12
    grid=pd.read_csv(U/'cell_selection.csv',float_precision='round_trip')
    for job,g in grid.groupby('job'):
        assert g.selected.sum()==1 and g.loc[g.selected,'inner_nll'].iat[0]==g.inner_nll.min()
    s=pd.read_csv(U/'summary.csv')
    p=pd.read_csv(U/'paired.csv')
    a=pd.read_csv(U/'adaptation.csv')
    d=pd.read_parquet(U/'records.parquet')
    assert len(d)==90340
    base=d[(d.study=='LARRY') & (d.arm=='CoSpar') & (d['mode']=='cv')]
    cc=['study','job','family','row','fold','n1','n2','deep','J','U']
    assert len(cell.merge(base,on=cc,validate='one_to_one'))==503
    cs=pd.read_csv(U/'cell_summary.csv')
    for r in cs[(cs.subset=='all_cv') & (cs.arm=='Cell-CoSpar')].itertuples():
        def query(df):
            if r.scope=='all': t=df
            elif r.scope=='deep': t=df[df.deep]
            else: t=df[df.U & df.deep]
            return t.groupby('family')[r.metric].mean()
        q=query(cell)
        assert len(q)==r.families and abs(q.mean()-r.mean)<1e-12
        assert abs((q-query(base)).mean()-r.difference_from_aggregate)<1e-12
    src=pd.read_csv(U/'source_predictions.csv',float_precision='round_trip')
    shared=d[d.policy=='Shared']
    compare=src.merge(shared,on=['job','row','arm','family'],validate='one_to_one')
    assert len(compare)==len(src)==len(shared)==17240
    assert (compare.p_x==compare.p_y).all() and (compare.alpha_x==compare.alpha_y).all()
    assert d.groupby(['study','mode','row','seed']).arm.nunique().eq(5).all()
    assert d.groupby(['study','family']).fold.nunique().eq(1).all()
    assert d[(d.policy=='Shrink-half')].groupby(['arm','study','row']).size().eq(10).all()
    assert d[d.policy=='Shared'].seed.eq(-1).all()
    assert d.J.le(d.U.astype(float)).all()
    assert (d.SU_gap.notna()==(d.deep & d.U)).all()
    assert (d.deep==((d.n1>=5)&(d.n2>=5))).all()
    assert d.J_hat.between(0,1).all()
    assert d.loc[d.deep,'SU_hat'].between(0,1).all()
    assert abs((d.loc[d.deep,'SU_hat']*d.loc[d.deep,'U_hat']-d.loc[d.deep,'J_sim'])).max()<1e-12
    assert np.allclose(d.p.map(lambda v:sum(json.loads(v))),1)
    # The pilot's 0.0013 check failed for two weightings of one MLP group.
    # Preserve these results and verify a 16-fold MC precision audit independently.
    flagged=s[(s.metric=='J_MC') & (s['mean'].abs()>=.0013)]
    assert len(flagged)==2 and flagged.arm.eq('MLP').all() and flagged.study.eq('STRACK').all()
    assert flagged.setting.eq('Within').all()
    z=pd.read_csv(U/'mc_audit.csv')
    small=d[(d.arm=='MLP') & d.deep & (d['mode']=='cv')]
    via=small.merge(z,on=['job','row','family','origin','study','U'],validate='one_to_one')
    assert len(via)==len(small)==len(z)
    assert np.allclose(via.J_sim_x,via.J_sim_y) and np.allclose(via.J_hat_x,via.J_hat_y)
    assert np.allclose(z.J_large-z.kernel_large,z.difference_large)
    assert np.allclose(z.SU_large*z.U_large,z.J_large)
    assert np.allclose(z.SU_change[z.U],(z.SU_large-z.SU_hat)[z.U])
    family=z.groupby(['study','origin','family'])[['difference_first','difference_large','SU_change']].mean()
    for vals in [family.groupby('study').mean(),family.groupby(['study','origin']).mean().groupby('study').mean()]:
        assert vals.difference_large.abs().max()<.0013
        assert vals.SU_change.abs().max()<.0013
    d['setting']=np.where(d['mode']=='cv','Within',np.where(d.policy=='Shared','Transfer','Shrink-half'))
    for k,v in d.groupby(['study','setting']):
        h=v.groupby(['arm','origin','family']).nll.mean()
        agg=dict(origin_equal=h.groupby(['arm','origin']).mean().groupby('arm').mean(),
                 family_equal=h.groupby('arm').mean())
        for label,val in agg.items():
            sel=lambda frame:frame[(frame.study==k[0]) & (frame.aggregation==label)&(frame.metric=='nll')]
            summary=sel(s)
            pairs=sel(p)
            def vals(name):
                return summary[summary.setting==name].set_index('arm')['mean'].sort_index()
            assert np.allclose(val,vals(k[1]))
            for arm in ('Ridge','KNN'):
                q=pairs[(pairs.setting==k[1])&(pairs.reference==arm)].set_index('arm')
                assert np.allclose((val-val[arm]).loc[q.index],q.difference)
            if k[1]=='Shrink-half':
                act=sel(a).set_index('arm').shrink_minus_shared
                assert np.allclose((val-vals('Transfer')).loc[act.index],act)
    files=['summary.csv','paired.csv','by_draw.csv','adaptation.csv','fig_upstream.pdf','fig_upstream.png',
           'records.parquet','tables.py','plot.py','methods.tex','results.tex','verify.py','README.md']
    files+=[k.name for k in U.iterdir() if k.is_file() and k.name not in files+['verification.json'] and k.suffix in ['.py','.csv','.json','.md','.parquet']]
    files+=['inputs/'+p.name for p in (U/'inputs').glob('*.json')]
    files=sorted(f for f in set(files) if f not in ('methods.tex','results.tex') or (U/f).is_file())
    audit=dict(rows=len(d),cell_map_rows=len(cell),cell_map_families=cell.family.nunique(),mlp_converged=len(diag),family_units=len(d[['study','family']].drop_duplicates()),
               checks='passed',sha256={f:sha(U/f) for f in files})
    (U/'verification.json').write_text(json.dumps(audit,indent=2))
    print(audit['rows'],audit['family_units'],audit['checks'])
if __name__=='__main__':
    verify()

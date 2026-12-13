"""Offline verification of the revision. Does not write to, or retrain, any model."""
import sys, hashlib, json, csv, io, re, zipfile
from pathlib import Path
base=Path(__file__).resolve().parent
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def js(f):return json.loads((base/f).read_text(encoding="utf8"))
def verify():
    if not __debug__:raise RuntimeError('Run without -O')
    if (base/"MANIFEST.json").is_file():
        spec=js('MANIFEST.json')
        for f,d in spec.items():assert sha(base/f)==d,f
        print("Release files verified",len(spec))
    if "--hash-only" in sys.argv:return
    import numpy as np
    import pandas as pd
    def frame(f):return pd.read_csv(base/(f+'.csv'))
    s=frame('tables/history_pairs_strata')
    assert len(s)==13 and (s.exact_size_true>0).all() and (s.exact_size_wrong<0).all()
    t=frame("biology/records")
    assert len(t)==1986 and t.groupby(['study','family']).ngroups==1717 and (t.minimum>=2).sum()==930
    for f,d in js('biology/data/sources.json').items():
        f=f.replace('\\','/').split('/')
        dest='biology/data/'+(f[-1].split('.')[0]+'/cells.npz' if f[-2]=='early' else '/'.join(f[-2:]))
        assert sha(base/dest)==d,dest
    p=frame("biology/pairs").query("scope=='overall' and minimum==2")
    b=frame("biology/summary").query("scope=='overall' and minimum==2").set_index("study")
    np.testing.assert_allclose(p.groupby("study").signed_D.sum().sort_index(), b.D.sort_index())
    np.testing.assert_equal(p.groupby("study").discordant.sum().sort_index().to_numpy(),b.discordant_records.sort_index().to_numpy())
    g=frame('upstream/summary').query("setting=='Within' and metric=='SU_gap' and aggregation=='family_equal' and scope=='conditional_deep'")
    assert len(g)==15 and (g['mean']>0).all() and g.arm.nunique()==5
    assert [round(100*v,1) for v in (g["mean"].min(),g["mean"].max())]==[13.8,21.5]
    u=frame("upstream/adaptation").query("aggregation=='origin_equal' and metric=='nll'")
    assert len(u)==10 and (u.high<0).all()
    for (st,arm),q in u.groupby(["study","arm"]):
        if arm=="Ridge":
            orig=frame('tables/summary').query("scope=='origin_equal' and m==16 and study==@st").set_index('method')
            assert abs(q.shrink_minus_shared.iloc[0]-(orig.loc['Shrink-half','nll']-orig.loc['Frozen','nll']))<1e-9
    f=frame("theory/results/phase").query("design=='grid'")
    assert len(f)==144 and f.resolved.sum()==118 and not f[f.w==.5].resolved.any()
    z=js("theory/results/complete.json")
    assert z['fits']==876000
    for item,d in z['sha256'].items():assert sha(base/"theory/results"/item)==d,item
    assert sha(base/'precapture/PLAN.md')==js("precapture/fitting.json")['plan_sha256']
    h=frame("precapture/yield")
    assert len(h)==30 and np.allclose(h.hit,h.recovered*h.agreement_if_recovered)
    a=frame("precapture/paired").query("reference in ['Recovery','Direct']")
    assert len(a)==12 and ((a.lo<=0)&(a.hi>=0)).all()
    k=js("precapture/audit.json")
    assert k["early_families"]==18484 and k['rows']==49297
    j=js("software/verification.json")
    assert sha(base/"software"/"dist"/j["wheel"])==j["sha256"]
    assert sum(r["fits"] for r in j["replay"])==175 and all(max(r['max_abs_error'].values())==0 for r in j["replay"])
    ref=pd.read_parquet(base/"tables/predictions.parquet")
    assert len(ref)==4348 and set(ref.method)=={'Shrink-half'}
    if (base/"ChronoRep.tex").exists():
        paths=re.findall(r'\\input\{(.*?)\}',(base/'ChronoRep.tex').read_text(encoding='utf8'))
        tex='\n'.join((base/(f+'.tex')).read_text(encoding='utf8') for f in paths)
        bib=js('paper/references.json')
        assert len(bib)>=53 and set(bib)=={k for item in re.findall(r'\\cite\{(.*?)\}',tex) for k in item.split(',')}
        assert not re.search(r'\\(?:emph|texttt|textbf)\{Both\}|\bBoth\s*(?:&|model|method|predictor)\b|continuation margin|investment',tex)
        assert tex.count(r'\begin{figure}')==7 and tex.count(r'\begin{table}')==3
    c=js("invivo/data/cohort.json")
    assert c['total_cells']==c['unique_sample_cell']==34435
    assert [c[k] for k in ('early_families','both_recipients_and_early','with_any_component_overlap')]==[414,27,26]
    assert c['component_cluster_sizes']==[24,2,1]
    assert sha(base/'invivo/data/paired.npz')==c['data_sha256']
    assert sha(base/'invivo/identity/support.csv.gz')==js('invivo/identity/input.json')['support_sha256']
    assert sha(base/'invivo/PLAN.md')==(base/'invivo/PLAN.sha256').read_text().strip().lower()
    v=frame('invivo/observations')
    assert v.family.nunique()==len(v)==27
    q=v[v.minimum>=5]
    assert (len(q),int(q.U.sum()),int(q.J.sum()),q.block.nunique())==(16,14,10,1)
    np.testing.assert_allclose([v.D.mean(),q.D.mean()],[.03984022,.05694737],atol=1e-7)
    t=frame('invivo/sensitivity').query("cut==5").set_index('rule')
    assert t.loc['omit_241','resolved']==8 and t.loc['omit_241','discordant']==0
    np.testing.assert_allclose(t.loc[['all','omit_241'],'gap'],[.23576633,-.04038412],atol=1e-7)
    t=frame('transfer/scores').query("rule=='code'").set_index('method')
    np.testing.assert_allclose(t.loc[['frozen_shared','shrink_half','population_half'],'nll'],[7.384,5.638,5.549],rtol=0,atol=.00051)
    d=frame('upstream/mlp_diagnostic')
    assert len(d)==474 and d.converged.all() and d.active.sum()==72
    assert (d.iterations>5000).sum()==2 and d[d.active].iterations.max()==1276
    t=frame('upstream/cell_summary').query("subset=='all_cv' and metric=='SU_gap'").set_index('arm')
    assert t.loc['Cell-CoSpar','families']==60
    np.testing.assert_allclose(t.loc[['Cell-CoSpar','CoSpar'],'mean'],[.212386,.214047],atol=1e-6)
    if (base/"ChronoRep.tex").exists():
        supp=(base/'paper/supplement.tex').read_text(encoding='utf8')
        assert supp.count(r'\begin{figure}')==1 and r'\label{fig:early}' in supp
        tex=(base/'ChronoRep.tex').read_text(encoding='utf8')+'\n'+tex
        assert 'Manuscript for author review' not in tex
        assert all(r'\section{'+name+'}' in tex for name in ('Background','Data Description','Analyses','Discussion','Potential Implications','Methods','Availability of Source Code and Requirements','Data Availability'))
        assert r'\section{Introduction}' not in tex and r'\section{Results}' not in tex
        assert 'https://github.com/shayuanxukuang/chronorep' in tex and 'MIT' in tex
        assert (base/'LICENSE').read_bytes()==(base/'software/LICENSE').read_bytes()
        assert 'license = "MIT"' in (base/'software/pyproject.toml').read_text(encoding='utf8')
        abstract=tex.split(r'\section*{Abstract}',1)[1].split(r'\medskip',1)[0]
        assert len(abstract.split())<=250 and all(r'\textbf{'+s+'}' in abstract for s in ('Background','Results','Conclusions'))
        si=(base/'Supplementary_Information.tex').read_text(encoding='utf8')
        assert r'\input{paper/byline}' in si and paths.count('paper/byline')==1
        assert 'Kuanghao Wang' in tex and 'Hong Shi' in tex and 'mailto:shih@kust.edu.cn' in tex
        assert 'Institute of Primate Translational Medicine, Kunming University of Science and Technology, Kunming 650500, China' in tex
        assert 'The authors received no specific funding for this work.' in tex
        assert 'The authors declare no competing interests.' in tex
        assert 'https://github.com/shayuanxukuang/pyfgsea-TED' in tex and '10.5281/zenodo.21403133' in tex
        assert 'ted-v1.0.0' in tex and 'separate reproducibility archive' in tex
        assert all((base/(f+'.pdf')).stat().st_size>100000 for f in ('ChronoRep','Supplementary_Information'))
    # Figure-data consistency checks, with no refits or resampling.
    records=frame("biology/records").query("minimum>=2")
    assert (records.D < -1e-12).sum()==244 and (records.study=="STRACK").sum()==314
    family=frame("tables/fig2c_families")
    bins=frame("tables/fig2c_bins")
    assert len(family)==242 and family.records.sum()==257
    assert not family.duplicated(["study","family"]).any()
    assert bins.families.tolist()==[49,50,49,22,21,21,10,10,10]
    np.testing.assert_allclose(family.groupby(["study","tertile"])[["predicted","observed"]].mean(),
                               bins.set_index(["study","tertile"])[["predicted","observed"]],atol=1e-12)
    pair_map=frame("tables/fig3a_matrix")
    assert len(pair_map)==174 and not pair_map.duplicated(["study","x","y"]).any()
    np.testing.assert_array_equal(pair_map.groupby("study").discordant_records.sum().to_numpy(),
                                  b.discordant_records.sort_index().to_numpy())
    curve=frame("tables/fig6_budget_curves")
    anchor=curve.query("budget_percent==20").merge(frame("precapture/scores"),
                  on=["study","occasion","method"],validate="one_to_one",suffixes=("_curve","_reported"))
    assert len(curve)==3270 and len(anchor)==18 and curve.budget_percent.between(5,50).all()
    for metric in ("hit","lift"):
        np.testing.assert_allclose(anchor[metric+"_curve"],anchor[metric+"_reported"],rtol=1e-12)
    codes=frame("tables/fig7a_codes")
    assert (len(codes),codes.tie.sum(),codes.discordant.sum(),codes.tag241.sum())==(16,2,4,7)
    assert codes.loc[codes.discordant,"tag241"].all()
    assert set(codes.family)==set(q.family)
    assert round((codes.E2_HSC_pct-codes.E3_HSC_pct).mean(),1)==12.8
    if (base/"Figures.tex").is_file():assert (base/"Figures.tex").read_text(encoding="utf8").count(r"\captionof{figure}")==10
    new=frame('controls/paired')
    z=new.query("scope=='origin_equal' and m==16").set_index(["method","reference","study"])
    def contrast(a,b):
        return z.loc[[(a,b,s) for s in ('LARRY','STRACK')]]
    pop=contrast("Shrink-half","Local-pop-half")
    np.testing.assert_allclose(pop.nll,[-.60268,-.25091],atol=.00001)
    assert (pop.nll_hi<0).all()
    off=contrast("Shrink-half","Offset-RNA-half")
    assert (off.nll_lo<0).all() and (off.nll_hi>0).all()
    for a,b in [("Local-pop-half","Local-pop"),("Offset-RNA-half","Offset-RNA"),("Beta-mean","Fitted"),("Beta-mean","Mean-half-T")]:
        assert np.abs(contrast(a,b).composition).max()<1e-12
    b=new.query("scope in ['origin_equal','common_32'] and method=='Beta-mean' and reference in ['Mean-half-T','Fitted']")
    assert len(b)==24 and (b.nll<0).all()
    t=frame("regularization/results/scores")
    a=t.query("subset=='all' and m==16 and depth==50").set_index("w")
    np.testing.assert_allclose(a.loc[.9,["mle_half","beta_half"]].to_numpy(float),[.401799,-.296477],atol=1e-6)
    assert a.loc[.5,"beta_half_lo"]>0 and a.loc[.9,"beta_half_hi"]<0
    raw=pd.read_parquet(base/"regularization/results/trials.parquet")
    assert len(raw)==60000 and raw.post.between(0,1,inclusive="neither").all()
    reg=js('regularization/results/audit.json')
    assert max(reg['quadrature_max_error'].values())<1e-10
    sh=frame('screen_half/paired').query("reference in ['Recovery','Direct','Marginal']")
    assert len(sh)==18 and (sh.lo<=0).all() and (sh.hi>=0).all()
    e=frame("screen_half/scores").query("method=='MarginalHalf'")
    assert len(e)==6 and (e.prediction.iloc[:3]<e.prevalence.iloc[:3]).all()
    np.testing.assert_allclose(e.hit.iloc[:3],[.14806378,.14566780,.036209],atol=.000002)
    assert len(frame("screen_half/curves"))==545
    x=frame('screen_half/stability').query("method=='MarginalHalf'")
    assert len(x)==3 and (x.fresh_hit-x.primary_hit).abs().max()<.0029
    assert (base/"examples/larry/expected/calibration.png").is_file()
    print("Verified matched controls, conditional prior, 60,000 simulation fits and pre-capture predictions.")
    print("Passed figure checks for record distances, calibration bins, leader pairs, 20% screening and recipient codes.")
    print("Passed controls, family counts, cell graphs, MLP convergence, recipient sensitivity, transfer, simulations, pre-capture, wheel and applicable document checks.")
if __name__=='__main__':verify()

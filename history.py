"""Rebuild the two historical figures without refitting any model.

python history.py --runs G:/insect/MitoFormer/runs   # refresh tables from originals
python history.py                                   # draw from included tables

Input paths in tables/history_sources.csv are relative to --runs. Original rows
are counted from 1 excluding headers. The source tables preserve their original
sign conventions. The figure code converts error differences to reductions.
"""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
TABLES = BASE / "tables"
FIGURES = BASE / "figures"
STUDIES = ["CellTag", "LARRY", "STRACK"]
SCENARIOS = ["strict_RNA_only", "strict_ATAC_only", "paired_both"]
RIDGES = ["ridge_R", "ridge_A", "ridge_average"]
ROOTS = {
    "pool": "ted_chronopool_upgrade_20261005/internal/summary",
    "modal": "ted_incomplete_lineage_forecast_20261006/modeling",
    "old": "chrono_rep_20261003/lsk/rna/joint_models",
    "pairs": "chrono_rep_bib_round1_20261212/reproduce/outputs",
    "early": "chrono_rep_bib_round2_20261212",
    "gaps": "chrono_rep_stability_20261212",
}
INDEX = {
    "cohorts": ("1A, 2D", "Study-specific early denominator, sister families, records and family-weighted J"),
    "rna": ("1A, 2D", "P and E use population and early RNA means. S, I and H denote shared, independent and half mixture. D denotes depth only."),
    "rna_differences": ("1A, 2D", "First minus second model. Figures display the negative of this difference. cv holds out families. transfer holds out origins."),
    "energy": ("1B", "Ridge baseline, nonlinear mean correction and selected particle form. mean3 averages query losses across seeds."),
    "energy_differences": ("1B", "Particle minus reference energy. The plotted reduction is the opposite sign."),
    "inputs": ("1C, 1D", "Disjoint CellTag early RNA and ATAC assay patterns by family role"),
    "deployment": ("1C", "Five-program MSE and composition Brier score by assay. Strict patterns are disjoint, alternative paired views overlap."),
    "deployment_differences": ("1C", "Shared predictor minus reference. Plot shows the opposite sign for the three observed patterns."),
    "programs": ("1D", "Five individual programs with full training-set scaling"),
    "program_differences": ("1D", "Shared predictor minus branch prior. Plot shows the opposite sign. Intervals are marginal."),
    "pairs": ("2A", "Independent minus shared NLL. Use exact_size_true and exact_size_wrong on the same eligible families."),
    "pairs_strata": ("2A", "Same matched comparison by stratum. eligible_count is a record count."),
    "old_scores": ("2A context", "Original frozen family-specific means in CellTag, distinct from the population model in 2A"),
    "old_contrasts": ("2A context", "Original paired NLL differences for the selected and fixed models in CellTag"),
    "old_coverage": ("2A context", "Nominal 90% distance intervals for original CellTag models"),
    "disagreement": ("2B", "All eligible families at each minimum depth. Residual subtracts the common well offset from D."),
    "labels": ("2B", "Fine to grouped class mapping within each study"),
    "heterogeneity": ("2B context", "H adds early RNA variation to B. Difference in squared prediction loss H minus B for D."),
    "deep_rates": ("2C", "Observed rates and predictions at actual depths of at least five in each well"),
    "deep_gaps": ("2C", "Predicted minus observed. Plot uses U, S_given_U and J in percentage points. Other rows decompose J on a common denominator."),
    "transfer_top20": ("2D context", "Source holdout ranking at 20% of family weight. Single-rule intervals, no paired ranking differences."),
    "sources": ("1, 2", "Original input paths relative to --runs, sizes and SHA-256. input_row in extracted tables excludes headers."),
}


def path(key):
    return TABLES / f"history_{key}.csv"


def extract(runs):
    """Retain real source keys, including model, task, cohort and row number."""
    inputs = []

    def source(key, group, filename):
        rel = Path(ROOTS[group]) / filename
        p = runs / rel
        inputs.append(dict(table=path(key).name, source=rel.as_posix(),
                           bytes=p.stat().st_size, sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
        return p

    def take(key, group, filename, condition=None, fields=None):
        src = source(key, group, filename)
        data = pd.read_csv(src, sep="\t" if src.suffix == ".tsv" else ",", float_precision="round_trip")
        data.insert(0, "input_row", np.arange(1, len(data) + 1))
        if condition:
            data = data.query(condition)
        if fields:
            data = data[["input_row"] + fields]
        assert len(data), src
        data.to_csv(path(key), index=False)
        return data

    take("energy", "pool", "PRIMARY_POINTS.csv",
         "form in ['ridge','mean_mlp','particle_no_extra'] and "
         "seed in ['mean3','reference'] and scope in ['short','long','all']")
    take("energy_differences", "pool", "PAIRED_DIFFERENCES.csv",
         "a == 'particle_no_extra' and b in ['mean_mlp','ridge'] and "
         "scope in ['short','long','all'] and metric == 'energy' and seed == 'mean3'")
    take("inputs", "modal", "COHORT_COUNTS.csv")
    take("deployment", "modal", "POINTS.csv",
         "role == 'test' and model in ['branch_prior','ridge_R','ridge_A','ridge_average',"
         "'fulljoint','joint_R1022','joint_A375']")
    take("deployment_differences", "modal", "PAIRED_DIFFERENCES.csv",
         "role == 'test' and reference in ['branch_prior','ridge_R','ridge_A','ridge_average',"
         "'joint_R1022','joint_A375']")
    take("programs", "modal", "PROGRAM_POINTS.csv",
         "role == 'test' and scenario in ['strict_RNA_only','strict_ATAC_only','paired_both'] "
         "and model in ['fulljoint','branch_prior']")
    take("program_differences", "modal", "PROGRAM_DIFFERENCES.csv",
         "role == 'test' and scenario in ['strict_RNA_only','strict_ATAC_only','paired_both'] "
         "and reference == 'branch_prior'")
    take("old_scores", "old", "SCORES.tsv")
    take("old_coverage", "old", "DISTRIBUTION_SCORES.tsv")
    take("old_contrasts", "old", "STRONG_COMPARISONS.tsv")
    pairs = take("pairs", "pairs", "control.csv")
    take("pairs_strata", "pairs", "control_by_stratum.csv")
    # Confirm the two gains use precisely the same eligible records and weights.
    raw = pd.read_csv(source("pairs", "pairs", "control_family.csv"))
    names = ["exact_size_true", "exact_size_wrong"]
    assert raw[names].isna().nunique(axis=1).eq(1).all()
    matched = raw.dropna(subset=names).groupby(["study", "family"])[names].mean()
    np.testing.assert_allclose(matched.groupby(level=0).mean(), pairs[names])
    np.testing.assert_array_equal(matched.groupby(level=0).size(), pairs.eligible_families)
    baseline = []
    for study, filename, field in [
        ("CellTag", "celltag/PROVENANCE.json", "stats.called_early_rna_families"),
        ("LARRY", "larry/AUDIT.json", "D2_eligible_families"),
        ("STRACK", "strack/PROVENANCE.json", "baseline"),
    ]:
        file = source("cohorts", "early", "inputs/" + filename)
        value = json.loads(file.read_text(encoding="utf-8-sig"))
        for part in field.split("."):
            value = value[part]
        baseline.append(dict(study=study, original_field=field, early_families=value))
    scores = take("rna", "early", "results/SUMMARY.csv",
                  "scope == 'overall' and model in ['ES','EI','PS','D','EH']")
    cohort = scores.query("mode == 'cv' and model == 'ES'")
    pd.DataFrame(baseline).merge(cohort[["study", "families", "records", "event"]], on="study",
                                 validate="one_to_one").to_csv(path("cohorts"), index=False)
    take("rna_differences", "early", "results/CONTRASTS.csv",
         "scope == 'overall' and ((metric == 'mse' and contrast == 'ES-PS') or "
         "(metric == 'brier' and contrast in ['ES-EI','ES-PS','ES-D']))")
    take("transfer_top20", "early", "results/DECISIONS.csv",
         "scope == 'overall' and mode == 'transfer' and rule == 'top20' and model in ['ES','EH','D']")
    take("labels", "gaps", "counts/LABELS.csv")
    take("disagreement", "gaps", "counts/DECOMPOSITION.csv", "scope == 'overall'",
         ["study", "minimum", "records", "families", "fine_neg"] +
         [quantity + suffix for quantity in ("fine_R2", "fine_V", "fine_D", "fine_shift",
                                              "fine_residual", "coarse_D", "coarse_shift", "coarse_residual")
          for suffix in ("", "_lo", "_hi")])
    take("deep_gaps", "gaps", "events/results/GAP_DECOMPOSITION.csv",
         "mode == 'cv' and scope == '5+' and model == 'ES'")
    take("deep_rates", "gaps", "events/results/SUMMARY.csv",
         "mode == 'cv' and scope == 'depth' and level == '5+' and model == 'ES' and d == 0")
    take("heterogeneity", "gaps", "prediction/COMPARISON.csv", "scope == 'overall' and target == 'fine_D'")
    pd.DataFrame(inputs).to_csv(path("sources"), index=False)
    pd.DataFrame([dict(table=path(key).name, figure=figure, description=description)
                  for key, (figure, description) in INDEX.items()]).to_csv(path("index"), index=False)


def one(df, **filters):
    for key, value in filters.items():
        df = df.loc[df[key] == value]
    if len(df) != 1:
        raise ValueError(f"Expected one row for {filters}, found {len(df)}")
    return df.iloc[0]


def check(t):
    eq = np.testing.assert_allclose
    cohort = t["cohorts"].set_index("study").loc[STUDIES]
    eq(cohort[["early_families", "families", "records"]],
       [[1756, 524, 524], [2643, 371, 503], [14085, 822, 959]])
    eq(t["inputs"].groupby("role").families.sum().loc[["train", "val", "test"]], [1253, 169, 358])
    for x in t["energy_differences"].itertuples():
        a, b = [one(t["energy"], study=x.study, scope=x.scope, form=m) for m in [x.a, x.b]]
        eq(a.energy - b.energy, x.delta, atol=1e-12)
        assert a.is_selected and a.families == b.families == x.families
    for x in t["deployment_differences"].itertuples():
        a, b = [one(t["deployment"], scenario=x.scenario, inference_mode=x.inference_mode, model=m)
                for m in [x.model, x.reference]]
        eq(a.program_standardized_MSE - b.program_standardized_MSE, x.program_MSE_difference, atol=1e-12)
        eq(a.composition_Brier - b.composition_Brier, x.composition_Brier_difference, atol=1e-12)
        assert a.families == b.families == x.families
    for x in t["program_differences"].itertuples():
        a, b = [one(t["programs"], scenario=x.scenario, program=x.program, model=m)
                for m in [x.model, x.reference]]
        eq(a.standardized_MSE - b.standardized_MSE, x.MSE_difference, atol=1e-12)
    for x in t["rna_differences"].itertuples():
        a, b = [one(t["rna"], study=x.study, mode=x.mode, model=m) for m in x.contrast.split("-")]
        eq(a[x.metric] - b[x.metric], x.delta, atol=1e-12)
        assert a.families == b.families == x.families
    for x in t["deep_rates"].itertuples():
        y = one(t["deep_gaps"], study=x.study, term=x.event)
        eq(x.prob - x.observed, y.gap, atol=1e-12)
        assert x.families == y.families and x.records == y.records
    for study in STUDIES:
        components = [one(t["deep_gaps"], study=study, term=name).gap for name in
                      ("unique_term", "agreement_term", "smoothing")]
        eq(sum(components), one(t["deep_gaps"], study=study, term="J").gap, atol=1e-12)
    diff = t["disagreement"]
    eq(diff.fine_R2 - diff.fine_V, diff.fine_D)
    eq(diff.fine_D - diff.fine_shift, diff.fine_residual)
    eq(diff.coarse_D - diff.coarse_shift, diff.coarse_residual)
    eq(diff.loc[diff.minimum == 2, ["records", "fine_neg"]].sum(), [930, 244])
    stratum = t["pairs_strata"]
    assert len(stratum) == 13 and (stratum.exact_size_true > 0).all() and (stratum.exact_size_wrong < 0).all()
    old = t["old_scores"]
    eq(one(old, model="shared_dm").joint_nll - one(old, model="independent_dm").joint_nll,
       one(t["old_contrasts"], model="selected", reference="independent_dm").mean_joint_nll_difference)
    eq(t["transfer_top20"].retained, 0.2)


def figure1(t):
    """Supplementary Fig. S1. All contrasts and their intervals are frozen."""
    import journal_style as js
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    js.setup()
    fig=plt.figure(figsize=(7.1,4.53))
    axes=[fig.add_axes(b) for b in [(.09,.609,.365,.313),(.585,.609,.385,.313),
                                      (.09,.119,.365,.313),(.632,.119,.256,.313)]]
    for x,y,s in [(.008,.967,'a'),(.509,.967,'b'),(.008,.477,'c'),(.509,.477,'d')]:
        fig.text(x,y,s,weight='bold',size=10,ha='left',va='center',color='black')
    def setup(ax, labels, ylim, ticks, ylabel):
        ax.set(xlim=(-.5,2.5),ylim=ylim,yticks=ticks,ylabel=ylabel)
        ax.set_xticks(range(3),labels)
        ax.axhline(0,lw=.6,ls=(0,(4,3)),c='#666666',zorder=0)
    def estimate(ax,x,j,delta,lo,hi,bar=False):
        y,low,high=-delta,-hi,-lo
        color=[js.BLUE,js.RED][j]
        assert ax.get_ylim()[0] <= low <= y <= high <= ax.get_ylim()[1]
        if bar:
            ax.bar(x,y,.305,facecolor=color if j==0 else 'white',hatch=None if j==0 else '////',
                   edgecolor=color,lw=.8,zorder=1)
        ax.errorbar(x,y,yerr=[[y-low],[high-y]],fmt='none' if bar else ['o','s'][j],
                    capsize=2.1,capthick=.8,elinewidth=.85,color='black' if bar else color,
                    markersize=4.2,markerfacecolor=color if j==0 else 'white',zorder=3)
    def legend(ax,labels,bars=False):
        if bars:
            handles=[Rectangle((0,0),1,1,edgecolor=js.BLUE,facecolor=js.BLUE),
                     Rectangle((0,0),1,1,edgecolor=js.RED,facecolor='white',hatch='////')]
        else:
            handles=[Line2D([],[],ls='none',marker=m,color=c,ms=4.2,
                            markerfacecolor=c if i==0 else 'white')
                     for i,(m,c) in enumerate([('o',js.BLUE),('s',js.RED)])]
        ax.legend(handles,labels,ncol=2,loc='lower center',bbox_to_anchor=(.50,1.046),
                  borderaxespad=0,borderpad=0,handlelength=1.18)
    a,b,c,d=axes
    setup(a,STUDIES,(-.056,.224),np.arange(-.05,.201,.05),'Reduction in composition MSE')
    for i,study in enumerate(STUDIES):
        for j,mode in enumerate(('cv','transfer')):
            if study=='CellTag' and j==1: continue
            r=one(t['rna_differences'],study=study,mode=mode,metric='mse')
            estimate(a,i+((j-.5)*.345 if i else 0),j,r.delta,r.lo,r.hi,True)
    legend(a,['Family held out','Source held out'],True)
    setup(b,['LARRY\nshort','LARRY\nlong','CellTag'],(-.055,.244),
          np.arange(-.05,.21,.05),'Reduction in energy score')
    for i,(study,scope) in enumerate([('larry','short'),('larry','long'),('lsk','all')]):
        for j,ref in enumerate(['ridge','mean_mlp']):
            r=one(t['energy_differences'],study=study,scope=scope,b=ref)
            estimate(b,i+(j-.5)*.25,j,r.delta,r.low,r.high)
    legend(b,['vs ridge','vs nonlinear mean'])
    setup(c,['RNA only\n(n = 251)','ATAC only\n(n = 73)','Paired\n(n = 34)'],
          (-.146,.47),np.arange(-.1,.41,.1),'Reduction in program MSE')
    for i,(scen,ridge) in enumerate(zip(SCENARIOS,RIDGES)):
        for j,ref in enumerate(['branch_prior',ridge]):
            r=one(t['deployment_differences'],scenario=scen,reference=ref)
            estimate(c,i+(j-.5)*.25,j,r.program_MSE_difference,
                     r.program_difference_low,r.program_difference_high)
    legend(c,['vs branch mean','vs ridge'])
    keys=['secondary_granule','interferon_alpha','cytosolic_ribosome','e2f_cell_cycle','oxidative_phosphorylation']
    data=np.full((5,3),np.nan)
    for i,key in enumerate(keys):
        for j,scen in enumerate(SCENARIOS):
            r=one(t['program_differences'],program=key,scenario=scen)
            data[i,j]=-r.MSE_difference
            if r.difference_low*r.difference_high>0:
                d.scatter(j+.5,i+.5,s=24,marker='*',facecolor='black',edgecolor='black',lw=.32,zorder=3)
    # A light, continuous two-sided scale keeps the black interval marks legible.
    cm=LinearSegmentedColormap.from_list('mse',[(0,'#edb582'),(.125,'white'),(1,'#408abe')])
    norm=Normalize(-.1,.7)
    mesh=d.pcolormesh(data,norm=norm,cmap=cm,linewidth=.42,edgecolors='white')
    d.set_xlim(0,3); d.set_ylim(5,0)
    d.set_xticks(np.arange(3)+.5,['RNA','ATAC','Paired'])
    d.set_yticks(np.arange(5)+.5,['Granules','IFN-α','Ribosome','E2F / cycle','OXPHOS'])
    d.spines[['right','top']].set_visible(True)
    cax=fig.add_axes([.907,.119,.014,.313])
    cb=fig.colorbar(mesh,cax=cax,ticks=[-.1,0,.2,.4,.6])
    cb.ax.tick_params(labelsize=6.9,length=2.4)
    d.text(.5,1.057,'MSE reduction vs branch mean',transform=d.transAxes,fontsize=7.4,ha='center',va='bottom')
    js.save(fig,FIGURES/'fig1')
    plt.close(fig)


def figure2():
    from pair_plot import main
    main()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, help="Regenerate historical evidence tables from the original runs")
    parser.add_argument('--supplement-only',action='store_true',help='Only redraw Supplementary Fig. S1')
    args = parser.parse_args()
    TABLES.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    if args.runs:
        extract(args.runs)
    tables = {p.stem[8:]: pd.read_csv(p) for p in TABLES.glob("history_*.csv")}
    check(tables)
    print("Passed historical checks for cohort membership totals, contrast arithmetic, pairing, D and event gaps.")
    figure1(tables)
    if not args.supplement_only: figure2()

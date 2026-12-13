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


INK, TEAL, ORANGE = "#182F46", "#007F79", "#BF562F"
MUTED, GRID = "#486277", "#DDE4E9"
MARKERS = [(TEAL, "o"), (ORANGE, "s"), (INK, "D")]
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.4, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": INK, "text.color": INK,
    "pdf.fonttype": 42, "axes.unicode_minus": True,
})


def panel(fig, index, title, legend, labels, limits, ticks, xlabel, pad=0.86):
    """Two-by-two layout in physical units to give panels common baselines."""
    col, row = index % 2, index // 2
    x = 0.035 + col * 3.56
    top = 5.53 - row * 2.82
    fig.text(x / 7, top / 5.62, chr(65 + index), color=TEAL, va="top", size=11, weight="bold")
    fig.text((x + .23) / 7, top / 5.62, title, size=9.8, weight="bold", va="top")
    if legend:
        handles = [Line2D([], [], linestyle="", marker=m, color=c, markersize=4.5,
                          label=label) for (c, m), label in zip(MARKERS, legend)]
        fig.legend(handles=handles, loc="upper left", ncol=len(handles), frameon=False,
                   bbox_to_anchor=(x / 7, (top - .24) / 5.62), borderaxespad=0,
                   borderpad=0, handletextpad=.27, handlelength=1, columnspacing=1.1,
                   fontsize=8.25)
    ax = fig.add_axes([(x + pad) / 7, (top - 2.17) / 5.62, (3.28 - pad) / 7, 1.675 / 5.62])
    if not labels:
        return ax
    ax.set_yticks(np.arange(len(labels)), labels, fontsize=8.35)
    ax.set_ylim(len(labels) - .50, -.50)
    ax.set_xticks(ticks)
    ax.set_xlim(*limits)
    ax.tick_params(axis="both", length=0, pad=4)
    ax.tick_params(axis="x", labelsize=8.1)
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.grid(axis="x", color=GRID, lw=.6)
    for y in np.arange(.5, len(labels) - .5):
        ax.axhline(y, color=GRID, lw=.55, zorder=-1)
    ax.set_axisbelow(True)
    ax.axvline(0, color="#768A9B", lw=.85, zorder=0)
    ax.set_xlabel(xlabel, labelpad=4, fontsize=8.6)
    return ax


def point(ax, j, y, value, lo=None, hi=None):
    color, marker = MARKERS[j]
    if lo is not None:
        assert ax.get_xlim()[0] <= lo <= hi <= ax.get_xlim()[1], (lo, hi)
        ax.plot([lo, hi], [y, y], color=color, lw=1.35, solid_capstyle="round", zorder=2)
    ax.plot(value, y, color=color, marker=marker, ms=5.2, mew=.55, mec="white", zorder=3)


def save(fig, number):
    name = FIGURES / f"fig{number}"
    fig.savefig(name.with_suffix(".pdf"), metadata={"CreationDate": None})
    fig.savefig(name.with_suffix(".png"), dpi=300)
    plt.close(fig)


def figure1(t):
    fig = plt.figure(figsize=(7, 5.62))
    ax = panel(fig, 0, "Sister composition from early RNA", ["Family held out", "Source held out"],
               STUDIES, (-.055, .29), [-.05, 0, .05, .10, .15, .20],
               "Squared error reduction vs population", pad=.72)
    for i, study in enumerate(STUDIES):
        for j, mode in enumerate(["cv", "transfer"]):
            if study == "CellTag" and mode == "transfer":
                continue
            r = one(t["rna_differences"], metric="mse", study=study, mode=mode)
            base = one(t["rna"], study=study, mode=mode, model="PS").mse
            y = i + (0 if i == 0 else (-.17 if j == 0 else .17))
            point(ax, j, y, -r.delta, -r.hi, -r.lo)
            text = f"{-100*r.delta/base:+.1f}%".replace("-", "−")
            ax.text(.29, y, text, va="center", ha="right", size=8.1, color=MARKERS[j][0])

    ax = panel(fig, 1, "Descendant RNA distributions", ["vs ridge", "vs nonlinear mean"],
               ["LARRY\nshort", "LARRY\nlong", "CellTag"], (-.055, .24),
               [-.05, 0, .05, .10, .15, .20], "Energy score reduction with particles", pad=.72)
    for i, (study, scope) in enumerate([("larry", "short"), ("larry", "long"), ("lsk", "all")]):
        for j, ref in enumerate(["ridge", "mean_mlp"]):
            r = one(t["energy_differences"], study=study, scope=scope, b=ref)
            point(ax, j, i + (-.17 if j == 0 else .17), -r.delta, -r.high, -r.low)

    ax = panel(fig, 2, "CellTag under observed inputs", ["vs branch prior", "vs ridge"],
               ["RNA only\n251 families", "ATAC only\n73 families", "Paired assays\n34 families"],
               (-.155, .49), [-.1, 0, .1, .2, .3, .4], "Reduction in five-program MSE", pad=1.06)
    for i, (scen, ridge) in enumerate(zip(SCENARIOS, RIDGES)):
        for j, ref in enumerate(["branch_prior", ridge]):
            r = one(t["deployment_differences"], scenario=scen, reference=ref)
            point(ax, j, i + (-.17 if j == 0 else .17), -r.program_MSE_difference,
                  -r.program_difference_high, -r.program_difference_low)

    ax = panel(fig, 3, "CellTag by descendant program", [], [], None, None, None, pad=.01)
    ax.axis("off")
    ax.set_xlim(-2.2, 3)
    ax.set_ylim(5.1, -.08)
    for j, name in enumerate(["RNA", "ATAC", "Paired"]):
        ax.text(j + .5, -.36, name, weight="bold", ha="center", va="center", size=8.35)
    for i, (key, name) in enumerate([
        ("secondary_granule", "Granules"), ("interferon_alpha", "IFN-α"),
        ("cytosolic_ribosome", "Ribosome"), ("e2f_cell_cycle", "E2F / cell cycle"),
        ("oxidative_phosphorylation", "OXPHOS"),
    ]):
        ax.text(-2.19, i+.5, name, va="center", ha="left")
        for j, scenario in enumerate(SCENARIOS):
            r = one(t["program_differences"], program=key, scenario=scenario)
            value = -r.MSE_difference
            fill = matplotlib.colors.to_rgb(TEAL if value >= 0 else ORANGE)
            intensity = min(.91, .10 + abs(value) / .70)
            color = [1 - intensity*(1-f) for f in fill]
            ax.add_patch(Rectangle((j, i), 1, 1, color=color, ec="white", lw=1.4))
            label = f"{value:+.2f}".replace("-", "−")
            if r.difference_low * r.difference_high > 0:
                label += "*"
            ax.text(j+.5, i+.5, label, ha="center", va="center", size=8.35,
                    color="white" if intensity > .7 else INK, weight="bold" if "*" in label else "normal")
    ax.text(-2.19, 5.65, "MSE reduction vs branch prior", va="center", size=8.6)
    ax.text(-2.19, 6.31, "* Family interval excludes zero", va="center", size=8.1, color=MUTED)
    save(fig, 1)


def figure2(t):
    fig = plt.figure(figsize=(7, 5.62))
    def nlabels(counts):
        return [f"{s}\n(n = {n})" for s, n in zip(STUDIES, counts)]
    pair = t["pairs"].set_index("study").loc[STUDIES]
    ax = panel(fig, 0, "Sister pairing and count likelihood", ["True pair", "Matched mismatch"],
               nlabels(pair.eligible_families), (-1.57, .72), [-1.5, -1, -.5, 0, .5],
               "NLL reduction with sharing (nats)")
    for i, study in enumerate(STUDIES):
        x = pair.loc[study]
        ax.plot([x.exact_size_wrong, x.exact_size_true], [i, i], color="#A7B4BE", lw=1.2)
        for j, v in enumerate([x.exact_size_true, x.exact_size_wrong]):
            point(ax, j, i, v)
            tx = np.sign(v) * max(abs(v), .24)
            ax.text(tx, i-.17, f"{v:+.2f}".replace("-", "−"), ha="center", va="bottom",
                    color=MARKERS[j][0], size=7.9)

    diff = t["disagreement"].query("minimum == 2").set_index("study").loc[STUDIES]
    ax = panel(fig, 1, "Divergence at ≥2 cells per well", ["Fine", "Fine adjusted", "Coarse adjusted"],
               nlabels(diff.families), (-.038, .33), [0, .1, .2, .3], "Corrected squared distance, D")
    for i, study in enumerate(STUDIES):
        r = diff.loc[study]
        for j, name in enumerate(["fine_D", "fine_residual", "coarse_residual"]):
            point(ax, j, i + (j-1)*.245, r[name], r[name+"_lo"], r[name+"_hi"])

    deep = t["deep_gaps"].query("term == 'J'").set_index("study").loc[STUDIES]
    ax = panel(fig, 2, "Calibration at ≥5 cells per well", ["Unique (U)", "Same (S | U)", "Joint (J)"],
               nlabels(deep.families), (-22, 40), [-20, -10, 0, 10, 20, 30, 40],
               "Predicted − observed (percentage points)")
    for i, study in enumerate(STUDIES):
        for j, term in enumerate(["U", "S_given_U", "J"]):
            r = one(t["deep_gaps"], study=study, term=term)
            point(ax, j, i + (j-1)*.245, r.gap*100, r.lo*100, r.hi*100)

    ax = panel(fig, 3, "Joint event at all depths", ["vs independent", "vs population", "vs depth"],
               nlabels(t["cohorts"].set_index("study").loc[STUDIES].families), (-.023, .145),
               [0, .04, .08, .12], "Brier reduction with shared RNA model")
    for i, study in enumerate(STUDIES):
        for j, contrast in enumerate(["ES-EI", "ES-PS", "ES-D"]):
            r = one(t["rna_differences"], study=study, mode="cv", metric="brier", contrast=contrast)
            point(ax, j, i + (j-1)*.245, -r.delta, -r.hi, -r.lo)
    save(fig, 2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, help="Regenerate historical evidence tables from the original runs")
    args = parser.parse_args()
    TABLES.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    if args.runs:
        extract(args.runs)
    tables = {p.stem[8:]: pd.read_csv(p) for p in TABLES.glob("history_*.csv")}
    check(tables)
    print("Passed historical checks for cohort membership totals, contrast arithmetic, pairing, D and event gaps.")
    figure1(tables)
    figure2(tables)

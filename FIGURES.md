# ChronoRep figures

Run these commands in a fresh copy of the revision root or in the replot folder of the standalone figure archive. Only the first command is needed for the individual PDF and PNG files. The other two compile the captioned plates when the manuscript sources are present. The public analysis archive regenerates the individual images without the manuscript and needs only the first command.

~~~powershell
python -B render_figures.py
pdflatex -interaction=nonstopmode -halt-on-error Figures.tex
pdflatex -interaction=nonstopmode -halt-on-error Figures.tex
~~~

The plotting scripts read existing records, out-of-fold forecasts and stored intervals. They do not fit models, rerun simulations or draw new bootstrap samples. Jitter changes only horizontal plotting positions. In the manuscript package the script also extracts each caption from its manuscript source to keep the figure collection in sync.

The reference environment uses Python 3.13.3, NumPy 2.2.5, pandas 2.3.1, PyArrow 21.0.0, Matplotlib 3.10.1 and TeX Live 2025. Use Arial for matching typography. If unavailable, the code looks for Helvetica and then Liberation Sans. A change in font or library version can change spacing and file digests. All ten figures have vector PDF and 400 dpi PNG versions. The benchmark-20261213 tag accompanies this analysis revision. The predictor remains at v0.1.0. Source and data terms are in LICENSE and THIRD_PARTY.md.

| Figure | File stem | Drawing code | What the points or cells represent |
|---|---|---|---|
| 1 | figures/design | overview.py | Illustrative two-class counts and the two dependence models. |
| 2 | figures/fig2 | history.py and pair_plot.py | Matched strata, corrected distances, forecast calibration and Brier contrasts. |
| 3 | biology/fig_bio | biology/plot.py | Unordered leader pairs and distances for published study labels. |
| 4 | upstream/fig_upstream | upstream/plot.py | Five early predictors. Panel d includes individual calibration draws. |
| 5 | theory/fig_info | theory/figure.py | The smallest supported budget on the saved grid. Gray denotes unresolved cells. |
| 6 | precapture/fig_pre | precapture/figure.py | Hit-rate enrichment at different fractions of families selected. |
| 7 | invivo/fig_recipients | invivo/plot.py | HSC fractions in two recipients and sensitivity to overlapping barcode sets. |
| S1 | figures/fig1 | history.py | Earlier expression and gene-program predictions. |
| S2 | biology/fig_explore | biology/plot.py | STRACK conditions and transcript diversity. |
| S3 | transfer/fig_proxy | invivo/plot.py | Calibration of a transferred RNA proxy in one recipient pair. |

## Figure data and interpretation

* **2b** shows 930 records with at least two cells per well from biology/records.csv. Families can contribute multiple records. All 244 distances below −10⁻¹² remain visible. Points are records, while diamonds weight families equally.
* **2c** uses 257 records from 242 families with at least five cells per well. The calibration event J requires the same unique leader in both wells. A tie is a miss. Conditional agreement S given U excludes ties and has a different denominator. The script uses the archived shared ridge probabilities J_sim in upstream/records.parquet, matches the historical study means, averages within family and groups by forecast tertile within study. See tables/fig2c_families.csv and tables/fig2c_bins.csv.
* **3a** stores all 174 unordered class pairs in tables/fig3a_matrix.csv. Color indicates the family-weighted percentage conditional on two unique leaders. The denominator in 3b includes ties. Supplementary Figure S2a shows all 314 eligible STRACK records.
* **5b** adds the Beta(2,2) estimate from regularization/results/scores.csv to the MLE comparison in theory/results.
* **6a** uses the held-out ranks in precapture/predictions.csv.gz. A tied group at the cutoff enters in proportion to its remaining budget. The 20% rates and enrichments agree with precapture/scores.csv for all 18 original comparisons. The 545 new fixed-half coordinates are in screen_half/curves.csv. Panels b and c use screen_half/paired.csv. The size-only reference remains in the source tables. The other budgets are descriptive. Diamonds mark the recovery fraction where it falls within the displayed range. See tables/fig6_budget_curves.csv.
* **7a** keeps all 16 deep barcode combinations at their observed coordinates. Two lie on the E3 tie line. Four of the other 14 disagree and all four share component 241. These combinations overlap and cannot be treated as independent donors. See tables/fig7a_codes.csv.

# ChronoRep

ChronoRep benchmarks and calibrates paired lineage outcomes from single-cell data. An early prediction of average cell-type proportions leaves open how frequently two sister cultures will have the same unique leading class. The Python package fits a conditional half-mixture model. The benchmark compares mean predictors, dependence assumptions and screening strategies.

**[Download the analysis archive](https://github.com/shayuanxukuang/chronorep/releases/download/benchmark-20261213/ChronoRep_analysis_20261213.zip)** · [Release and SHA-256](https://github.com/shayuanxukuang/chronorep/releases/tag/benchmark-20261213) · [Fixed benchmark source](https://github.com/shayuanxukuang/chronorep/tree/benchmark-20261213) · [Original predictor v0.1.0](https://github.com/shayuanxukuang/chronorep/tree/v0.1.0)

The **analysis ZIP** includes the processed inputs, fold and calibration identifiers, predictions, trial results, verification scripts and commands to regenerate the tables and plots. The GitHub source ZIP alone omits the large inputs. Start with REPRODUCE.md inside the analysis ZIP. The package and the small LARRY walkthrough also work directly from this repository.

## Run a real example

Use Python 3.10 or later in a fresh environment. From the repository root run

~~~sh
python -m pip install "./software[test]" matplotlib
python examples/larry/run.py --check
python examples/larry/test_example.py
python -m pytest -q software/tests
~~~

The [LARRY walkthrough](examples/larry/README.md) uses frozen RNA probabilities, paired counts for 16 calibration families and 24 disjoint test families. It writes per-family predictions, joint negative log likelihood, an agreement calibration curve and a method comparison in examples/larry/results/. The [expected output](examples/larry/expected/) includes Shrink-half NLL 1.896731 and Brier score 0.207809 on this illustrative split. For a synthetic example run python -m chronorep.

Pass probability and count matrices with the same class order. A held-out forecast conditions on both recorded totals. A tie is a miss for the event J of a common unique leader. Conditional agreement excludes ties. Estimating recovery before either branch is observed requires a separate model. See the [API](software/README.md) and [reference replay](software/PROVENANCE.md).

## Reproduce the comparisons

After extracting the analysis ZIP, run the following in its root. The reference environment uses Python 3.13.3, NumPy 2.2.5, pandas 2.3.1, SciPy 1.15.2, PyArrow 21.0.0 and Matplotlib 3.10.1. Check hashes before rerendering. The plots use Arial, Helvetica or Liberation Sans.

~~~sh
python -B verify_revision.py
python -B controls/verify.py
python -B screen_half/audit.py
python -B paper/tables.py
python -B render_figures.py
~~~

| Question | Files in the analysis ZIP | Check |
|---|---|---|
| Which families were used? | data/records.csv, tables/calibration.csv, controls/fits.parquet, precapture/predictions.csv.gz | 1,717 families with paired records and 18,484 early families |
| Do source predictions add value? | controls/summary.csv, controls/paired.csv | Shrink-half minus Local-pop-half NLL at 16 families is −0.603 and −0.251 in LARRY and STRACK |
| How stable is the sharing weight? | controls/diagnostics.csv, regularization/results/scores.csv | Same means and concentration for fixed, MLE and conditional Beta(2,2) predictions |
| Can early screening improve? | screen_half/paired.csv and yield.csv | The primary top-fifth hit rates with fixed half sharing are 14.81%, 14.57% and 3.62% |
| What happens with overlapping codes? | invivo/sensitivity.csv, transfer/scores.csv | A single recipient pair illustrates how shared tags affect the estimate |
| Where are the generated results? | paper/values.tex, paper/yield_values.tex, paper/contrasts.tex, paper/budgets.tex, paper/screen_contrasts.tex, FIGURES.md | Two primary score tables, three supplementary tables and ten plots |

Study prefixes in LARRY and replicates in STRACK define the sources. The transplantation example does not establish generalization to independent donors. The pre-capture comparison holds RNA, concentration and recovery fixed and changes only the sharing assumption. It does not evaluate local refitting before capture.

See [matched controls](controls/README.md), [weight simulations](regularization/README.md) and [screening](screen_half/README.md) for new analysis commands. The new full computational replays require Rust and a linker. Rebuilding historical upstream fits from the original single-cell matrices also requires external processed data and the packages used by those studies. The frozen analysis can be checked offline.

## Citation and reuse

Kuanghao Wang and Hong Shi. ChronoRep, version 0.1.0. The benchmark tag identifies the analysis revision independently of the package version. See [CITATION.cff](CITATION.cff), [MIT software license](LICENSE) and [data attribution and terms](THIRD_PARTY.md).
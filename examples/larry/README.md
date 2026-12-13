# Calibrate paired counts on one LARRY library

This example starts with frozen forecasts from early RNA and two observed count matrices. It uses 16 calibration families and scores 24 different families in the same day-4 library. Every forecast conditions on the two observed totals. Reading the example does not require the large analysis archive.

## Run the example

Use Python 3.10 or later. From the repository root, install ChronoRep and Matplotlib, then run the example.

~~~sh
python -m pip install ./software matplotlib
python examples/larry/run.py --check
python examples/larry/test_example.py
~~~

The first command installs NumPy and SciPy as dependencies of ChronoRep. After installation the example runs offline with no Rust compiler. The reference environment used ChronoRep 0.1.0, Python 3.13.3, NumPy 2.2.5, SciPy 1.15.2 and Matplotlib 3.10.1.

The runner writes into `examples/larry/results/`. The option `--out PATH` changes this destination. The check compares all four CSV outputs to [the expected files](expected/) with absolute and relative tolerances of 10⁻⁷. The tests also check duplicate families, class order and whether changing the test labels at fixed depths leaves the forecasts unchanged.

## Read the results

| Method | Target calibration families | Joint NLL | Composition error | Brier score for J | Mean P(J) |
|---|---:|---:|---:|---:|---:|
| Shrink-half | 16 | 1.896731 | 0.371559 | 0.207809 | 0.574585 |
| Local-pop-half | 16 | 2.421770 | 0.509671 | 0.241128 | 0.509286 |
| Frozen shared | 0 | 2.292797 | 0.396563 | 0.190692 | 0.646343 |

The same 24 test families contribute to every row. The observed fraction with a unique leading class in each well, U, was 23/24. A shared unique leader, J, occurred in 18/24. Among the pairs with two unique leaders the agreement fraction was 18/23. One pair had a tie. Ties count as failures for J and drop out of agreement conditional on U.

* [Per-family predictions](expected/predictions.csv) include predicted probabilities of U, J and agreement given U. The last is P(J) divided by P(U).
* [Summary](expected/summary.csv) averages the conditional agreement predictions over families with observed U = 1. Other metrics use every test family. Joint NLL is the negative log probability of the count pair given its totals, in nats. Composition error averages the two squared Euclidean distances to the observed fractions. The J Brier score is the squared probability error.
* [Adjusted probabilities](expected/adjusted_p.csv) contain the calibrated class means from Shrink-half.
* [Calibration data](expected/calibration.csv) group families into thirds by predicted P(J) separately for each method. Equal forecasts stay together. The plot reports bin sizes from left to right. The diagonal denotes perfect calibration.

![Held-out LARRY families grouped by predicted probability of J](expected/calibration.png)

On this split Shrink-half had the lowest joint NLL and frozen sharing had the lowest J Brier score. One small fold illustrates why the two scores answer different questions. Use the full benchmark to assess performance across draws and libraries.

## Supply your own predictions

Copy the layout of [input](input/). Each file has one row per family and the same family order. Use a single source and time or condition for calibration and evaluation. Keep all evaluation families out of source training and calibration across every time point.

| File | Contents |
|---|---|
| `split.csv` | First two columns `family` and `role`. Use `calibration` or `test`. Order calibration families by a fixed random priority that does not use their outcomes. Use at least four calibration families. Additional columns in the example document the original split. |
| `p.csv` | Family ID followed by one positive source probability per class, summing to 1. |
| `a.csv`, `b.csv` | Family ID followed by nonnegative integer counts for the two wells in the same class order as `p.csv`. Both totals must be positive. |
| `source_alpha.txt` | Positive concentration estimated on source training data, needed only for the optional frozen shared comparison. |

To use the ChronoRep predictors on another dataset, run the following command with your own directories.

~~~sh
python examples/larry/run.py --input my_data --out my_results --package-only
~~~

The essential steps below use arrays without the ID column. The Boolean masks `cal` and `test` select rows in file order.

~~~python
from chronorep import fit

model = fit(p[cal], a[cal], b[cal])
n1, n2 = a[test].sum(axis=1), b[test].sum(axis=1)
forecast = model.predict(p[test], n1, n2)
prob_j = forecast.prob_j
joint_nll = -forecast.logpmf(a[test], b[test])
~~~

**Shrink-half** estimates a class-ratio correction and chooses how far to shrink it toward the target population. The example selected 0.25 for this mean correction. The probability of sharing the latent composition stays at 0.5.

**Local-pop-half** passes uniform source probabilities to the same fitting routine. The class-ratio denominator is then constant across classes. Normalization gives the smoothed target population fractions for every family. Both half models estimate concentration from four-fold predictions on the same ordered calibration families.

The standard run also scores **frozen shared**, using the supplied source probabilities, source concentration and sharing probability 1. For this small example, the script independently sums the full count-pair distribution to obtain P(U), P(J) and joint NLL. It checks the two half-model outputs against this sum. Neither test well has more than five cells, so the package also calculates P(J) exactly. The exhaustive check can grow rapidly with class count and depth. The option `--package-only` skips enumeration and frozen sharing, leaves predicted U and conditional agreement blank, and retains both half-model comparisons and their J curves. For totals above eight the package estimates P(J) with predictive draws.

## Trace the source and reproduce the split

The matrices are derived family-level summaries from Weinreb and colleagues' [LARRY data, GSE140802](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE140802) and their [in vitro distribution](https://github.com/AllonKleinLab/paper-data/tree/master/Lineage_tracing_on_transcriptional_landscapes_links_state_to_fate_during_differentiation). Please cite the original study and respect its data terms. The MIT software license applies to the code and its documentation.

The original ridge model used early day-2 RNA from families in the two other library-prefix strata (`LK_original_d` and `LK_prefixed`, 186 paired day-4 families). The held-out target was `LSK_prefixed` at day 4, with 110 paired families. A library prefix identifies a source within this study and does not establish an independent donor.

We used the archived draw with seed 2026121300, outer fold 0 and budget 16. Each of the 24 test families belongs to fold 0. The calibration families retain their saved priority from other folds. The remaining 70 target families are unused. All 11 class labels follow the count matrix in the archive. [Provenance](input/provenance.json) gives the job identifier and checksums.

To re-extract the inputs, install pandas and PyArrow. From the full analysis archive root run

~~~sh
python -m pip install pandas pyarrow
python examples/larry/extract.py . --out rebuilt_larry --verify examples/larry/expected
python examples/larry/run.py --input rebuilt_larry --check
~~~

The extraction checks identities, folds and both count matrices. It compares Shrink-half with the archived means, probabilities and scores, verifies frozen shared NLL and, when available, compares both half methods against all 24 records in the additional controls benchmark.

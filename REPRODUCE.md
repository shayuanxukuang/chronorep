# ChronoRep benchmark 20261213

Use these paths after extracting the analysis ZIP. The source repository includes only the scripts and the small LARRY example.

The [benchmark release](https://github.com/shayuanxukuang/chronorep/releases/tag/benchmark-20261213) contains the inputs, recorded folds, predictions and checks for the revised analyses. See [source and data terms](THIRD_PARTY.md). The [v0.1.0 predictor](https://github.com/shayuanxukuang/chronorep/tree/v0.1.0) is unchanged from commit 90de932dda42389add7f77c13a6dbcce568d830f. The supplementary analyses use the updated benchmark scripts. Work in a fresh copy after checking the manifest. Run commands from the extracted root unless otherwise specified.

## First verification and results

~~~sh
python -B verify_revision.py
python -B controls/verify.py
python -B screen_half/audit.py
python -B paper/tables.py
python -B render_figures.py
~~~

The first three commands check the saved data without training or a compiler. The last two regenerate Main Tables 1 and 2, Supplementary Tables S1–S3 and all ten figures. See [figure paths and meaning](FIGURES.md). The enrollment table is transcribed from tables/history_disagreement.csv and the cohort inventories. Reference counts are 1,717 paired families, 1,986 paired records, 203 deep families with unique leaders and 18,484 early families. A family may recur across occasions.

| Location | Inputs or output | Expected check |
|---|---|---|
| data/records.csv and tables/calibration.csv | Frozen source probabilities, family identifiers and assignment ledger | 1,462 transfer records at m = 16 |
| controls/ | Matched means and weights at 8, 16, 32 families per stratum | 19,750 fits, ten point draws per budget and 300 refits at 16 |
| paper/values.tex and paper/contrasts.tex | Main conditional scores and paired NLL | Shrink-half versus Local-pop-half at 16 families gives −0.603 and −0.251 nats |
| paper/budgets.tex | Conditional MLE, half and Beta-mean | Six study × budget combinations |
| regularization/results/ | Paired synthetic losses | 60,000 trial–budget rows |
| screen_half/ | Frozen half-mixture screening predictions | 49,297 family-occasion rows and 18 contrasts against three principal alternatives |
| paper/yield_values.tex and paper/screen_contrasts.tex | Pre-capture decomposition and matched contrasts | Top-fifth hit rates 14.81%, 14.57%, 3.62% |

Run the [LARRY example](examples/larry/README.md) independently of the large datasets. It needs only the predictor, its dependencies and Matplotlib. The expected NLL is 1.896731 on 24 test families after 16 other families supply calibration.

## Refit or regenerate the additional analyses

These commands require a Rust compiler and native linker. Use a second extraction so the archived results stay intact. controls/run.py needs its intermediate directory to be unused. The original historical fits, priors and protocols stay unchanged.

~~~sh
python -B controls/gram_check.py
python -B controls/run.py --workers 8
python -B controls/summarize.py
python -B controls/verify.py
python -B regularization/run.py
python -B screen_half/predict.py
python -B screen_half/evaluate.py
python -B screen_half/audit.py --rerank
python -B screen_half/stability.py
python -B paper/tables.py
python -B render_figures.py
~~~

See [matched controls](controls/README.md), [conditional weights](regularization/README.md) and [pre-capture integration](screen_half/README.md) for estimands and reference values. Every follow-up uses a local analysis plan written after the original benchmark. The historical checks named in the next sections apply to the original analyses. Some historical provenance files retain development paths or checksums. They document the original computations. Use the relative paths in this archive for offline replay.

## Offline integrity and numerical checks

From the extracted revision root, use Python 3.13.3 with NumPy 2.2.5, SciPy 1.15.2, pandas 2.3.1, PyArrow 21.0.0, Matplotlib 3.10.1 and pytest. Use a separate environment for source fits as noted below. Python 3.11 or later allows the standard-library hash check.

```powershell
python -B verify_revision.py --hash-only
python -B verify_revision.py
python -B upstream/verify.py
python -B transfer/verify.py
python -B -m pytest -q -p no:cacheprovider invivo/test_analysis.py
python -B precapture/audit.py
python -B theory/validate.py
python -B external/check.py
```

The release manifest covers the shipped inputs and outputs. Run it before regeneration. Numeric checks include the exact-size pairing control in each stratum, decomposition identities, primary conditional and all-early denominators, aggregate transfer scores. Additional scripts independently check the stored record-level predictions, simulated likelihoods and information, and ranking with ties. Recompiled PDF dates or library-specific float formatting may change file hashes.

## Fourth study and updated upstream checks

For the recipient branch see GSE134242 (invivo/README.md inside the ZIP) and transfer (transfer/README.md inside the ZIP). Retain the exact order below to rebuild from the compact barcode support and 19 cached public count and index files. The four large intermediate sparse matrices are generated locally. To reproduce the original support counts from the filtered barcode file instead, follow identity (invivo/identity/README.md inside the ZIP). The transfer classifier also requires scikit-learn 1.9.0. Use a working copy for all rebuilds.

~~~powershell
python -B invivo/identity/recover.py
python -B invivo/data/matrix.py all
python -B invivo/data/cohort.py
python -B invivo/data/validate.py
python -B invivo/analysis.py
python -B invivo/stress.py
python -B transfer/annotate.py --extract
python -B transfer/transfer.py
python -B transfer/verify.py
python -B invivo/plot.py
~~~

To compare two separate extractions, run python -B compare_replay.py PATH_TO_REBUILT_DIRECTORY from the untouched copy after all commands above have finished in the other directory. This checks two array archives plus 20 tables, including the assigned cells, linked families, predictions, calibration schedules and sensitivity analyses.

Each exact code combination represents one observation. Treat overlap diagnostics and the shared component omission as essential context. The separate RNA-proxy projection has different class definitions. The LARRY cell-level graph diagnostic and the converged MLP reruns replace the earlier upstream evaluation for the current manuscript. The cell-level CoSpar graph uses training cells and extends to held-out families through their early profiles.

## Standalone package

Use a fresh Python environment. For the following reference replay, install pandas and PyArrow alongside the standard wheel dependencies. Standard prediction does not require Rust. The reference replay uses rustc 1.92.0 and a native linker for the original deep-count random stream.

```powershell
python -m pip install ./software/dist/chronorep-0.1.0-py3-none-any.whl
python -m chronorep
python -B -m pytest -q -p no:cacheprovider software/tests
foreach ($m in 8,16,32) { python -B software/replay.py . --m $m }
```

The archive includes data/records.csv and tables/calibration.csv from the original transfer run and filters tables/predictions.parquet to Shrink-half, seed 2026121300. This subset has 4,348 rows across budgets. The 32-family budget has fewer eligible folds. The original software verification used the full source archive. See software/PROVENANCE.md and verification.json in that folder. The standalone predictor requires aligned classes, positive normalized probabilities and disjoint families. The pre-capture model is separate.

## Full reruns and source boundaries

- Upstream (upstream/README.md inside the ZIP) includes out-of-fold probabilities and 90,340 prediction rows, sufficient to reproduce the comparisons and figure without CoSpar or LineageOT. Full training uses the original RNA files and the frozen specialist software versions. See inputs, protocol and diagnostics. See convergence.json and cell_audit.json for the revised solver and training-cell graphs.
- Pre-capture (precapture/README.md inside the ZIP) includes processed training and held-out inputs. Full fitting uses Python 3.12.7, scikit-learn 1.5.1 and Rust as documented in fitting.json. Run fit.py from that directory. No additional raw data are required. The analysis uses frozen RNA predictions at the first stage of evaluation.
- Simulations (theory/README.md inside the ZIP) include paired per-trial scores, input grids, source projections, code and Monte Carlo uncertainty. Use a new output directory for a complete rerun.
- Biology input hashes in biology/data/sources.json identify the earlier processed early-cell profiles and paired counts. Running biology.py without arguments uses those shipped inputs. No inferred clone links are added.
- External eligibility (external/README.md inside the ZIP) records the original independent-donor screen. The separate fourth study has one primary source and two secondary recipients.
- Original composition, pairing and supplementary panel inputs are specified in tables/history_sources.csv. history.py can refresh those tables from the original MitoFormer runs tree using --runs. Original source model fitting, the full calibration draws and remaining historical information are outside this compact archive. The sibling project chrono_integrated_20261213 holds the dated baseline archive under output/ChronoPool_ChronoRep_Analysis_20261213.zip, SHA-256 0652669714be9e1a3f167962d03f747a04d587af085de78b07a5692ed775b674. Use that archive for the original 300 paired target refits. Pass the original root to extract_reference.py to reproduce the three filtered reference draws in this revision.

The analysis evaluates public processed data and simulated counts. Intervals condition on the listed studies and splits. Source-model retraining and independent-donor uncertainty are outside their scope. No clinical, intervention or prospective selection performance is claimed.

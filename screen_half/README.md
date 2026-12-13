# Equal sharing weights before capture

This follow-up changes the conditional event law in the archived pre-capture model. It uses the same 18,484 early families from CellTag-multi (GSE216521), LARRY (GSE140802) and STRACK (GSE266232), with 49,297 family-occasion records. The endpoint is a unique matching leader in two nonempty wells. A missing well or tie counts as a miss. Primary results use CellTag day 5, LARRY day 4 and STRACK WT. The three secondary occasions repeat families.

## Interpretation

MarginalHalf averages two conditional forecasts with equal weights. The shared forecast draws one latent composition for both wells. The independent forecast draws one per well. Both use the same frozen RNA mean and concentration from the archived training fold. The original recovery probability multiplies this average after integration over training-derived depth pairs. Predictions use no observed test counts. Only the observed-total reference, Oracle, uses the final counts. All early-only methods keep the same family splits and label budget. There is no extra local calibration set. Estimating a local RNA correction and concentration, as in the separate conditional transfer benchmark, would pose a different question.

| Primary cohort | Families | Top 20% hit rate | Lift | Difference vs recovery, pp | Difference vs direct logistic, pp | Difference vs full sharing, pp |
|---|---:|---:|---:|---:|---:|---:|
| CellTag day 5 | 1,756 | 14.81% | 1.11 | −1.42 [−5.18, 1.99] | −3.70 [−7.40, 0.51] | +0.28 [−1.71, 1.48] |
| LARRY day 4 | 2,643 | 14.57% | 1.89 | −0.95 [−3.03, 0.95] | −0.76 [−3.03, 1.32] | −0.76 [−1.89, 0.57] |
| STRACK WT | 14,085 | 3.62% | 3.17 | +0.04 [−0.14, 0.21] | +0.04 [−0.25, 0.35] | +0.04 [−0.11, 0.18] |

All 18 comparisons against these three references across the six occasions have paired hit-rate ranges that include zero. The ranges do not establish equivalence. Replacing full sharing with an equal mixture lowered the predicted event rate below the observed rate in all three primary cohorts. The mean predicted percentages were 10.47, 6.21 and 0.97, compared with 13.33, 7.72 and 1.14 observed. Conditional improvements in the separate transfer analysis cannot be read as evidence for improved pre-capture yield.

## Files and estimation

* [PLAN.md](PLAN.md) describes the post hoc comparison. [run.json](run.json) records versions, code and input digests. Original inputs and frozen forecasts remain in [precapture](../precapture/README.md).
* [predictions.csv.gz](predictions.csv.gz) contains the six join keys study, id, family, origin, fold and occasion, hit counts per component for two blocks of 4,096 draws, independent probabilities, the two block means and the final equal mixture. Shared and independent paths reuse uniforms and sampled depths. The second well starts from the original prior only on the independent path. Both original shared blocks replay within 1e-14 for all 65 folds. Split-block top-20% hit rates differed by at most 0.285 percentage points.
* [scores.csv](scores.csv) reports hit rates, lift over cohort prevalence and Brier loss for forecasts targeting this event. The recovery score targets a different event. [paired.csv](paired.csv) reports MarginalHalf minus reference, in proportions. [yield.csv](yield.csv) separates the selected fraction recovered in both wells and the success rate given recovery. [curves.csv](curves.csv) gives 545 points in the format of the original budget curves. [diagnostics.csv](diagnostics.csv) reports Monte Carlo checks and predicted event means.
* All top-20% comparisons allocate tied scores proportionally and rank across held-out folds within one study and occasion. The 95% descriptive ranges rerank each of 2,000 paired family resamples stratified by source, holding predictions fixed. They omit training uncertainty and cannot establish performance in new donors.
* [stability.csv](stability.csv) checks numerical sensitivity of primary hit rates with 65,536 fresh paired draws per family. This additional check was chosen after inspecting the two original draw blocks. The estimates used for the comparisons above retain the 8,192 draws of the original protocol. With the fresh draws, half-mixture hit rates were 14.52%, 14.30% and 3.62%, respectively. The maximum change was 0.285 percentage points. In CellTag the small positive difference from the shared model disappeared.

## Replay

Run from the revision root in a fresh copy. The reference environment uses Python 3.12.7, NumPy 1.26.4, pandas 2.2.2, SciPy 1.13.1 and Rust 1.92.0 with a native linker. The original input files suffice. Recomputing the scores or checking the supplied forecasts requires no Rust compiler.

~~~powershell
python -B screen_half/predict.py
python -B screen_half/evaluate.py
python -B screen_half/audit.py --rerank
python -B screen_half/stability.py
~~~

The default prediction command uses the archived groupwise training row permutation in order.npz. It checks completeness, group order and fold disjointness before simulation. To regenerate this file, use python -B screen_half/predict.py --order in the reference environment. NumPy quicksort breaks equal-value ties differently between versions, changing the sequence of sampled depth pairs for the same seed.

For an offline audit of shipped files, start with python -B screen_half/audit.py. The --rerank option also recreates explicit bootstrap samples and uses a separate order-statistic calculation to check all 18 paired intervals. To test the sampler on ties and the exact one-cell formula, run the following commands from the revision root.

~~~powershell
New-Item -ItemType Directory -Force screen_half/tmp | Out-Null
rustc --edition 2021 -O --test screen_half/urn.rs -o screen_half/tmp/unit.exe
./screen_half/tmp/unit.exe
~~~

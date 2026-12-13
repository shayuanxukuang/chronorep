# Matched controls for source calibration

These follow-up analyses use the original LARRY library prefixes and STRACK replicates. The inputs are frozen, source-held-out RNA predictions and sister counts in ../data/records.csv. Each fit uses the same calibration families and test outcomes as the primary analysis. See PLAN.md for the design and inputs.json for SHA-256 digests. The comparisons are exploratory within these sources. Neither the 10 point draws nor the 300 refit draws represent independent donors.

## Run from the archive root

The following checks require NumPy, pandas, PyArrow and SciPy in the environment specified in ../REPRODUCE.md. They use only the accompanying files.

~~~powershell
python -B controls/verify.py
python -B controls/gram_check.py
~~~

For a full rerun, work in a fresh extracted copy. A Rust compiler and linker are needed for the original event kernel in ../software/src/chronorep. The run command requires an unused intermediate directory. The summary command replaces the derived tables in controls. The optional --smoke flag tests just one draw at each budget. Use a separate --draws path for this check because the summary expects all 330 draws.

~~~powershell
python -B controls/run.py --workers 8
python -B controls/summarize.py
python -B controls/verify.py
~~~

The 12 matrices in gram/ are the archived inner products of early family RNA profiles within each target stratum. Only the training submatrix determines PCA centering, basis and scale in each split. The matrices preserve the original numerical inputs. The independent check averages the single-precision early profiles in ../biology/data by family, then takes their inner products. The largest relative differences from the supplied matrices were zero in LARRY and 3.47 × 10⁻⁸ or less in STRACK. The supplied matrices were used for all reported scores.

## What is held constant

* **Local-pop-half** and **Offset-RNA-half** use the exact respective calibration means and local marginal concentration estimates from Local-pop and Offset-RNA. Each changes only its sharing weight to 0.5. All four models estimate concentration after four-fold cross-prediction. The comparison with Shrink-half at fixed weight evaluates the predictive value of the whole mean rule and its corresponding concentration. It cannot isolate a biological effect of RNA.
* **Mean-half-T**, **Fitted** and **Beta-mean** have identical ratio-corrected means and target concentrations. They use a weight of 0.5, a conditional maximum likelihood estimate in the closed unit interval, and a conditional posterior mean under a Beta(2,2) prior, respectively. Fitted is the legacy comparator called Both in the original data tables. Shrink-half can additionally shrink the corrected mean toward the local population.
* For Beta-mean, each calibration term is (1−w)I + wS, where I and S are independent and shared count masses computed from cross-predictions at the estimated target concentration. Holding those inputs fixed gives an mth-degree likelihood polynomial. With the Beta(2,2) density as quadrature weight, ceil((m+2)/2) Gauss–Jacobi nodes integrate both posterior moments exactly up to floating-point error. Since prediction is linear in w, using the posterior mean integrates the mixture for one new count pair. This conditional calculation does not propagate uncertainty in the mean or concentration, and cross-predictions reuse calibration families across training folds.
* Each record receives the original joint count NLL, average squared composition error across the wells and J probability. J requires a matching unique leading class in both wells. For both totals at most eight we use exact probabilities. Deeper pairs use eight blocks of 1,024 draws with common random numbers and a cross-block Brier estimate. Hit20 selects a fifth of family weight, splitting the cutoff tie proportionally. It is conditional on recorded totals and differs from the pre-capture analysis.

## Tables

* **summary.csv** contains means of ten separately scored draws. **paired.csv** gives method minus reference on each ordered pair of methods. Negative values favor the first method for NLL, composition error and Brier. Hit20 is a fraction with higher values better. The columns ending in _lo and _hi give empirical 2.5th and 97.5th percentiles from 300 target refits with matched within-source family resampling at m = 16 only. No such ranges are supplied for the other budgets or the common-support check.
* **origin_equal** averages within family, then within source, then across sources. **family_equal** gives all families equal weight within a study. Table 1 uses origin_equal for NLL and composition and family_equal for Brier and hit rate. The common_32 scope uses equal source weights on the strata eligible at every budget. At m = 32, LARRY loses 38 records and seven unique families, leaving 465 records from 364 families. STRACK retains all 959 records from 822 families.
* **predictions.parquet** includes the 347,840 point-draw forecasts and scores for all eight methods. **fits.parquet** includes the 19,750 sets of fitted parameters, ordered calibration rows and log component ratios. **draws.parquet** gives the point, refit and calibration-only scores. The last regime keeps the test families at their original weights. **refit_nll.csv** counts favorable NLL contrasts and summarizes each refit regime. **diagnostics.csv** reports the frequency of a weight within 10⁻⁶ of either endpoint. This definition excludes concentration boundaries.
* **verify.py** checks the original 32,000 point calibration roles, reconstructs priority order for every fit, independently aggregates predictions, verifies paired percentiles and validates all posterior means using a positive polynomial expansion and beta integrals. The maximum discrepancy was 5.67 × 10⁻¹⁵ or less. **summarize.py** also checks published summaries and paired ranges against the original analysis. **reference_check.json** records exact agreement of 9,641,600 scalar values across five original methods, four metrics and 330 draws. The optional legacy_check.py regenerates this last comparison given the separate original intermediate cache as its positional argument. That cache is unnecessary to rebuild the new analysis.
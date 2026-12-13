# Conditional Beta(2,2) sensitivity

Run from the extracted analysis root with Python 3.11+, NumPy, pandas, SciPy, PyArrow, Rust 2021 and a native linker.

~~~sh
python -B regularization/run.py --out regularization/repeat
~~~

The original theory/sim.rs stays unchanged. The runner compiles a temporary copy with the conditional posterior calculation in posterior.rs. The random generator, the original seed per setting, the order of observations and the fitted concentration match the primary simulation. Eight grid settings and both empirical designs give 10 × 1,200 × 5 = 60,000 paired fit comparisons. These additional analyses follow inspection of the original losses. See PLAN.md.

For n calibration families, d[k] is the posterior mass for exactly k shared components. The next shared and independent state probabilities are (2+k)/(4+n) and (2+n−k)/(4+n), multiplied by the corresponding count likelihoods before normalization. The conditional posterior mean is the weighted average of (2+k)/(4+n) after the final family. We compare this recurrence with Python Gauss–Jacobi integration on the first repetition of all 50 setting-budget combinations.

In results/scores.csv the columns mle_half, beta_half and beta_mle report the first rule's test NLL minus the second rule's, measured in nats per family. Negative values favor the first. The all subset includes every trial. The mle_at_one subset conditions on an estimated weight within 10⁻⁶ of one. The intervals quantify Monte Carlo error conditional on each synthetic design. At concentration 1, depth 50, true weight 0.9 and budget 16, the first two contrasts are +0.401799 and −0.296477. The gain depends on the design. At true weight 0.5, beta_half is +0.022254.

The unmodified simulation files in theory/results retain their original hashes. The paired trial table here also records post, the posterior mean weight, and beta, the loss contrast against half sharing. The study designs use sampled family predictions and depths to generate synthetic counts. Observed-data comparisons are in controls/.
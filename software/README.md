# ChronoRep

For a real-data walkthrough see the [LARRY example](https://github.com/shayuanxukuang/chronorep/tree/benchmark-20261213/examples/larry) with 16 calibration and 24 test families. The [analysis release](https://github.com/shayuanxukuang/chronorep/releases/tag/benchmark-20261213) includes the complete benchmark, fold assignments and verification commands. The package provides the conditional half-mixture predictor. The analysis scripts also evaluate regularized weights and screening before capture.

ChronoRep calibrates frozen class probabilities for two descendant count
vectors given **both observed endpoint totals**. It implements the
fixed half mixture with a cross-validated mean correction. It accepts
predictions from any source model with matching class definitions.

Use this research software to estimate agreement conditional on both
wells being observed. Forecasting recovery before capture and inferring
biological mechanisms require separate analyses.

## Project and requirements

- [Source code](https://github.com/shayuanxukuang/chronorep) by Kuanghao Wang and Hong Shi
- Correspondence to Hong Shi, [shih@kust.edu.cn](mailto:shih@kust.edu.cn)
- Python 3.10 or later, NumPy 1.23 or later, SciPy 1.9 or later
- The default Python backend uses standard scientific Python packages.
  The reference environment ran on Windows with Python 3.13.3.
- Optional replay requires pandas 2 or later, PyArrow 12 or later,
  a Rust compiler supporting the 2021 edition and a native linker.
- [MIT license](https://opensource.org/license/mit). A copy is included
  in the source distribution and installed wheel. This license applies
  to the software and its documentation. Study data retain their own terms.

## Install and run

From the software directory, install the package from source and run
the synthetic example. Standard prediction requires no Rust compiler.

```powershell
python -m pip install .
python -m chronorep
```

The reproducibility archive also includes a wheel. Install it with
`python -m pip install ./dist/chronorep-0.1.0-py3-none-any.whl`. To run
the unit tests after installation, use `python -m pip install pytest`
and `python -m pytest tests -q`.

```python
from chronorep import fit
import numpy as np

# Eight synthetic calibration families, two classes, two observed wells.
p = np.tile([.4, .6], (8, 1))
a = np.array([[3, 1], [1, 2], [0, 1], [2, 2]] * 2)
model = fit(p, a, a[::-1])

# Two other families with observed well totals and frozen probabilities.
new_p = np.array([[.45, .55], [.35, .65]])
pred = model.predict(new_p, [3, 1], [4, 2], seeds=[3101, 3102])
print(model.shrink, model.alpha, model.w)
print(pred.p, pred.prob_j, pred.expected_d)

# Score the entire observed count pair if the class counts are available.
new_a, new_b = [[2, 1], [0, 1]], [[1, 3], [0, 2]]
print(-pred.logpmf(new_a, new_b))
# The direct calculation below skips event probability calculations.
print(-model.logpmf(new_p, new_a, new_b))
```

## Input contract

Fit one origin and time or condition at a time. Use the same class order
and source transformation throughout. Exclude evaluation families from
calibration and source training across all tasks. The package sees only
arrays and cannot verify the source split, class labels or identities.

* Supply one distinct calibration family per row, ordered by an
  outcome-independent random priority. All three calibration arrays have
  shape (m, K). Probabilities must be strictly positive and sum to one.
  For float32 input the package renormalizes roundoff up to 0.000002.
  Use the source model's prespecified smoothing rule for zero classes.
* The two matrices of counts must be nonnegative integers with positive
  totals. Use integer vectors of length N for both well totals in
  `predict`, with an N by K matrix of new source probabilities.
  Numerical guards cap each total at one million. Large totals and
  many classes may make event simulation expensive. Use `logpmf` if
  only the conditional mass is needed.
* Four-fold calibration needs at least four families. The application
  accepts any such m. Only 8, 16 and 32 were tested on study outcomes.
  If both wells contain only one count in every calibration pair, the
  marginal likelihood cannot identify the concentration. The routine
  warns and uses its upper bound, 100000, by convention.
* Optional seeds are one unsigned 64-bit integer per new row. Distinct,
  stable seeds preserve the stream when reordering rows. Omitted seeds
  depend on position. Keep seeds fixed when comparing methods.

## Model and outputs

The fitting rule gives equal weight to each well's composition. It
multiplies each source probability by a smoothed class ratio and
renormalizes the row. The ratio divides the summed target fractions plus
0.5 by the summed source probabilities plus 0.5. It then shrinks this
mean toward the smoothed target mean. Every fourth calibration row
belongs to the same validation fold. The fraction minimizes held-out
cross entropy over 1, 0.75, 0.5, 0.25, 0 in that order, with ties favoring
larger shrinkage. `model.cv_loss` follows this order. The marginal
Dirichlet–multinomial likelihood uses the held-out mean for each
calibration row to estimate the concentration. The mean adjustment
is refitted on all calibration data.

* `model.adjust(new_p)` returns corrected class means. `pred.p` holds
  the same matrix. The paired law assigns equal weight to independent
  and shared Dirichlet compositions with the fitted concentration.
* `pred.logpmf(a, b)` returns one natural log mass per paired record.
  It includes both multinomial constants and checks both totals.
  `model.logpmf(p, a, b)` uses the supplied count totals directly.
* `pred.prob_j` is the probability of matching unique leading classes.
  Ties fail the event. If both totals are at most eight, this is computed
  exactly by truncated polynomial multiplication. Otherwise the default
  backend uses vectorized predictive Pólya urns, with 8,192 draws
  partitioned into eight blocks. The optional `draws` must be divisible
  by eight. `pred.blocks` contains the per-block probabilities.
* `pred.expected_d` is the expected squared difference of latent class
  fractions, (1 − sum of squared class means) / (1 + concentration).
  Comparing with the empirical sampling-corrected statistic requires
  at least two observations in each well.

## Archive reproducibility

For exact reproduction of the original deep-count streams only,
`model.predict(..., backend="archive")` compiles the bundled Rust source
using a locally installed Rust compiler and system linker. A shared
library is cached under the current user's profile. The standard NumPy
backend uses a different random stream for deep counts. Count masses,
means and expected differences are independent of the simulation stream.

In the reproducibility archive, `software/replay.py` verifies the
development draw against saved records. See `PROVENANCE.md` in that
directory for commands and package checks. The wheel contains no
cohort files, model weights, network downloads or study-specific paths.

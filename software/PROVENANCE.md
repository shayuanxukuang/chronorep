# Package provenance and verification

The source package adapts the local post-hoc calibration reference from
the integrated ChronoPool and Chrono-Rep development analysis dated
13 December 2026. Its purpose is conditional scoring of already observed
pairs in existing datasets. The API accepts frozen probability vectors
and has no dependency on early RNA models or cohort files.

## Implementation

The fitting rule and forecast contract derive from `predict_half.py`.
The concentration estimate, mean correction, candidate order, count
likelihood and log mixture are extracted from `adapt.py`. The optional
`event_kernel.rs` and its Python binding retain the archive implementation.
The pure NumPy/SciPy backend evaluates the same shallow polynomial
coefficients and samples the same predictive law with a separate
random stream for deeper wells.

The standalone application permits arbitrary calibration size of at
least four families and class count of at least two. The development
comparison tested only 8, 16 and 32 families and the original study
class sets. All-singleton calibration yields a warning and a conventional
upper-endpoint concentration. The API never trains a source predictor.
These are engineering checks and do not establish transfer performance.

## License and build

The original ChronoRep software and documentation are available under
the MIT license, retaining the PyFgsea copyright notice. Study data
and external software retain their own terms. The root and package
licenses matched the source distribution, wheel and installed license
byte for byte. The wheel declares MIT in the SPDX License-Expression
field and lists LICENSE in the License-File field.

The package was built with Python 3.13.3, setuptools 84.2.1, wheel
0.48.0 and build 1.6.1. In a disposable build environment, run the
following from a working copy of the software directory.

~~~powershell
python -m pip install setuptools==84.2.1 wheel==0.48.0 build==1.6.1
$env:SOURCE_DATE_EPOCH = "1797120000"
python -m build --no-isolation
~~~

## Installed-wheel audit

We installed the wheel into a second, fresh virtual environment with
access to the existing scientific libraries. Pip used --no-index and
--no-deps. The demo, five tests and replay ran in isolated Python mode
(-I). All Python modules and the optional Rust source matched the
working tree, source distribution, wheel and installed files byte for
byte. Tests cover conditional mass, enumerated agreement, a moment
identity, deep-count simulation, input validation and seed alignment.

The following commands assume the scientific and test dependencies,
a Rust compiler and a native linker are already installed. From the
software directory of the extracted reproducibility archive, run

~~~powershell
python -m pip install ./dist/chronorep-0.1.0-py3-none-any.whl
python -I -m chronorep
python -I -m pytest tests -q
foreach ($m in 8,16,32) { python -I replay.py .. --m $m }
~~~

The replay uses seed 2026121300. The three budgets produced 1,462,
1,462 and 1,424 predictions respectively, with records overlapping
across budgets. For all 175 calibration fits the archive backend
reproduced class means, event blocks, event probabilities, concentration,
mixture weight, expected corrected difference and joint negative log
likelihood exactly. On shallow pairs the largest event-probability
difference between the NumPy/SciPy and archive implementations was
below 4.5 × 10⁻¹⁶. The optional Rust backend reproduces the original
random streams for deep counts.

In verification.json, original identifies the earlier development
scripts and full tables. The tested_inputs hashes refer to the three
supplied files used for this wheel audit. The prediction table here
contains only the 4,348 reference rows. The report includes the wheel
checksum, license checks, software versions and scores at each budget.

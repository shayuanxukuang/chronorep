# ChronoRep

ChronoRep asks whether two branches of a lineage family will agree on their leading cell class. The Python package calibrates an upstream prediction of mean composition and predicts paired counts conditional on the number of cells recovered in each branch.

## Try the package

From the repository root, run the following commands with Python 3.10 or later.

~~~sh
python -m pip install "./software[test]"
python -m chronorep
python -m pytest -q software/tests
~~~

The demo uses synthetic counts. The standard backend needs NumPy and SciPy. The optional Rust backend reproduces the random stream used in the reference analysis. See the [API example and requirements](software/README.md), [implementation notes](software/PROVENANCE.md) and [verification record](software/verification.json).

## What to supply

Pass a family-by-class probability matrix and two observed count matrices for a calibration set. Use the same class order in every matrix. Predict on different families using frozen probabilities and the two observed capture totals. A fixed equal mixture allows the two branches to share a composition or to have independent compositions. The reported probability of agreement depends on how tied leaders are counted. Missing branches require a separate recovery model.

## Companion analysis scripts

This repository distributes the source code. The installable package and its tests are self-contained. The research scripts are intended for use in the matching analysis archive, which supplies the exact input data, split ledgers, simulated trials, protocols and fitted predictions. The publication archive contains a separate REPRODUCE.md with instructions. Running an analysis script from a source-only checkout will require its data.

| Directory | Analysis |
| --- | --- |
| software | Installable conditional predictor, optional Rust calculation and tests |
| biology | Lineage-pair decomposition and subgroup summaries |
| upstream | Whole-family validation of predictors, training-cell graphs and solver checks |
| theory | Information calculations and paired simulations |
| precapture | Ranking before either endpoint total is known |
| invivo | Joint code assignment, count calibration and shared-tag sensitivity |
| transfer | Cross-study calibration with a separate RNA-defined endpoint |
| external | Eligibility checks for other public studies |

The recipient analysis measures sampled compartments in one pair of mice. Overlapping barcode sets can share ancestry or measurement errors. These observations cannot establish performance across independent donors.

## License and citation

Kuanghao Wang and Hong Shi. ChronoRep, version 0.1.0. See [CITATION.cff](CITATION.cff) and the [MIT license](LICENSE). The software license covers original code and documentation. Third-party datasets remain subject to their source terms.

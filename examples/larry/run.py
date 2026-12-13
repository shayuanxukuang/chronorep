"""Compare paired count forecasts on one held-out LARRY library and day."""

import argparse
import csv
from functools import lru_cache
from itertools import combinations_with_replacement
from math import comb
from pathlib import Path

import numpy as np
from scipy.special import gammaln, logsumexp

from chronorep import fit

HERE = Path(__file__).resolve().parent


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.reader(stream))


def save(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        out = csv.writer(stream, lineterminator="\n")
        out.writerow(header)
        out.writerows(rows)


def load(folder):
    header, *rows = read(folder / "split.csv")
    if header[:2] != ["family", "role"]:
        raise ValueError("split.csv must start with family and role")
    ids, roles = np.array([r[:2] for r in rows]).T
    if len(set(ids)) != len(ids) or any(not s.strip() for s in ids):
        raise ValueError("Use each nonempty family identifier exactly once")
    cal, test = roles == "calibration", roles == "test"
    if not (cal | test).all() or cal.sum() < 4 or not test.any():
        raise ValueError("Supply at least four calibration families and one test family")
    arrays, labels = [], None
    for name, dtype in (("p", float), ("a", int), ("b", int)):
        head, *data = read(folder / (name + ".csv"))
        if labels is None:
            labels = head[1:]
        if head != ["family", *labels] or len(set(labels)) != len(labels):
            raise ValueError("Use the same class names and column order throughout")
        if [row[0] for row in data] != ids.tolist():
            raise ValueError(f"{name}.csv families must match split.csv in order")
        values = np.array([row[1:] for row in data], dtype=dtype)
        if values.shape != (len(ids), len(labels)):
            raise ValueError("Matrix dimensions disagree with headers")
        if name != "p" and (np.any(values < 0) or np.any(values.sum(axis=1) == 0)):
            raise ValueError("Both count matrices need nonnegative counts and positive totals")
        arrays.append(values)
    return labels, ids[test], cal, test, *arrays


def unique_leader(x):
    top = x.max(axis=1, keepdims=True)
    return np.where((x == top).sum(axis=1) == 1, x.argmax(axis=1), -1)


@lru_cache(maxsize=32)
def possibilities(n, k):
    counts = np.array([np.bincount(draw, minlength=k)
                       for draw in combinations_with_replacement(range(k), n)])
    return counts, unique_leader(counts)


def enumerate_pair(p, alpha, w, a, b):
    """Independently sum every count pair for small totals as a numerical check."""
    n, m, k = int(a.sum()), int(b.sum()), len(p)
    states = comb(n + k - 1, n) * comb(m + k - 1, m)
    if max(n, m) > 8 or states * k > 2_000_000:
        raise ValueError("Example enumeration is too large. Use --package-only for larger totals.")
    x, i = possibilities(n, k)
    y, j = possibilities(m, k)

    def log_moment(z):
        u = alpha * p
        return ((gammaln(u + z) - gammaln(u)).sum(axis=-1)
                + gammaln(alpha) - gammaln(alpha + z.sum(axis=-1)))

    def log_coefficient(z):
        return gammaln(z.sum(axis=1) + 1) - gammaln(z + 1).sum(axis=1)

    shared = log_moment(x[:, None] + y)
    if w < 1:
        independent = log_moment(x)[:, None] + log_moment(y)
        shared = np.logaddexp(np.log(w) + shared, np.log1p(-w) + independent)
    log_mass = shared + log_coefficient(x)[:, None] + log_coefficient(y)
    np.testing.assert_allclose(logsumexp(log_mass), 0.0, atol=2e-9)
    mass = np.exp(log_mass)
    unique = (i[:, None] >= 0) & (j >= 0)
    match = unique & (i[:, None] == j)
    nll = -log_mass[np.all(x == a, axis=1), np.all(y == b, axis=1)].item()
    return mass[unique].sum(), mass[match].sum(), nll


def predict(folder, package_only):
    labels, ids, cal, test, p, a, b = load(folder)
    x, y = a[test], b[test]
    n, m = x.sum(axis=1), y.sum(axis=1)
    leader_a, leader_b = unique_leader(x), unique_leader(y)
    u = (leader_a >= 0) & (leader_b >= 0)
    j = u & (leader_a == leader_b)

    # Only calibration families supply labels to fit(). The two test totals
    # enter predict(). The test class counts enter the scoring step.
    methods = {}
    for name, inputs in (("Shrink-half", p), ("Local-pop-half", np.full_like(p, 1 / p.shape[1]))):
        model = fit(inputs[cal], a[cal], b[cal])
        prediction = model.predict(inputs[test], n, m)
        nll = -prediction.logpmf(x, y)
        np.testing.assert_allclose(nll, -model.logpmf(inputs[test], x, y), atol=1e-10)
        methods[name] = (model.shrink, model.alpha, model.w, prediction.p, prediction.prob_j, nll)

    if not package_only:
        alpha = float((folder / "source_alpha.txt").read_text(encoding="utf-8"))
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError("Supply a positive source concentration")
        methods["Frozen shared"] = (None, alpha, 1.0, p[test], None, None)

    results, scores, bins = [], [], []
    for name, (shrink, alpha, w, q, prob_j, nll) in methods.items():
        prob_u = None
        if not package_only:
            enumerated = np.array([enumerate_pair(row, alpha, w, xi, yi)
                                   for row, xi, yi in zip(q, x, y)])
            prob_u, exact_j, exact_nll = enumerated.T
            if prob_j is None:
                prob_j, nll = exact_j, exact_nll
            else:
                np.testing.assert_allclose(prob_j, exact_j, rtol=0, atol=2e-9)
                np.testing.assert_allclose(nll, exact_nll, rtol=0, atol=2e-9)

        error = ((q - x / n[:, None]) ** 2 + (q - y / m[:, None]) ** 2).sum(axis=1) / 2
        brier = (prob_j - j) ** 2
        for r, family in enumerate(ids):
            results.append([family, name, n[r], m[r], int(u[r]), int(j[r]),
                            None if prob_u is None else prob_u[r], prob_j[r],
                            None if prob_u is None else prob_j[r] / prob_u[r],
                            nll[r], error[r], brier[r]])
        scores.append([name, 0 if name == "Frozen shared" else int(cal.sum()), len(ids),
                       shrink, alpha, w, nll.mean(), error.mean(), brier.mean(),
                       prob_j.mean(), j.mean(), None if prob_u is None else prob_u.mean(),
                       u.mean(), None if prob_u is None or not u.any() else (prob_j[u] / prob_u[u]).mean(),
                       j[u].mean() if u.any() else None])
        # Forecast tertiles, keeping identical probabilities in the same group.
        cuts = np.quantile(prob_j, [1 / 3, 2 / 3])
        index = np.searchsorted(cuts, prob_j, side="left")
        for k in sorted(set(index)):
            members = index == k
            bins.append([name, prob_j[members].min(), prob_j[members].max(), members.sum(),
                         prob_j[members].mean(), j[members].mean()])
    adjusted = methods["Shrink-half"][3]
    return results, scores, bins, (["family", *labels], [[f, *q] for f, q in zip(ids, adjusted)])


def plot(bins, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    fonts = {font.name for font in font_manager.fontManager.ttflist}
    font = next((v for v in ("Arial", "Helvetica", "Liberation Sans") if v in fonts), "sans-serif")
    names = list(dict.fromkeys(row[0] for row in bins))
    with plt.rc_context({"font.family": font, "font.size": 8, "axes.linewidth": 0.65,
                         "axes.spines.right": False, "axes.spines.top": False,
                         "xtick.major.size": 3, "ytick.major.size": 3,
                         "xtick.major.width": .6, "ytick.major.width": .6}):
        fig, axes = plt.subplots(1, len(names), figsize=(2.34 * len(names), 2.38),
                                 sharex=True, sharey=True, layout="constrained")
        for ax, name, color, marker in zip(axes, names, ["#0072B2", "#D55E00", "#555555"], "s^o"):
            points = [row for row in bins if row[0] == name]
            ax.plot([0, 1], [0, 1], color="#666666", ls="--", lw=.65)
            ax.plot([r[4] for r in points], [r[5] for r in points],
                    marker=marker, color=color, lw=.9, ms=4)
            sizes = ", ".join(str(r[3]) for r in points)
            ax.text(.96, .06, "n = " + sizes, transform=ax.transAxes, ha="right", fontsize=7)
            ax.set(xlim=(-.015, 1.02), ylim=(-.015, 1.02), xticks=np.arange(0, 1.1, .2),
                   yticks=np.arange(0, 1.1, .2), xlabel="Predicted probability of J")
            ax.set_aspect("equal")
            ax.set_title(name, fontsize=8.5)
        axes[0].set_ylabel("Observed frequency of J")
        fig.savefig(path, dpi=300, facecolor="white")
        plt.close(fig)


def run(folder, out, package_only=False):
    results, scores, bins, adjusted = predict(folder, package_only)
    out.mkdir(parents=True, exist_ok=True)
    save(out / "predictions.csv",
         ["family", "method", "n1", "n2", "observed_u", "observed_j", "prob_u",
          "prob_j", "prob_same_given_u", "nll", "composition_error", "brier_j"], results)
    save(out / "summary.csv",
         ["method", "calibration", "test", "shrink", "alpha", "w", "nll",
          "composition_error", "brier_j", "predicted_j", "observed_j", "predicted_u",
          "observed_u", "predicted_same_given_u", "observed_same_given_u"], scores)
    save(out / "calibration.csv",
         ["method", "min_prediction", "max_prediction", "families", "predicted_j", "observed_j"], bins)
    save(out / "adjusted_p.csv", *adjusted)
    plot(bins, out / "calibration.png")
    print("Method            Joint NLL    Brier J    Mean P(J)    Observed J")
    for row in scores:
        print(f"{row[0]:16}  {row[6]:9.6f}  {row[8]:9.6f}    {row[9]:9.6f}     {row[10]:9.6f}")


def check(out):
    for file in ("predictions.csv", "summary.csv", "adjusted_p.csv", "calibration.csv"):
        observed, expected = read(out / file), read(HERE / "expected" / file)
        if len(observed) != len(expected) or observed[0] != expected[0]:
            raise ValueError(f"Output dimensions or header changed in {file}")
        for actual, reference in zip(observed[1:], expected[1:]):
            if len(actual) != len(reference):
                raise ValueError(f"Output row width changed in {file}")
            for x, y in zip(actual, reference):
                if x != y:
                    np.testing.assert_allclose(float(x), float(y), atol=1e-7, rtol=1e-7, err_msg=file)
    print("All four tables match the expected values.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE / "input")
    parser.add_argument("--out", type=Path, default=HERE / "results")
    parser.add_argument("--package-only", action="store_true",
                        help="Skip small-count enumeration, source-only comparison and P(U)")
    parser.add_argument("--check", action="store_true", help="Compare the supplied example to expected/")
    args = parser.parse_args()
    if args.check and (args.package_only or args.out.resolve() == (HERE / "expected").resolve()):
        parser.error("--check requires the full example and a separate output directory")
    run(args.input, args.out, args.package_only)
    if args.check:
        check(args.out)

"""Replay saved calibration examples using the installed package."""

from pathlib import Path
import numpy as np
from chronorep import fit


def replay(root, m=16, seed=2026121300):
    """Recompute one saved point draw, including all eligible strata and folds."""
    import hashlib
    import json
    import pandas as pd

    records = pd.read_csv(root / "data/records.csv", float_precision="round_trip")
    roles = pd.read_csv(root / "tables/calibration.csv")
    roles = roles[(roles.m == m) & (roles.seed == seed)]
    if roles.empty:
        raise ValueError("No matching saved calibration draw")
    saved = pd.read_parquet(
        root / "tables/predictions.parquet",
        filters=[("method", "==", "Shrink-half"), ("m", "==", m), ("seed", "==", seed)],
    ).set_index(["study", "row"], verify_integrity=True)

    def matrix(column):
        return np.stack(column.map(json.loads))

    errors = {}
    visited = set()
    choices = []
    shallow = 0
    max_shallow_error = 0.0
    for (job, fold), role in roles.groupby(["job", "fold"]):
        pool = records[records.job == job].set_index("row")
        role = role.sort_values("rank_in_calibration")
        cal = pool.loc[role.row]
        test = pool[pool.fold == fold]
        np.testing.assert_array_equal(cal.family, role.family)
        np.testing.assert_array_equal(role.inner_fold, np.arange(m) % 4)
        if cal.family.nunique() != m or (cal.fold == fold).any():
            raise ValueError("Invalid calibration assignment")
        model = fit(matrix(cal.p), matrix(cal.a), matrix(cal.b))
        choices.append(model.shrink)
        seeds = np.array(
            [
                int.from_bytes(
                    hashlib.sha256(f"20261212|{job}|{row}".encode()).digest()[:8],
                    "little",
                )
                for row in test.index
            ],
            dtype=np.uint64,
        )
        pred = model.predict(matrix(test.p), test.n1, test.n2, seeds, backend="archive")
        use = (test.n1 <= 8) & (test.n2 <= 8)
        shallow += int(use.sum())
        if use.any():
            h = test[use]
            fallback = model.predict(matrix(h.p), h.n1, h.n2)
            err = abs(fallback.prob_j - pred.prob_j[use.to_numpy()]).max()
            max_shallow_error = max(max_shallow_error, float(err))
            np.testing.assert_allclose(
                fallback.prob_j, pred.prob_j[use.to_numpy()], atol=1e-10, rtol=0
            )
        keys = list(zip(test.study, test.index))
        ref = saved.loc[keys]
        visited.update(keys)
        checks = {
            "alpha": (pred.alpha, ref.alpha.to_numpy()),
            "w": (pred.w, ref.w.to_numpy()),
            "p": (
                pred.p,
                ref[[f"mean_{j}" for j in range(pred.p.shape[1])]].to_numpy(),
            ),
            "blocks": (pred.blocks, ref[[f"block_{j}" for j in range(8)]].to_numpy()),
            "prob_j": (pred.prob_j, ref.prob.to_numpy()),
            "expected_d": (pred.expected_d, ref.expected_D.to_numpy()),
            "nll": (-pred.logpmf(matrix(test.a), matrix(test.b)), ref.nll.to_numpy()),
        }
        for key, (new, old) in checks.items():
            np.testing.assert_allclose(
                new, old, rtol=1e-9, atol=1e-10, err_msg=f"{job} fold {fold} {key}"
            )
            errors[key] = max(errors.get(key, 0.0), float(np.max(abs(new - old))))
    if visited != set(saved.index):
        raise ValueError("Incomplete replay")
    return dict(
        m=m,
        seed=seed,
        rows=len(visited),
        fits=len(choices),
        shallow=shallow,
        max_numpy_shallow_error=max_shallow_error,
        nonzero_shrink=int(np.count_nonzero(choices)),
        max_abs_error=errors,
    )


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(
        description="Replay a saved Shrink-half point draw"
    )
    parser.add_argument(
        "root", type=Path, help="Path to the extracted reproducibility archive containing data/ and tables/"
    )
    parser.add_argument("--m", type=int, choices=[8, 16, 32], default=16)
    parser.add_argument("--seed", type=int, default=2026121300)
    args = parser.parse_args()
    print(json.dumps(replay(args.root, args.m, args.seed), indent=2))

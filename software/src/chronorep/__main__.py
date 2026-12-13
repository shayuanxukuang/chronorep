"""Self-contained example using synthetic data."""

import numpy as np
from . import fit


def main():
    p = np.tile([0.4, 0.6], (8, 1))
    a = np.array([[3, 1], [1, 2], [0, 1], [2, 2]] * 2)
    model = fit(p, a, a[::-1])
    new_p = np.array([[0.45, 0.55], [0.35, 0.65]])
    pred = model.predict(new_p, [3, 1], [4, 2], seeds=[3101, 3102])
    print("Synthetic two-well example")
    print(
        f"Shrinkage {model.shrink:.2f}   concentration {model.alpha:.5g}   w {model.w}"
    )
    print("Mean class probabilities", pred.p)
    print("Probability of matching unique leaders", pred.prob_j)
    print("Expected corrected difference", pred.expected_d)
    print("Paired NLL", -pred.logpmf([[2, 1], [0, 1]], [[1, 3], [0, 2]]))


if __name__ == "__main__":
    main()

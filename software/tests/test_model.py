import numpy as np
import pytest

from chronorep import fit


def fixture_model(m=8):
    p = np.tile([0.4, 0.6], (m, 1))
    a = np.array([[3, 1], [1, 2], [0, 1], [2, 2]] * 5)[:m]
    return fit(p, a, a[::-1])


def test_exact_probabilities_and_mass():
    model = fixture_model()
    u, v = np.indices((4, 5)).reshape(2, -1)
    c, d = np.column_stack((u, 3 - u)), np.column_stack((v, 4 - v))
    p = np.tile([0.45, 0.55], (len(u), 1))
    pred = model.predict(p, c.sum(1), d.sum(1))
    prob = np.exp(pred.logpmf(c, d))
    np.testing.assert_allclose(prob.sum(), 1.0, atol=1e-9)
    np.testing.assert_allclose(model.logpmf(p, c, d), pred.logpmf(c, d))
    match = ((2 * u - 3) * (2 * v - 4)) > 0
    np.testing.assert_allclose(prob[match].sum(), pred.prob_j, atol=1e-9)
    dist = ((c / 3 - d / 4) ** 2).sum(1)
    correction = (1 - ((c / 3) ** 2).sum(1)) / 2 + (1 - ((d / 4) ** 2).sum(1)) / 3
    np.testing.assert_allclose(prob @ (dist - correction), pred.expected_d, atol=1e-9)
    with pytest.raises(ValueError):
        pred.logpmf(c, c)


def test_simulation_against_full_paired_mass():
    model = fixture_model(11)
    u, v = np.indices((11, 10)).reshape(2, -1)
    a, b = np.column_stack((u, 10 - u)), np.column_stack((v, 9 - v))
    p = np.tile([0.35, 0.65], (len(a), 1))
    exact = np.exp(model.logpmf(p, a, b))[((2 * u - 10) * (2 * v - 9)) > 0].sum()
    out = model.predict(p[:1], [10], [9], seeds=[55], draws=65536)
    assert abs(out.prob_j.item() - exact) < 0.01


def test_stream_alignment():
    model = fixture_model(9)
    p = np.array([[0.12, 0.88], [0.3, 0.7]], dtype=np.float32)
    a = model.predict(p, [12, 8], [5, 11], seeds=[2**64 - 2, 345])
    b = model.predict(p[::-1], [11, 5], [8, 12], seeds=[345, 2**64 - 2])
    np.testing.assert_array_equal(a.blocks, b.blocks[::-1])
    assert ((a.blocks >= 0) & (a.blocks <= 1)).all()


def test_ties_and_limits():
    p = np.tile([0.5, 0.5], (7, 1))
    counts = np.ones((7, 2), dtype=int)
    model = fit(p, counts, counts)
    assert model.shrink == 1 and model.w == 0.5
    out = model.predict([[0.9, 0.1]], [1], [1])
    np.testing.assert_allclose(out.p, [[0.5, 0.5]])
    np.testing.assert_allclose(out.prob_j, 0.5 + 0.25 / (1 + model.alpha))
    singleton = np.tile([1, 0], (7, 1))
    with pytest.warns(RuntimeWarning):
        assert fit(p, singleton, singleton).alpha == 1e5


def test_input_contract():
    p = np.tile([0.5, 0.5], (8, 1))
    a = np.ones((8, 2), dtype=int)
    for bad in [p[:3], p * 0.8, np.tile([1.0, 0.0], (8, 1)), p + np.nan]:
        with pytest.raises(ValueError):
            fit(bad, a, a)
    for bad in [a * 0, -a, a * 0.5, a[:, 0]]:
        with pytest.raises(ValueError):
            fit(p, a, bad)
    model = fit(p, a, a)
    with pytest.raises(ValueError):
        model.predict([[0.1, 0.4, 0.5]], [1], [1])
    for invalid in [[0], [-1], [1, 2], [1.2]]:
        with pytest.raises(ValueError):
            model.predict(p[:1], invalid, [1])
    for extra in [dict(seeds=[-2]), dict(draws=3), dict(backend="unknown")]:
        with pytest.raises(ValueError):
            model.predict(p[:1], [1], [1], **extra)

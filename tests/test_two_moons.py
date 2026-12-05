import numpy as np
import pytest

from neural_network.data import make_two_moons


def test_make_two_moons_is_shaped_shuffled_and_reproducible():
    X1, y1 = make_two_moons(n_samples=101, noise=0.15, seed=42)
    X2, y2 = make_two_moons(n_samples=101, noise=0.15, seed=42)

    assert X1.shape == (101, 2)
    assert y1.shape == (101, 1)
    assert np.isfinite(X1).all()
    np.testing.assert_array_equal(X1, X2)
    np.testing.assert_array_equal(y1, y2)
    np.testing.assert_array_equal(np.unique(y1, return_counts=True)[1], [50, 51])


@pytest.mark.parametrize(
    ("n_samples", "noise"),
    [(1, 0.1), (20, -0.1), (20, float("inf"))],
)
def test_make_two_moons_rejects_invalid_parameters(n_samples, noise):
    with pytest.raises(ValueError):
        make_two_moons(n_samples=n_samples, noise=noise, seed=1)

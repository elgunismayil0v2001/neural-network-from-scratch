import numpy as np


def make_two_moons(
    n_samples: int = 200,
    noise: float = 0.1,
    seed: int | None = None,
):
    """Generate a shuffled, two-class crescent dataset without extra packages.

    Returns ``X`` with shape ``(n_samples, 2)`` and binary labels ``y`` with
    shape ``(n_samples, 1)``. Class zero is the upper arc; class one is the
    lower arc shifted to the right.
    """
    if not isinstance(n_samples, int) or isinstance(n_samples, bool) or n_samples < 2:
        raise ValueError("n_samples must be an integer of at least 2.")
    if not np.isfinite(noise) or noise < 0:
        raise ValueError("noise must be finite and non-negative.")

    rng = np.random.default_rng(seed)
    outer_count = n_samples // 2
    inner_count = n_samples - outer_count
    outer_angles = np.pi * rng.random(outer_count)
    inner_angles = np.pi * rng.random(inner_count)

    outer = np.column_stack((np.cos(outer_angles), np.sin(outer_angles)))
    inner = np.column_stack((1 - np.cos(inner_angles), 0.5 - np.sin(inner_angles)))
    X = np.vstack((outer, inner))
    y = np.concatenate((np.zeros(outer_count), np.ones(inner_count)))

    if noise:
        X += rng.normal(0.0, noise, size=X.shape)

    indices = rng.permutation(n_samples)
    return X[indices], y[indices].reshape(-1, 1)


def create_batch(
    X: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    shuffle: bool = True,
    seed: int | None = None,
):
    """Yield batches of paired input features and labels."""
    X = np.asarray(X)
    y = np.asarray(y)
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer.")
    if X.ndim == 0 or y.ndim == 0:
        raise ValueError("X and y must have a sample dimension.")
    if X.shape[0] != y.shape[0]:
        raise ValueError("The number of samples in X and y must be the same.")

    indices = np.arange(X.shape[0])
    if shuffle:
        np.random.default_rng(seed).shuffle(indices)

    for start in range(0, len(indices), batch_size):
        batch_indices = indices[start:start + batch_size]
        yield X[batch_indices], y[batch_indices]

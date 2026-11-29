
import numpy as np
import pytest
from neural_network.losses import MeanSquaredError, BinaryCrossEntropy


def test_mse_forward_backward():
    y_true = np.array([[1.0], [0.0], [1.0], [0.0]])
    y_pred = np.array([[0.8], [0.2], [0.9], [0.1]])

    mse = MeanSquaredError()

    # Forward
    loss = mse.forward(y_true, y_pred)

    expected_loss = 0.025
    np.testing.assert_allclose(loss, expected_loss)

    # Backward
    gradient = mse.backward(y_true, y_pred)

    expected_gradient = np.array([
        [-0.1],
        [0.1],
        [-0.05],
        [0.05]
    ])

    assert gradient.shape == y_pred.shape
    np.testing.assert_allclose(gradient, expected_gradient)


def test_bce_forward_backward():
    y_true = np.array([[1.0], [0.0], [1.0], [0.0]])
    y_pred = np.array([[0.9], [0.2], [0.8], [0.1]])

    bce = BinaryCrossEntropy()

    # Forward
    loss = bce.forward(y_true, y_pred)

    expected_loss = -np.mean(
        y_true * np.log(y_pred)
        + (1 - y_true) * np.log(1 - y_pred)
    )

    np.testing.assert_allclose(loss, expected_loss)

    # Backward
    gradient = bce.backward(y_true, y_pred)

    expected_gradient = (
        -y_true / y_pred
        + (1 - y_true) / (1 - y_pred)
    ) / y_true.size

    assert gradient.shape == y_pred.shape
    np.testing.assert_allclose(gradient, expected_gradient)


def test_mse_shape_mismatch():
    mse = MeanSquaredError()

    y_true = np.array([[1.0], [0.0]])
    y_pred = np.array([[0.5, 0.5], [0.2, 0.8]])

    with pytest.raises(ValueError):
        mse.forward(y_true, y_pred)

    with pytest.raises(ValueError):
        mse.backward(y_true, y_pred)


def test_bce_shape_mismatch():
    bce = BinaryCrossEntropy()

    y_true = np.array([[1.0], [0.0]])
    y_pred = np.array([[0.5, 0.5], [0.2, 0.8]])

    with pytest.raises(ValueError):
        bce.forward(y_true, y_pred)

    with pytest.raises(ValueError):
        bce.backward(y_true, y_pred)


def test_bce_clipping():
    bce = BinaryCrossEntropy()

    y_true = np.array([[1.0], [0.0]])
    y_pred = np.array([[0.0], [1.0]])

    loss = bce.forward(y_true, y_pred)

    assert np.isfinite(loss)

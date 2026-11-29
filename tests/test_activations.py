import numpy as np
import pytest
from neural_network.activations import ReLU, Sigmoid, Tanh


def test_relu_forward_backward():
    np.random.seed(0)
    x = np.random.randn(5, 5)
    relu = ReLU()

    # Forward pass
    output = relu.forward(x)
    expected_output = np.maximum(0, x)
    np.testing.assert_allclose(output, expected_output)

    # Backward pass
    dA = np.random.randn(5, 5)
    dZ = relu.backward(dA)
    expected_dZ = dA * (x > 0).astype(float)
    np.testing.assert_allclose(dZ, expected_dZ)


def test_sigmoid_forward_backward():
    np.random.seed(0)
    x = np.random.randn(5, 5)
    sigmoid = Sigmoid()

    # Forward pass
    output = sigmoid.forward(x)
    expected_output = 1 / (1 + np.exp(-x))
    np.testing.assert_allclose(output, expected_output)

    # Backward pass
    dA = np.random.randn(5, 5)
    dZ = sigmoid.backward(dA)
    expected_dZ = dA * expected_output * (1 - expected_output)
    np.testing.assert_allclose(dZ, expected_dZ)

def test_tanh_forward_backward():
    np.random.seed(0)
    x = np.random.randn(5, 5)
    tanh = Tanh()

    # Forward pass
    output = tanh.forward(x)
    expected_output = np.tanh(x)
    np.testing.assert_allclose(output, expected_output)

    # Backward pass
    dA = np.random.randn(5, 5)
    dZ = tanh.backward(dA)
    expected_dZ = dA * (1 - expected_output ** 2)
    np.testing.assert_allclose(dZ, expected_dZ)

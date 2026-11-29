import numpy as np
import pytest
from neural_network.layers import Dense


def test_dense_gradient_check():
    np.random.seed(0)
    input_size = 3
    output_size = 2
    batch_size = 4

    # Create a Dense layer
    dense_layer = Dense(input_size, output_size)

    # Create random input data and perform forward pass
    X = np.random.randn(batch_size, input_size)
    dense_layer.forward(X)

    # Create random gradient for the output
    dZ = np.random.randn(batch_size, output_size)

    # Perform backward pass to get analytical gradients
    dX_analytical = dense_layer.backward(dZ)

    # Numerical gradient checking
    epsilon = 1e-7
    numerical_dW = np.zeros_like(dense_layer.weights)
    numerical_db = np.zeros_like(dense_layer.biases)

    for i in range(dense_layer.weights.shape[0]):
        for j in range(dense_layer.weights.shape[1]):
            original_value = dense_layer.weights[i, j]
            dense_layer.weights[i, j] = original_value + epsilon
            plus_output = dense_layer.forward(X)
            loss_plus = np.sum(plus_output * dZ)

            dense_layer.weights[i, j] = original_value - epsilon
            minus_output = dense_layer.forward(X)
            loss_minus = np.sum(minus_output * dZ)

            numerical_dW[i, j] = (loss_plus - loss_minus) / (2 * epsilon)
            dense_layer.weights[i, j] = original_value  # Reset to original value

    for i in range(dense_layer.biases.shape[1]):
        original_value = dense_layer.biases[0, i]
        dense_layer.biases[0, i] = original_value + epsilon
        plus_output = dense_layer.forward(X)
        loss_plus = np.sum(plus_output * dZ)

        dense_layer.biases[0, i] = original_value - epsilon
        minus_output = dense_layer.forward(X)
        loss_minus = np.sum(minus_output * dZ)

        numerical_db[0, i] = (loss_plus - loss_minus) / (2 * epsilon)
        dense_layer.biases[0, i] = original_value  # Reset to original value

    # Compare analytical and numerical gradients
    np.testing.assert_allclose(dense_layer.dW, numerical_dW, rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(dense_layer.db, numerical_db, rtol=1e-5, atol=1e-7)

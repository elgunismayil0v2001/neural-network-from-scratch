from neural_network import SGD, Momentum, RMSProp, Adam
import numpy as np
import pytest

from neural_network.optimizers import RMSProp


def test_sgd_update():
    params = [np.array([1.0, 2.0, 3.0])]
    grads = [np.array([0.1, 0.2, 0.3])]
    learning_rate = 0.01

    optimizer = SGD(learning_rate=learning_rate)
    optimizer.update(params, grads)

    expected = np.array([0.999, 1.998, 2.997])
    np.testing.assert_allclose(params[0], expected)



def test_sgd_invalid_learning_rate():
    with pytest.raises(ValueError):
        SGD(learning_rate=-0.01)  # Negative learning rate should raise ValueError

    with pytest.raises(ValueError):
        SGD(learning_rate=0)  # Zero learning rate should raise ValueError

    with pytest.raises(ValueError):
        SGD(learning_rate=float('inf'))  # Infinite learning rate should raise ValueError

    with pytest.raises(ValueError):
        SGD(learning_rate=float('nan'))  # NaN learning rate should raise ValueError


def test_momentum_update():
    # Initialize parameters and gradients
    params = [np.array([1.0, 2.0, 3.0])]
    grads = [np.array([0.1, 0.2, 0.3])]
    learning_rate = 0.01
    momentum = 0.9

    # Create a Momentum optimizer instance
    optimizer = Momentum(learning_rate=learning_rate, momentum=momentum)

    # Store original parameters for comparison
    original_params = [param.copy() for param in params]

    # Update parameters using the optimizer
    optimizer.update(params, grads)

    # Check if parameters have been updated correctly
    for i in range(len(params)):
        expected_value = original_params[i] - learning_rate * grads[i]
        np.testing.assert_allclose(params[i], expected_value, atol=1e-6)


def test_momentum_invalid_parameters():
    with pytest.raises(ValueError):
        Momentum(learning_rate=-0.01, momentum=0.9)  # Negative learning rate should raise ValueError

    with pytest.raises(ValueError):
        Momentum(learning_rate=0, momentum=0.9)  # Zero learning rate should raise ValueError

    with pytest.raises(ValueError):
        Momentum(learning_rate=float('inf'), momentum=0.9)  # Infinite learning rate should raise ValueError

    with pytest.raises(ValueError):
        Momentum(learning_rate=float('nan'), momentum=0.9)  # NaN learning rate should raise ValueError

    with pytest.raises(ValueError):
        Momentum(learning_rate=0.01, momentum=-0.1)  # Negative momentum should raise ValueError

    with pytest.raises(ValueError):
        Momentum(learning_rate=0.01, momentum=1.1)  # Momentum greater than or equal to 1 should raise ValueError

    with pytest.raises(ValueError):
        Momentum(learning_rate=0.01, momentum=float('inf'))  # Infinite momentum should raise ValueError

    with pytest.raises(ValueError):
        Momentum(learning_rate=0.01, momentum=float('nan'))  # NaN momentum should raise ValueError


def test_rmsprop_invalid_parameters():
    with pytest.raises(ValueError):
        RMSProp(learning_rate=-0.001, beta=0.9)  # Negative learning rate should raise ValueError

    with pytest.raises(ValueError):
        RMSProp(learning_rate=0, beta=0.9)  # Zero learning rate should raise ValueError

    with pytest.raises(ValueError):
        RMSProp(learning_rate=float('inf'), beta=0.9)  # Infinite learning rate should raise ValueError

    with pytest.raises(ValueError):
        RMSProp(learning_rate=float('nan'), beta=0.9)  # NaN learning rate should raise ValueError

    with pytest.raises(ValueError):
        RMSProp(learning_rate=0.001, beta=-0.1)  # Negative beta should raise ValueError

    with pytest.raises(ValueError):
        RMSProp(learning_rate=0.001, beta=1.1)  # Beta greater than or equal to 1 should raise ValueError

    with pytest.raises(ValueError):
        RMSProp(learning_rate=0.001, beta=float('inf'))  # Infinite beta should raise ValueError

    with pytest.raises(ValueError):
        RMSProp(learning_rate=0.001, beta=float('nan'))  # NaN beta should raise ValueError



def test_rmsprop_update():
    # Initialize parameters and gradients
    params = [np.array([1.0, 2.0, 3.0])]
    grads = [np.array([0.1, 0.2, 0.3])]
    learning_rate = 0.001
    beta = 0.9

    # Create an RMSProp optimizer instance
    optimizer = RMSProp(learning_rate=learning_rate, beta=beta)

    # Store original parameters for comparison
    original_params = [param.copy() for param in params]

    # Update parameters using the optimizer
    optimizer.update(params, grads)

    # Check if parameters have been updated correctly
    for i in range(len(params)):
        expected_value = original_params[i] - learning_rate * grads[i] / (
            np.sqrt((1 - beta) * grads[i] ** 2) + optimizer.epsilon
        )
        np.testing.assert_allclose(params[i], expected_value, atol=1e-6)



def test_adam_invalid_parameters():
    with pytest.raises(ValueError):
        Adam(learning_rate=-0.001, beta1=0.9, beta2=0.999)  # Negative learning rate should raise ValueError

    with pytest.raises(ValueError):
        Adam(learning_rate=0, beta1=0.9, beta2=0.999)  # Zero learning rate should raise ValueError

    with pytest.raises(ValueError):
        Adam(learning_rate=float('inf'), beta1=0.9, beta2=0.999)  # Infinite learning rate should raise ValueError

    with pytest.raises(ValueError):
        Adam(learning_rate=float('nan'), beta1=0.9, beta2=0.999)  # NaN learning rate should raise ValueError

    with pytest.raises(ValueError):
        Adam(learning_rate=0.001, beta1=-0.1, beta2=0.999)  # Negative beta1 should raise ValueError

    with pytest.raises(ValueError):
        Adam(learning_rate=0.001, beta1=1.1, beta2=0.999)  # Beta1 greater than or equal to 1 should raise ValueError

    with pytest.raises(ValueError):
        Adam(learning_rate=0.001, beta1=float('inf'), beta2=0.999)  # Infinite beta1 should raise ValueError

    with pytest.raises(ValueError):
        Adam(learning_rate=0.001, beta1=float('nan'), beta2=0.999)  # NaN beta1 should raise ValueError

    with pytest.raises(ValueError):
        Adam(learning_rate=0.001, beta1=0.9, beta2=-0.1)  # Negative beta2 should raise ValueError

    with pytest.raises(ValueError):
        Adam(learning_rate=0.001, beta1=0.9, beta2=1.1)  # Beta2 greater than or equal to 1 should raise ValueError

    with pytest.raises(ValueError):
        Adam(learning_rate=0.001, beta1=0.9, beta2=float('inf'))  # Infinite beta2 should raise ValueError

    with pytest.raises(ValueError):
        Adam(learning_rate=0.001, beta1=0.9, beta2=float('nan'))  # NaN beta2 should raise Value



def test_adam_update():
    # Initialize parameters and gradients
    params = [1.0, 2.0, 3.0]
    grads = [0.1, 0.2, 0.3]
    learning_rate = 0.001
    beta1 = 0.9
    beta2 = 0.999

    # Create an Adam optimizer instance
    optimizer = Adam(learning_rate=learning_rate, beta1=beta1, beta2=beta2)

    # Store original parameters for comparison
    original_params = params.copy()

    # Update parameters using the optimizer
    optimizer.update(params, grads)

    # Adam's bias-corrected first update scales each gradient by its magnitude.
    for i in range(len(params)):
        expected_value = original_params[i] - learning_rate * grads[i] / (
            abs(grads[i]) + optimizer.epsilon
        )
        np.testing.assert_allclose(params[i], expected_value, atol=1e-9)




def test_adam_update_with_zero_gradients():
    # Initialize parameters and zero gradients
    params = [np.array([1.0, 2.0, 3.0])]
    grads = [np.array([0.0, 0.0, 0.0])]
    learning_rate = 0.001
    beta1 = 0.9
    beta2 = 0.999

    # Create an Adam optimizer instance
    optimizer = Adam(learning_rate=learning_rate, beta1=beta1, beta2=beta2)

    # Store original parameters for comparison
    original_params = [param.copy() for param in params]

    # Update parameters using the optimizer
    optimizer.update(params, grads)

    # Check if parameters remain unchanged when gradients are zero
    for i in range(len(params)):
        np.testing.assert_allclose(params[i], original_params[i], atol=1e-6)

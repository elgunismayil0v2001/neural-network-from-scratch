import numpy as np

from neural_network.activations import ReLU, Sigmoid
from neural_network.layers import Dense
from neural_network.loss import BinaryCrossEntropy
from neural_network.optimizers import SGD
from neural_network.sequential import Sequential


def test_sequential_forward_shape():
    model = Sequential()

    model.add(Dense(2, 4, "He with Normal"))
    model.add(ReLU())
    model.add(Dense(4, 1, "Xavier with Normal"))
    model.add(Sigmoid())

    X = np.random.randn(5, 2)

    predictions = model.forward(X)

    assert predictions.shape == (5, 1)
    assert np.all(predictions >= 0)
    assert np.all(predictions <= 1)


def test_sequential_backward():
    model = Sequential()

    model.add(Dense(2, 4, "He with Normal"))
    model.add(ReLU())
    model.add(Dense(4, 1, "Xavier with Normal"))
    model.add(Sigmoid())

    X = np.random.randn(5, 2)

    predictions = model.forward(X)

    gradient = np.ones_like(predictions)

    input_gradient = model.backward(gradient)

    assert input_gradient.shape == X.shape
    
    
    
def test_get_params_and_grads():
    model = Sequential()

    model.add(Dense(2, 4, "He with Normal"))
    model.add(ReLU())
    model.add(Dense(4, 1, "Xavier with Normal"))
    model.add(Sigmoid())

    X = np.random.randn(5, 2)

    predictions = model.forward(X)
    gradient = np.ones_like(predictions)

    model.backward(gradient)

    params, grads = model.get_params_and_grads()

    assert len(params) == 4
    assert len(grads) == 4
    for param, grad in zip(params, grads):
        assert param.shape == grad.shape
        assert np.all(np.isfinite(grad))


def test_sequential_forward_backward_optimizer_integration():
    model = Sequential()
    first_dense = Dense(2, 4, "He with Normal", seed=1)
    second_dense = Dense(4, 1, "Xavier with Normal", seed=2)
    model.add(first_dense)
    model.add(ReLU())
    model.add(second_dense)
    model.add(Sigmoid())

    X = np.array([[0.1, 0.2], [0.8, 0.9], [0.3, 0.4]])
    y = np.array([[0.0], [1.0], [0.0]])
    loss_function = BinaryCrossEntropy()
    params_before = [
        param.copy()
        for layer in (first_dense, second_dense)
        for param in (layer.weights, layer.biases)
    ]

    predictions = model.forward(X)
    loss_gradient = loss_function.backward(y, predictions)
    input_gradient = model.backward(loss_gradient)
    params, grads = model.get_params_and_grads()
    SGD(learning_rate=0.1).update(params, grads)

    assert input_gradient.shape == X.shape
    assert np.isfinite(loss_function.forward(y, predictions))
    assert all(np.all(np.isfinite(grad)) for grad in grads)
    assert any(
        not np.array_equal(before, after)
        for before, after in zip(params_before, params)
    )

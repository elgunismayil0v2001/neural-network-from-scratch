import numpy as np

from neural_network.loss import BinaryCrossEntropy, LossFunction
from neural_network.data import create_batch
from neural_network.metrics import accuracy, precision, recall, f1_score
from neural_network.layers import Dense, ReLU, Sigmoid
from neural_network.optimizers import Optimizer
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
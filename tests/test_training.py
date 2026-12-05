import numpy as np
import pytest

from neural_network.layers import Dense
from neural_network.activations import ReLU, Sigmoid
from neural_network.sequential import Sequential
from neural_network.optimizers import Adam
from neural_network.loss import MeanSquaredError
from neural_network.training import (
    train_neural_network,
    evaluate_neural_network
)



def create_model():
    model = Sequential()

    model.add(Dense(2, 8, "He with Normal"))
    model.add(ReLU())
    model.add(Dense(8, 1, "Xavier with Normal"))
    model.add(Sigmoid())

    return model



def create_dataset():
    X = np.array([
        [0.1, 0.2],
        [0.2, 0.1],
        [0.8, 0.9],
        [0.9, 0.8],
        [0.3, 0.2],
        [0.7, 0.8],
        [0.1, 0.4],
        [0.9, 0.6]
    ])

    y = np.array([
        [0],
        [0],
        [1],
        [1],
        [0],
        [1],
        [0],
        [1]
    ])

    return X, y



def test_evaluate_neural_network():
    model = create_model()
    X, y = create_dataset()

    loss = evaluate_neural_network(model, X, y)

    assert np.isscalar(loss)
    assert np.isfinite(loss)
    assert loss >= 0
    
    
    
    
def test_evaluation_does_not_update_parameters():
    model = create_model()
    X, y = create_dataset()

    params_before = [
        param.copy()
        for layer in model.layers
        if isinstance(layer, Dense)
        for param in (layer.weights, layer.biases)
    ]

    evaluate_neural_network(model, X, y)

    params_after = [
        param
        for layer in model.layers
        if isinstance(layer, Dense)
        for param in (layer.weights, layer.biases)
    ]

    for before, after in zip(params_before, params_after):
        np.testing.assert_array_equal(before, after)


def test_evaluate_neural_network_uses_supplied_loss():
    model = create_model()
    X, y = create_dataset()
    predictions = model.forward(X)
    expected_loss = MeanSquaredError().forward(y, predictions)

    loss = evaluate_neural_network(model, X, y, MeanSquaredError())

    assert loss == pytest.approx(expected_loss)
        
        
        
        
def test_train_neural_network():
    model = create_model()
    X, y = create_dataset()

    optimizer = Adam(learning_rate=0.01)

    trained_model, train_history, val_history = train_neural_network(
        model=model,
        X_train=X,
        y_train=y,
        X_val=X,
        y_val=y,
        optimizer=optimizer,
        epochs=5,
        batch_size=4
    )

    assert trained_model is model
    assert len(train_history) == 5
    assert len(val_history) == 5

    assert np.all(np.isfinite(train_history))
    assert np.all(np.isfinite(val_history))
    
    
    
def test_training_updates_parameters():
    model = create_model()
    X, y = create_dataset()

    params_before = [
        param.copy()
        for layer in model.layers
        if isinstance(layer, Dense)
        for param in (layer.weights, layer.biases)
    ]

    optimizer = Adam(learning_rate=0.01)

    train_neural_network(
        model,
        X, y,
        X, y,
        optimizer,
        epochs=2,
        batch_size=4
    )

    params_after = [
        param
        for layer in model.layers
        if isinstance(layer, Dense)
        for param in (layer.weights, layer.biases)
    ]

    assert any(
        not np.array_equal(before, after)
        for before, after in zip(params_before, params_after)
    )


def test_training_processes_partial_final_batch():
    class CountingAdam(Adam):
        def __init__(self, learning_rate):
            super().__init__(learning_rate=learning_rate)
            self.update_count = 0

        def update(self, params, grads):
            self.update_count += 1
            super().update(params, grads)

    model = create_model()
    X, y = create_dataset()
    X, y = X[:5], y[:5]
    optimizer = CountingAdam(learning_rate=0.01)
    epochs = 3
    batch_size = 2

    _, train_history, val_history = train_neural_network(
        model, X, y, X, y, optimizer, epochs=epochs, batch_size=batch_size
    )

    batches_per_epoch = (len(X) + batch_size - 1) // batch_size
    assert optimizer.update_count == epochs * batches_per_epoch
    assert len(train_history) == len(val_history) == epochs
    assert np.all(np.isfinite(train_history))
    assert np.all(np.isfinite(val_history))

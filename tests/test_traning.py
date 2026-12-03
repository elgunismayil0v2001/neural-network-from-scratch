import numpy as np
import pytest

from neural_network.layers import Dense
from neural_network.activations import ReLU, Sigmoid
from neural_network.sequential import Sequential
from neural_network.optimizers import Adam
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
        for param in model.get_params_and_grads()[0]
    ]

    evaluate_neural_network(model, X, y)

    params_after = model.get_params_and_grads()[0]

    for before, after in zip(params_before, params_after):
        np.testing.assert_array_equal(before, after)
        
        
        
        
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
        for param in model.get_params_and_grads()[0]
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

    params_after = model.get_params_and_grads()[0]

    assert any(
        not np.array_equal(before, after)
        for before, after in zip(params_before, params_after)
    )
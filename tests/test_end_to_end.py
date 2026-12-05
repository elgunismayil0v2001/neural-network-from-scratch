import numpy as np

from neural_network.activations import ReLU, Sigmoid
from neural_network.layers import Dense
from neural_network.metrics import accuracy
from neural_network.optimizers import Adam
from neural_network.sequential import Sequential
from neural_network.training import evaluate_neural_network, train_neural_network


def test_end_to_end_training_learns_and_classifies_and_gate():
    X = np.array([
        [0.1, 0.1],
        [0.1, 0.9],
        [0.9, 0.1],
        [0.9, 0.9],
    ])
    y = np.array([[0.0], [0.0], [0.0], [1.0]])

    model = Sequential()
    model.add(Dense(2, 4, "He with Normal", seed=1))
    model.add(ReLU())
    model.add(Dense(4, 1, "Xavier with Normal", seed=2))
    model.add(Sigmoid())

    initial_loss = evaluate_neural_network(model, X, y)
    trained_model, train_history, val_history = train_neural_network(
        model,
        X,
        y,
        X,
        y,
        Adam(learning_rate=0.03),
        epochs=250,
        batch_size=len(X),
    )

    predictions = trained_model.forward(X)
    predicted_labels = (predictions >= 0.5).astype(int).ravel()
    final_loss = evaluate_neural_network(trained_model, X, y)

    assert trained_model is model
    assert final_loss < initial_loss * 0.1
    assert accuracy(y.ravel().astype(int), predicted_labels) == 1.0
    assert len(train_history) == len(val_history) == 250
    assert np.all(np.isfinite(train_history))
    assert np.all(np.isfinite(val_history))

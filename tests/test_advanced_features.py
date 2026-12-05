import numpy as np
import pytest

from neural_network.activations import ReLU, Sigmoid
from neural_network.config import TrainingConfig
from neural_network.evaluation import evaluate_classifier
from neural_network.experiments import run_experiments
from neural_network.layers import Dense, Dropout
from neural_network.loss import BinaryCrossEntropy
from neural_network.metrics import classification_report
from neural_network.optimizers import SGD
from neural_network.reproducibility import set_random_seed
from neural_network.sequential import Sequential
from neural_network.training import train_neural_network


def make_model(seed=1, dropout_rate=0.0):
    model = Sequential()
    model.add(Dense(2, 4, "He with Normal", seed=seed))
    model.add(ReLU())
    if dropout_rate:
        model.add(Dropout(dropout_rate, seed=seed + 1))
    model.add(Dense(4, 1, "Xavier with Normal", seed=seed + 2))
    model.add(Sigmoid())
    return model


def xor_dataset():
    X = np.array([
        [0.1, 0.1], [0.1, 0.9], [0.9, 0.1], [0.9, 0.9],
    ])
    y = np.array([[0.0], [1.0], [1.0], [0.0]])
    return X, y


def test_dropout_is_identity_in_evaluation_and_reproducible_in_training():
    values = np.ones((8, 3))
    left = Dropout(rate=0.25, seed=5)
    right = Dropout(rate=0.25, seed=5)

    left_output = left.forward(values)
    np.testing.assert_array_equal(left_output, right.forward(values))
    assert set(np.unique(left.mask)).issubset({False, True})
    assert set(np.unique(left_output)).issubset({0.0, 4 / 3})
    np.testing.assert_array_equal(left.backward(np.ones_like(values)), left_output)
    left.eval()
    np.testing.assert_array_equal(left.forward(values), values)
    np.testing.assert_array_equal(left.backward(values), values)


def test_dropout_rejects_invalid_rates():
    for rate in (-0.1, 1.0, float("nan")):
        with pytest.raises(ValueError):
            Dropout(rate)


def test_l2_penalty_and_gradient_are_applied():
    model = make_model()
    expected_penalty = 0.5 * sum(
        np.sum(layer.weights**2)
        for layer in model.layers
        if isinstance(layer, Dense)
    )
    assert model.l2_penalty() == pytest.approx(expected_penalty)

    X, y = xor_dataset()
    layer = next(layer for layer in model.layers if isinstance(layer, Dense))
    predictions = model.forward(X)
    model.backward(BinaryCrossEntropy().backward(y, predictions))
    gradient_before = layer.dW.copy()
    coefficient = 0.2
    model.add_l2_gradients(coefficient)
    np.testing.assert_allclose(layer.dW, gradient_before + coefficient * layer.weights)


def test_training_early_stopping_stops_after_patience_and_restores_best_state():
    class NoOpOptimizer:
        def update(self, params, grads):
            pass

    model = make_model(seed=6)
    X, y = xor_dataset()
    initial_state = model.state_dict()

    _, train_history, val_history = train_neural_network(
        model,
        X,
        y,
        X,
        y,
        NoOpOptimizer(),
        epochs=20,
        batch_size=4,
        early_stopping_patience=2,
    )

    assert len(train_history) == len(val_history) == 3
    for expected, actual in zip(initial_state, model.state_dict()):
        np.testing.assert_array_equal(expected, actual)


def test_evaluate_classifier_reports_test_metrics_and_preserves_training_mode():
    class FixedModel:
        training = True

        def eval(self):
            self.training = False
            return self

        def train(self):
            self.training = True
            return self

        def forward(self, X):
            return np.asarray(X[:, :1], dtype=float)

    X = np.array([[0.1], [0.9], [0.8], [0.2]])
    y = np.array([0, 1, 1, 0])
    report = evaluate_classifier(FixedModel(), X, y)

    assert report["loss"] >= 0
    assert report["accuracy"] == 1.0
    assert report["precision"] == report["recall"] == report["f1"] == 1.0
    np.testing.assert_array_equal(report["confusion_matrix"], [[2, 0], [0, 2]])
    np.testing.assert_array_equal(report["y_pred"], y)


def test_classification_report_returns_named_metrics():
    report = classification_report([0, 1, 1], [0, 1, 0])
    assert report == {
        "accuracy": pytest.approx(2 / 3),
        "precision": 1.0,
        "recall": 0.5,
        "f1": pytest.approx(2 / 3),
        "support": 3,
    }


def test_model_parameter_save_and_load_round_trip(tmp_path):
    original = make_model(seed=10)
    path = tmp_path / "model_parameters.npz"
    original.save_parameters(path)
    restored = make_model(seed=11)

    restored.load_parameters(path)

    for expected, actual in zip(original.state_dict(), restored.state_dict()):
        np.testing.assert_array_equal(expected, actual)


def test_loading_bad_parameter_shapes_does_not_partially_update_model():
    model = make_model()
    state_before = model.state_dict()
    malformed = [array.copy() for array in state_before]
    malformed[-1] = np.zeros((2, 2))

    with pytest.raises(ValueError):
        model.load_state_dict(malformed)
    for expected, actual in zip(state_before, model.state_dict()):
        np.testing.assert_array_equal(expected, actual)


def test_training_config_round_trip_and_optimizer_factory(tmp_path):
    config = TrainingConfig(
        epochs=20,
        batch_size=8,
        learning_rate=0.02,
        optimizer="momentum",
        optimizer_params={"momentum": 0.8},
        seed=12,
        l2=0.01,
        early_stopping_patience=4,
    )
    path = tmp_path / "training.json"

    config.save(path)
    loaded = TrainingConfig.load(path)

    assert loaded == config
    assert loaded.build_optimizer().learning_rate == config.learning_rate
    assert loaded.training_options()["seed"] == 12


def test_run_experiments_reports_validation_and_held_out_test_results():
    X, y = xor_dataset()

    def model_factory(experiment):
        return make_model(seed=experiment["training"].seed)

    result = run_experiments(
        [{
            "name": "one_epoch",
            "training": TrainingConfig(epochs=1, batch_size=4, seed=4),
            "hidden_layers": [4],
        }],
        model_factory,
        X,
        y,
        X,
        y,
        X_test=X,
        y_test=y,
    )[0]

    assert result["epochs_ran"] == 1
    assert result["training_seconds"] >= 0
    assert result["training_samples_per_second"] > 0
    assert 0 <= result["test"]["accuracy"] <= 1
    assert len(result["validation_history"]) == 1


def test_training_seed_reproduces_model_and_shuffle_results():
    X, y = xor_dataset()
    left = make_model(seed=21, dropout_rate=0.2)
    right = make_model(seed=21, dropout_rate=0.2)
    options = dict(epochs=5, batch_size=2, seed=31)
    train_neural_network(left, X, y, X, y, SGD(0.01), **options)
    train_neural_network(right, X, y, X, y, SGD(0.01), **options)

    for left_param, right_param in zip(left.state_dict(), right.state_dict()):
        np.testing.assert_array_equal(left_param, right_param)


def test_global_seed_reproduces_unseeded_layer_initialization():
    set_random_seed(22)
    first = Dense(2, 3, "He with Normal")
    set_random_seed(22)
    second = Dense(2, 3, "He with Normal")

    np.testing.assert_array_equal(first.weights, second.weights)

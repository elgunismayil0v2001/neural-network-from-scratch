"""Run the Phase 4 experiment matrix and write portfolio artifacts."""

import json
from pathlib import Path

import numpy as np

from neural_network.activations import ReLU, Sigmoid
from neural_network.config import TrainingConfig
from neural_network.evaluation import evaluate_classifier
from neural_network.experiments import run_experiments
from neural_network.layers import Dense, Dropout
from neural_network.reproducibility import set_random_seed
from neural_network.sequential import Sequential
from neural_network.visualization import (
    plot_confusion_matrix,
    plot_decision_boundary,
    plot_loss_curves,
)


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def make_dataset(seed=2026, sample_count=400, label_noise=0.12):
    rng = np.random.default_rng(seed)
    X = rng.uniform(0.02, 0.98, size=(sample_count, 2))
    y = np.logical_xor(X[:, 0] > 0.5, X[:, 1] > 0.5).astype(float)
    indices = rng.permutation(sample_count)
    train_end = int(sample_count * 0.6)
    val_end = int(sample_count * 0.8)
    train_indices = indices[:train_end]
    val_indices = indices[train_end:val_end]
    test_indices = indices[val_end:]

    y_train = y[train_indices].copy()
    noisy_count = int(len(y_train) * label_noise)
    noisy_indices = rng.choice(len(y_train), size=noisy_count, replace=False)
    y_train[noisy_indices] = 1 - y_train[noisy_indices]

    return (
        X[train_indices], y_train.reshape(-1, 1),
        X[val_indices], y[val_indices].reshape(-1, 1),
        X[test_indices], y[test_indices].reshape(-1, 1),
    )


def build_model(experiment):
    training = experiment["training"]
    if isinstance(training, TrainingConfig):
        training = training.to_dict()
    seed = training.get("seed") or 1
    hidden_layers = experiment.get("hidden_layers", [8])
    dropout_rate = experiment.get("dropout_rate", 0.0)
    model = Sequential()
    input_size = 2
    for index, width in enumerate(hidden_layers):
        model.add(Dense(input_size, width, "He with Normal", seed=seed + index))
        model.add(ReLU())
        if dropout_rate:
            model.add(Dropout(dropout_rate, seed=seed + 100 + index))
        input_size = width
    model.add(Dense(input_size, 1, "Xavier with Normal", seed=seed + 1000))
    model.add(Sigmoid())
    return model


def configuration(**overrides):
    values = {
        "epochs": 120,
        "batch_size": 16,
        "learning_rate": 0.03,
        "optimizer": "adam",
        "seed": 17,
    }
    values.update(overrides)
    return TrainingConfig(**values)


def make_experiments():
    experiments = []

    def add(name, training=None, **model_options):
        experiments.append({
            "name": name,
            "training": training or configuration(),
            **model_options,
        })

    for width in (1, 4, 16):
        add(f"architecture_width_{width}", hidden_layers=[width])
    add("architecture_two_layer_8_4", hidden_layers=[8, 4])
    for optimizer in ("sgd", "momentum", "rmsprop", "adam"):
        add(
            f"optimizer_{optimizer}",
            configuration(optimizer=optimizer, learning_rate=0.01),
        )
    for learning_rate in (0.003, 0.03, 0.1):
        add(
            f"learning_rate_{learning_rate:g}",
            configuration(learning_rate=learning_rate),
        )
    for batch_size in (4, 16, 64):
        add(f"batch_size_{batch_size}", configuration(batch_size=batch_size))
    add("l2_disabled", configuration(l2=0.0))
    add("l2_enabled", configuration(l2=0.01))
    add("dropout_disabled", dropout_rate=0.0)
    add("dropout_25_percent", dropout_rate=0.25)
    add(
        "early_stopping",
        configuration(epochs=300, early_stopping_patience=18, min_delta=1e-4),
    )
    return experiments


def make_capacity_experiments():
    training = configuration(epochs=1500, batch_size=16, learning_rate=0.03)
    return [
        {"name": f"capacity_{label}", "training": training, "hidden_layers": [width]}
        for label, width in (("underfit", 1), ("reference", 8), ("high", 64))
    ]


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    set_random_seed(2026)
    RESULTS.mkdir(parents=True, exist_ok=True)
    X_train, y_train, X_val, y_val, X_test, y_test = make_dataset()
    experiments = make_experiments()
    results = run_experiments(
        experiments,
        build_model,
        X_train,
        y_train,
        X_val,
        y_val,
        X_test=X_test,
        y_test=y_test,
    )
    capacity_data = make_dataset(sample_count=100, label_noise=0.3)
    (
        X_capacity,
        y_capacity,
        X_capacity_val,
        y_capacity_val,
        X_capacity_test,
        y_capacity_test,
    ) = capacity_data
    results.extend(
        run_experiments(
            make_capacity_experiments(),
            build_model,
            X_capacity,
            y_capacity,
            X_capacity_val,
            y_capacity_val,
            X_test=X_capacity_test,
            y_test=y_capacity_test,
        )
    )
    (RESULTS / "experiment_results.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8"
    )

    main_results = [
        result for result in results if not result["name"].startswith("capacity_")
    ]
    comparison_fig, comparison_ax = plt.subplots(figsize=(10, 7))
    names = [result["name"].replace("_", " ") for result in main_results]
    accuracies = [result["test"]["accuracy"] for result in main_results]
    order = np.argsort(accuracies)
    comparison_ax.barh(
        [names[index] for index in order],
        [accuracies[index] for index in order],
        color="#3973ac",
    )
    comparison_ax.set(xlim=(0, 1), xlabel="Test accuracy", title="Experiment comparison")
    comparison_ax.grid(axis="x", alpha=0.25)
    comparison_fig.tight_layout()
    comparison_fig.savefig(RESULTS / "experiment_comparison.png", dpi=160)
    plt.close(comparison_fig)

    capacity_fig, capacity_axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    for axis, name, title in zip(
        capacity_axes,
        ("capacity_underfit", "capacity_reference", "capacity_high"),
        ("Small model", "Reference model", "High capacity model"),
    ):
        result = next(row for row in results if row["name"] == name)
        axis.plot(result["train_history"], label="Training")
        axis.plot(result["validation_history"], label="Validation")
        axis.set(title=title, xlabel="Epoch", ylabel="Loss")
        axis.legend()
    capacity_fig.suptitle("Underfitting and overfitting on noisy training labels")
    capacity_fig.tight_layout()
    capacity_fig.savefig(RESULTS / "capacity_comparison.png", dpi=160)
    plt.close(capacity_fig)

    baseline = next(result for result in results if result["name"] == "optimizer_adam")
    baseline_model = build_model({
        "training": baseline["training"],
        "hidden_layers": [8],
    })
    # Refit the reference run so the diagnostic figures are tied to its history.
    from neural_network.training import train_neural_network

    baseline_config = TrainingConfig(**baseline["training"])
    baseline_model, train_history, val_history = train_neural_network(
        baseline_model,
        X_train,
        y_train,
        X_val,
        y_val,
        baseline_config.build_optimizer(),
        **baseline_config.training_options(),
    )
    report = evaluate_classifier(baseline_model, X_test, y_test)
    plot_loss_curves(train_history, val_history)[0].savefig(
        RESULTS / "loss_curves.png", dpi=160
    )
    plot_confusion_matrix(report["y_true"], report["y_pred"])[0].savefig(
        RESULTS / "confusion_matrix.png", dpi=160
    )
    plot_decision_boundary(baseline_model, X_test, y_test)[0].savefig(
        RESULTS / "decision_boundary.png", dpi=160
    )
    print(f"Wrote {len(results)} experiment records and plots to {RESULTS}")


if __name__ == "__main__":
    main()

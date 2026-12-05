"""Compare small neural networks on a reproducible two-moons dataset."""

import argparse
import json
from pathlib import Path

import numpy as np

from neural_network.activations import ReLU, Sigmoid
from neural_network.config import TrainingConfig
from neural_network.data import make_two_moons
from neural_network.evaluation import evaluate_classifier
from neural_network.experiments import run_experiments
from neural_network.layers import Dense
from neural_network.sequential import Sequential
from neural_network.training import train_neural_network
from neural_network.visualization import (
    plot_confusion_matrix,
    plot_decision_boundary,
    plot_loss_curves,
)


ROOT = Path(__file__).resolve().parents[1]


def build_model(experiment):
    training = experiment["training"]
    if isinstance(training, TrainingConfig):
        training = training.to_dict()
    seed = training.get("seed") or 1
    hidden_layers = experiment.get("hidden_layers", [8, 8])

    model = Sequential()
    input_size = 2
    for index, width in enumerate(hidden_layers):
        model.add(Dense(input_size, width, "He with Normal", seed=seed + index))
        model.add(ReLU())
        input_size = width
    model.add(Dense(input_size, 1, "Xavier with Normal", seed=seed + 1000))
    model.add(Sigmoid())
    return model


def split_dataset(X, y, seed):
    indices = np.random.default_rng(seed).permutation(len(X))
    train_end = int(0.7 * len(X))
    validation_end = int(0.85 * len(X))
    train_indices = indices[:train_end]
    validation_indices = indices[train_end:validation_end]
    test_indices = indices[validation_end:]
    return (
        X[train_indices],
        y[train_indices],
        X[validation_indices],
        y[validation_indices],
        X[test_indices],
        y[test_indices],
    )


def run_experiment(
    *,
    sample_count=600,
    noise=0.18,
    epochs=300,
    output_dir=ROOT / "results",
    smoke=False,
):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    seed = 2026
    if smoke:
        sample_count = 120
        noise = 0.1
        epochs = 5
        architectures = ((4,),)
    else:
        architectures = ((4,), (8, 8), (16, 8))

    X, y = make_two_moons(sample_count, noise=noise, seed=seed)
    X_train, y_train, X_val, y_val, X_test, y_test = split_dataset(X, y, seed)
    experiments = []
    for index, widths in enumerate(architectures):
        config = TrainingConfig(
            epochs=epochs,
            batch_size=32,
            learning_rate=0.01,
            optimizer="adam",
            seed=seed + index,
            early_stopping_patience=None if smoke else 40,
            min_delta=1e-4,
        )
        experiments.append({
            "name": "two_moons_" + "_".join(map(str, widths)),
            "training": config,
            "hidden_layers": list(widths),
        })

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
    best_result = min(results, key=lambda result: result["best_validation_loss"])
    best_config = TrainingConfig(**best_result["training"])
    best_experiment = {
        "training": best_config,
        "hidden_layers": best_result["model"]["hidden_layers"],
    }
    best_model = build_model(best_experiment)
    best_model, train_history, validation_history = train_neural_network(
        best_model,
        X_train,
        y_train,
        X_val,
        y_val,
        best_config.build_optimizer(),
        **best_config.training_options(),
    )
    test_report = evaluate_classifier(best_model, X_test, y_test)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_model.save_parameters(output_dir / "two_moons_model.npz")
    summary = {
        "dataset": {
            "name": "two_moons",
            "sample_count": sample_count,
            "noise": noise,
            "seed": seed,
            "split": {"train": 0.7, "validation": 0.15, "test": 0.15},
        },
        "best_experiment": best_result["name"],
        "best_hidden_layers": best_experiment["hidden_layers"],
        "best_validation_loss": min(validation_history),
        "test_metrics": {
            key: value.tolist() if hasattr(value, "tolist") else value
            for key, value in test_report.items()
        },
        "architecture_comparison": results,
    }
    (output_dir / "two_moons_results.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    figures = (
        (
            plot_loss_curves(train_history, validation_history)[0],
            "two_moons_loss_curves.png",
        ),
        (
            plot_confusion_matrix(test_report["y_true"], test_report["y_pred"])[0],
            "two_moons_confusion_matrix.png",
        ),
        (
            plot_decision_boundary(best_model, X_test, y_test)[0],
            "two_moons_decision_boundary.png",
        ),
    )
    for figure, filename in figures:
        figure.savefig(output_dir / filename, dpi=160)
        plt.close(figure)

    print(
        f"Best model {best_result['name']}: "
        f"test accuracy={test_report['accuracy']:.3f}, "
        f"F1={test_report['f1']:.3f}; wrote results to {output_dir}"
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=600)
    parser.add_argument("--noise", type=float, default=0.18)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run a tiny single-model pass for CI checks.",
    )
    arguments = parser.parse_args()
    run_experiment(
        sample_count=arguments.samples,
        noise=arguments.noise,
        epochs=arguments.epochs,
        output_dir=arguments.output_dir,
        smoke=arguments.smoke,
    )


if __name__ == "__main__":
    main()

from time import perf_counter

from neural_network.config import TrainingConfig
from neural_network.evaluation import evaluate_classifier
from neural_network.training import train_neural_network


def run_experiments(
    experiments,
    model_factory,
    X_train,
    y_train,
    X_val,
    y_val,
    *,
    X_test=None,
    y_test=None,
):
    """Run named model/configuration combinations and collect comparable results.

    Each experiment is a mapping with ``name``, ``training`` (a
    :class:`TrainingConfig` or its dictionary form), and any model options
    consumed by ``model_factory``. Test data is evaluated after the experiment
    finishes and is never passed to the training loop.
    """
    if (X_test is None) != (y_test is None):
        raise ValueError("Provide both X_test and y_test, or neither.")

    results = []
    for experiment in experiments:
        name = experiment["name"]
        training_config = experiment.get("training", {})
        if isinstance(training_config, dict):
            training_config = TrainingConfig(**training_config)
        if not isinstance(training_config, TrainingConfig):
            raise TypeError("The 'training' value must be TrainingConfig or a dict.")

        model = model_factory(experiment)
        started_at = perf_counter()
        model, train_history, val_history = train_neural_network(
            model,
            X_train,
            y_train,
            X_val,
            y_val,
            training_config.build_optimizer(),
            **training_config.training_options(),
        )
        training_seconds = perf_counter() - started_at
        samples_seen = len(X_train) * len(train_history)
        result = {
            "name": name,
            "training": training_config.to_dict(),
            "model": {
                key: value
                for key, value in experiment.items()
                if key not in {"name", "training"}
            },
            "epochs_ran": len(train_history),
            "training_seconds": training_seconds,
            "training_samples_per_second": (
                samples_seen / training_seconds if training_seconds else None
            ),
            "train_history": train_history,
            "validation_history": val_history,
            "best_validation_loss": min(val_history),
            "final_train_loss": train_history[-1],
            "final_validation_loss": val_history[-1],
        }
        if X_test is not None:
            report = evaluate_classifier(model, X_test, y_test, l2=training_config.l2)
            result["test"] = {
                key: value.tolist() if hasattr(value, "tolist") else value
                for key, value in report.items()
            }
        results.append(result)
    return results

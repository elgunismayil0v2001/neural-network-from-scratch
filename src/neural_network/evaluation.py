import numpy as np

from neural_network.metrics import (
    accuracy,
    confusion_matrix,
    f1_score,
    precision,
    recall,
)
from neural_network.training import evaluate_neural_network


def evaluate_classifier(
    model,
    X_test,
    y_test,
    *,
    threshold: float = 0.5,
    loss_function=None,
    l2: float = 0.0,
):
    """Evaluate binary-classification loss and metrics on a held-out dataset.

    Labels may be shaped ``(n,)`` or ``(n, 1)``. The returned confusion matrix
    uses rows for true labels and columns for predicted labels.
    """
    X_test = np.asarray(X_test)
    y_test = np.asarray(y_test)
    if X_test.ndim != 2 or X_test.shape[0] == 0:
        raise ValueError("X_test must be a non-empty two-dimensional array.")
    if y_test.ndim not in (1, 2) or (y_test.ndim == 2 and y_test.shape[1] != 1):
        raise ValueError("y_test must be a vector or a single-column array.")
    y_true = y_test.reshape(-1)
    if y_true.size != X_test.shape[0]:
        raise ValueError("X_test and y_test must have the same sample count.")
    confusion_matrix(y_true, y_true)
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be finite and in the range [0, 1].")

    previous_training = getattr(model, "training", None)
    if hasattr(model, "eval"):
        model.eval()
    try:
        probabilities = np.asarray(model.forward(X_test))
        if probabilities.shape != (len(y_true), 1):
            raise ValueError("The model must return one probability per test sample.")
        predicted = (probabilities.reshape(-1) >= threshold).astype(int)
    finally:
        if previous_training is True and hasattr(model, "train"):
            model.train()
        elif previous_training is False and hasattr(model, "eval"):
            model.eval()

    loss = evaluate_neural_network(
        model, X_test, y_true.reshape(-1, 1), loss_function, l2=l2
    )
    return {
        "loss": loss,
        "accuracy": accuracy(y_true, predicted),
        "precision": precision(y_true, predicted),
        "recall": recall(y_true, predicted),
        "f1": f1_score(y_true, predicted),
        "confusion_matrix": confusion_matrix(y_true, predicted),
        "y_true": y_true,
        "y_pred": predicted,
        "probabilities": probabilities.reshape(-1),
    }

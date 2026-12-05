import numpy as np

from neural_network.data import create_batch
from neural_network.loss import BinaryCrossEntropy, LossFunction


def _validate_dataset(X, y, name):
    X = np.asarray(X)
    y = np.asarray(y)
    if X.ndim != 2:
        raise ValueError(f"{name} features must be a two-dimensional array.")
    if y.ndim != 2:
        raise ValueError(f"{name} labels must be a two-dimensional array.")
    if X.shape[0] == 0 or y.shape[0] == 0:
        raise ValueError(f"{name} dataset cannot be empty.")
    if X.shape[0] != y.shape[0]:
        raise ValueError(f"{name} features and labels must have the same sample count.")
    return X, y


def _set_evaluation_mode(model, enabled):
    """Set model mode temporarily and return a callback that restores it."""
    previous = getattr(model, "training", None)
    if enabled and hasattr(model, "eval"):
        model.eval()
    elif not enabled and hasattr(model, "train"):
        model.train()

    def restore():
        if previous is True and hasattr(model, "train"):
            model.train()
        elif previous is False and hasattr(model, "eval"):
            model.eval()

    return restore


def _regularization_loss(model, coefficient):
    if coefficient == 0:
        return 0.0
    if not hasattr(model, "l2_penalty"):
        raise TypeError("L2 regularization requires a model with l2_penalty().")
    return coefficient * model.l2_penalty()


def train_neural_network(
    model,
    X_train,
    y_train,
    X_val,
    y_val,
    optimizer,
    epochs=1000,
    batch_size=32,
    *,
    loss_function: LossFunction | None = None,
    seed: int | None = None,
    l2: float = 0.0,
    early_stopping_patience: int | None = None,
    min_delta: float = 0.0,
    restore_best_weights: bool = True,
    verbose: bool = False,
):
    """Train a model and return it with per-epoch train and validation losses.

    ``seed`` controls each epoch's shuffle order. Dense layers and dropout layers
    accept their own seeds for reproducible initialization and masks.
    """
    X_train, y_train = _validate_dataset(X_train, y_train, "Training")
    X_val, y_val = _validate_dataset(X_val, y_val, "Validation")
    if X_train.shape[1] != X_val.shape[1]:
        raise ValueError("Training and validation feature counts must match.")
    if not isinstance(epochs, int) or epochs <= 0:
        raise ValueError("epochs must be a positive integer.")
    if not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer.")
    if not np.isfinite(l2) or l2 < 0:
        raise ValueError("l2 must be finite and non-negative.")
    if early_stopping_patience is not None and (
        not isinstance(early_stopping_patience, int) or early_stopping_patience <= 0
    ):
        raise ValueError("early_stopping_patience must be a positive integer or None.")
    if not np.isfinite(min_delta) or min_delta < 0:
        raise ValueError("min_delta must be finite and non-negative.")

    if loss_function is None:
        loss_function = BinaryCrossEntropy()
    rng = np.random.default_rng(seed)
    train_history = []
    val_history = []
    best_validation_loss = float("inf")
    best_state = None
    epochs_without_improvement = 0

    for epoch in range(epochs):
        if hasattr(model, "train"):
            model.train()
        epoch_loss = 0.0
        number_of_samples = 0
        batch_seed = int(rng.integers(0, np.iinfo(np.int32).max))

        for X_batch, y_batch in create_batch(
            X_train, y_train, batch_size, seed=batch_seed
        ):
            predictions = model.forward(X_batch)
            loss = loss_function.forward(y_batch, predictions)
            regularization_loss = _regularization_loss(model, l2)
            gradient = loss_function.backward(y_batch, predictions)
            model.backward(gradient)

            if l2:
                if not hasattr(model, "add_l2_gradients"):
                    raise TypeError("L2 regularization requires add_l2_gradients().")
                model.add_l2_gradients(l2)
            params, grads = model.get_params_and_grads()
            optimizer.update(params, grads)

            batch_loss = loss + regularization_loss
            epoch_loss += batch_loss * len(X_batch)
            number_of_samples += len(X_batch)

        average_loss = epoch_loss / number_of_samples
        train_history.append(float(average_loss))
        val_loss = evaluate_neural_network(
            model, X_val, y_val, loss_function=loss_function, l2=l2
        )
        val_history.append(float(val_loss))

        if verbose and (epoch == 0 or (epoch + 1) % 100 == 0):
            print(
                f"Epoch {epoch + 1}/{epochs}, "
                f"train loss: {average_loss:.6f}, validation loss: {val_loss:.6f}"
            )

        if val_loss < best_validation_loss - min_delta:
            best_validation_loss = val_loss
            epochs_without_improvement = 0
            if early_stopping_patience is not None and restore_best_weights:
                if not hasattr(model, "state_dict"):
                    raise TypeError(
                        "Restoring best weights requires a model with state_dict()."
                    )
                best_state = model.state_dict()
        elif early_stopping_patience is not None:
            epochs_without_improvement += 1
            if epochs_without_improvement >= early_stopping_patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, train_history, val_history


def evaluate_neural_network(
    model,
    X_val,
    y_val,
    loss_function: LossFunction | None = None,
    *,
    l2: float = 0.0,
):
    """Evaluate loss without updating parameters or using dropout masks."""
    X_val, y_val = _validate_dataset(X_val, y_val, "Evaluation")
    if not np.isfinite(l2) or l2 < 0:
        raise ValueError("l2 must be finite and non-negative.")
    if loss_function is None:
        loss_function = BinaryCrossEntropy()

    restore_mode = _set_evaluation_mode(model, enabled=True)
    try:
        predictions = model.forward(X_val)
        loss = loss_function.forward(y_val, predictions)
        return float(loss + _regularization_loss(model, l2))
    finally:
        restore_mode()

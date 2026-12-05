import numpy as np

from neural_network.metrics import confusion_matrix


def _pyplot():
    try:
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise ImportError(
            "Visualization requires Matplotlib. Install it with "
            "`pip install neural-network[plots]`."
        ) from error
    return plt


def plot_confusion_matrix(y_true, y_pred, *, ax=None, show=False):
    """Plot a binary confusion matrix with true labels on rows."""
    plt = _pyplot()
    matrix = confusion_matrix(y_true, y_pred)
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.figure
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax)
    ax.set(
        xticks=(0, 1),
        yticks=(0, 1),
        xticklabels=("0", "1"),
        yticklabels=("0", "1"),
        xlabel="Predicted label",
        ylabel="True label",
        title="Confusion matrix",
    )
    midpoint = matrix.max() / 2 if matrix.size else 0
    for row in range(2):
        for column in range(2):
            ax.text(
                column,
                row,
                str(matrix[row, column]),
                ha="center",
                va="center",
                color="white" if matrix[row, column] > midpoint else "black",
            )
    fig.tight_layout()
    if show:
        plt.show()
    return fig, ax


def plot_decision_boundary(
    model, X, y, *, grid_resolution=200, ax=None, show=False
):
    """Plot probabilities and the 0.5 decision boundary for 2D features."""
    plt = _pyplot()
    X = np.asarray(X)
    y = np.asarray(y).reshape(-1)
    if X.ndim != 2 or X.shape[1] != 2:
        raise ValueError("Decision-boundary plots require exactly two features.")
    if X.shape[0] != y.size or X.shape[0] == 0:
        raise ValueError("X and y must contain the same non-zero sample count.")
    if not isinstance(grid_resolution, int) or grid_resolution < 2:
        raise ValueError("grid_resolution must be an integer of at least 2.")

    padding = np.maximum(np.ptp(X, axis=0) * 0.1, 0.1)
    x1 = np.linspace(X[:, 0].min() - padding[0], X[:, 0].max() + padding[0], grid_resolution)
    x2 = np.linspace(X[:, 1].min() - padding[1], X[:, 1].max() + padding[1], grid_resolution)
    xx, yy = np.meshgrid(x1, x2)

    previous_training = getattr(model, "training", None)
    if hasattr(model, "eval"):
        model.eval()
    try:
        probabilities = np.asarray(model.forward(np.c_[xx.ravel(), yy.ravel()]))
    finally:
        if previous_training is True and hasattr(model, "train"):
            model.train()
        elif previous_training is False and hasattr(model, "eval"):
            model.eval()
    if probabilities.size != xx.size:
        raise ValueError("The model must return one probability per grid point.")
    probabilities = probabilities.reshape(xx.shape)

    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.figure
    filled = ax.contourf(xx, yy, probabilities, levels=np.linspace(0, 1, 11), cmap="RdBu_r", alpha=0.65)
    if probabilities.min() <= 0.5 <= probabilities.max():
        ax.contour(xx, yy, probabilities, levels=[0.5], colors="black", linewidths=1.5)
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap="RdBu_r", edgecolors="black")
    ax.set(xlabel="Feature 1", ylabel="Feature 2", title="Decision boundary")
    fig.colorbar(filled, ax=ax, label="Predicted probability")
    fig.tight_layout()
    if show:
        plt.show()
    return fig, ax


def plot_loss_curves(train_history, val_history, *, ax=None, show=False):
    """Plot training and validation loss by epoch."""
    plt = _pyplot()
    train_history = np.asarray(train_history, dtype=float)
    val_history = np.asarray(val_history, dtype=float)
    if train_history.ndim != 1 or val_history.ndim != 1:
        raise ValueError("Loss histories must be one-dimensional.")
    if train_history.size == 0 or train_history.size != val_history.size:
        raise ValueError("Loss histories must be non-empty and have equal lengths.")
    if not np.isfinite(train_history).all() or not np.isfinite(val_history).all():
        raise ValueError("Loss histories must contain only finite values.")

    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.figure
    epochs = np.arange(1, train_history.size + 1)
    ax.plot(epochs, train_history, label="Training")
    ax.plot(epochs, val_history, label="Validation")
    ax.set(xlabel="Epoch", ylabel="Loss", title="Training and validation loss")
    ax.legend()
    fig.tight_layout()
    if show:
        plt.show()
    return fig, ax

import numpy as np
import pytest

from neural_network.activations import Sigmoid
from neural_network.layers import Dense
from neural_network.sequential import Sequential
from neural_network.visualization import (
    plot_confusion_matrix,
    plot_decision_boundary,
    plot_loss_curves,
)


matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
plt = pytest.importorskip("matplotlib.pyplot")


def make_model():
    model = Sequential()
    model.add(Dense(2, 1, "Xavier with Normal", seed=2))
    model.add(Sigmoid())
    return model


def test_plot_confusion_matrix_returns_figure_and_axes():
    figure, axes = plot_confusion_matrix([0, 0, 1, 1], [0, 1, 1, 1])
    assert axes.get_title() == "Confusion matrix"
    plt.close(figure)


def test_plot_decision_boundary_returns_figure_and_axes():
    X = np.array([[0.1, 0.2], [0.2, 0.9], [0.8, 0.1], [0.9, 0.8]])
    y = np.array([0, 1, 1, 0])
    figure, axes = plot_decision_boundary(
        make_model(), X, y, grid_resolution=20
    )
    assert axes.get_title() == "Decision boundary"
    plt.close(figure)


def test_plot_loss_curves_returns_figure_and_axes():
    figure, axes = plot_loss_curves([0.8, 0.5, 0.2], [0.9, 0.6, 0.3])
    assert len(axes.lines) == 2
    plt.close(figure)


def test_plot_loss_curves_rejects_mismatched_history_lengths():
    with pytest.raises(ValueError):
        plot_loss_curves([0.8, 0.5], [0.9])

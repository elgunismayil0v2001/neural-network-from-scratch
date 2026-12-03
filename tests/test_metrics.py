
import numpy as np
import pytest

from neural_network.metrics import (
    confusion_matrix,
    accuracy,
    precision,
    recall,
    f1_score,
)


# --------------------------------
# Confusion matrix
# --------------------------------

def test_confusion_matrix():
    y_true = np.array([1, 0, 1, 1, 0, 0, 1, 0])
    y_pred = np.array([1, 0, 0, 1, 1, 0, 1, 0])

    expected = np.array([
        [3, 1],
        [1, 3]
    ])

    np.testing.assert_array_equal(
        confusion_matrix(y_true, y_pred),
        expected
    )


# --------------------------------
# Accuracy
# --------------------------------

def test_accuracy():
    y_true = np.array([1, 0, 1, 1])
    y_pred = np.array([1, 0, 0, 1])

    assert accuracy(y_true, y_pred) == 0.75


# --------------------------------
# Precision
# --------------------------------

def test_precision():
    y_true = np.array([1, 0, 1, 1])
    y_pred = np.array([1, 1, 0, 1])

    assert precision(y_true, y_pred) == pytest.approx(2 / 3)


# --------------------------------
# Recall
# --------------------------------

def test_recall():
    y_true = np.array([1, 0, 1, 1])
    y_pred = np.array([1, 1, 0, 1])

    assert recall(y_true, y_pred) == pytest.approx(2 / 3)


# --------------------------------
# F1 score
# --------------------------------

def test_f1_score():
    y_true = np.array([1, 0, 1, 1])
    y_pred = np.array([1, 1, 0, 1])

    assert f1_score(y_true, y_pred) == pytest.approx(2 / 3)


# --------------------------------
# Edge cases
# --------------------------------

@pytest.mark.parametrize(
    "metric",
    [confusion_matrix, accuracy, precision, recall, f1_score]
)
def test_metrics_reject_empty_inputs(metric):
    with pytest.raises(ValueError):
        metric(np.array([]), np.array([]))


@pytest.mark.parametrize(
    "metric",
    [confusion_matrix, accuracy, precision, recall, f1_score]
)
def test_metrics_reject_different_shapes(metric):
    with pytest.raises(ValueError):
        metric(np.array([1, 0]), np.array([1]))


@pytest.mark.parametrize(
    "metric",
    [confusion_matrix, accuracy, precision, recall, f1_score]
)
def test_metrics_reject_invalid_labels(metric):
    with pytest.raises(ValueError):
        metric(np.array([0, 2]), np.array([0, 1]))


@pytest.mark.parametrize(
    "metric",
    [confusion_matrix, accuracy, precision, recall, f1_score]
)
def test_metrics_reject_two_dimensional_inputs(metric):
    with pytest.raises(ValueError):
        metric(
            np.array([[1], [0]]),
            np.array([[1], [0]])
        )


# --------------------------------
# Zero division cases
# --------------------------------

def test_precision_when_no_positive_predictions():
    y_true = np.array([1, 0, 1, 0])
    y_pred = np.array([0, 0, 0, 0])

    assert precision(y_true, y_pred) == 0.0


def test_recall_when_no_actual_positives():
    y_true = np.array([0, 0, 0])
    y_pred = np.array([0, 1, 0])

    assert recall(y_true, y_pred) == 0.0


def test_f1_when_precision_and_recall_are_zero():
    y_true = np.array([1, 0, 1, 0])
    y_pred = np.array([0, 0, 0, 0])

    assert f1_score(y_true, y_pred) == 0.0

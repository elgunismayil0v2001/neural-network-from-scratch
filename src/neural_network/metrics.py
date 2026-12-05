import numpy as np

def confusion_matrix(y_true, y_pred):
    """
    Compute the confusion matrix for binary classification.

    Parameters:
    y_true (numpy.ndarray): True labels (0 or 1).
    y_pred (numpy.ndarray): Predicted labels (0 or 1).

    Returns:
    numpy.ndarray: Confusion matrix as a 2x2 array.
    """
    y_true, y_pred = _validate_inputs(y_true, y_pred)
    
    tp = np.sum((y_true == 1) & (y_pred == 1))  # True Positives
    tn = np.sum((y_true == 0) & (y_pred == 0))  # True Negatives
    fp = np.sum((y_true == 0) & (y_pred == 1))  # False Positives
    fn = np.sum((y_true == 1) & (y_pred == 0))  # False Negatives
    
    return np.array([[tn, fp],
                     [fn, tp]])
    
    
def accuracy(y_true, y_pred):
    """
    Compute the accuracy for binary classification.

    Parameters:
    y_true (numpy.ndarray): True labels (0 or 1).
    y_pred (numpy.ndarray): Predicted labels (0 or 1).

    Returns:
    float: Accuracy score.
    """
    y_true, y_pred = _validate_inputs(y_true, y_pred)
    
    correct_predictions = np.sum(y_true == y_pred)
    total_predictions = len(y_true)
    
    return correct_predictions / total_predictions


def precision(y_true, y_pred):
    """
    Compute the precision for binary classification.

    Parameters:
    y_true (numpy.ndarray): True labels (0 or 1).
    y_pred (numpy.ndarray): Predicted labels (0 or 1).

    Returns:
    float: Precision score.
    """
    y_true, y_pred = _validate_inputs(y_true, y_pred)

    tp = np.sum((y_true == 1) & (y_pred == 1))  # True Positives
    fp = np.sum((y_true == 0) & (y_pred == 1))  # False Positives
    
    if tp + fp == 0:
        return 0.0  # Avoid division by zero
    
    return tp / (tp + fp)


def recall(y_true, y_pred):
    """
    Compute the recall for binary classification.

    Parameters:
    y_true (numpy.ndarray): True labels (0 or 1).
    y_pred (numpy.ndarray): Predicted labels (0 or 1).

    Returns:
    float: Recall score.
    """
    y_true, y_pred = _validate_inputs(y_true, y_pred)
    
    tp = np.sum((y_true == 1) & (y_pred == 1))  # True Positives
    fn = np.sum((y_true == 1) & (y_pred == 0))  # False Negatives
    
    if tp + fn == 0:
        return 0.0  # Avoid division by zero
    
    return tp / (tp + fn)


def f1_score(y_true, y_pred):
    """
    Compute the F1 score for binary classification.

    Parameters:
    y_true (numpy.ndarray): True labels (0 or 1).
    y_pred (numpy.ndarray): Predicted labels (0 or 1).

    Returns:
    float: F1 score.
    """
    y_true, y_pred = _validate_inputs(y_true, y_pred)
    
    prec = precision(y_true, y_pred)
    rec = recall(y_true, y_pred)
    
    if prec + rec == 0:
        return 0.0  # Avoid division by zero
    
    return 2 * (prec * rec) / (prec + rec)


def classification_report(y_true, y_pred):
    """Return the binary classification metrics in a named dictionary."""
    y_true, y_pred = _validate_inputs(y_true, y_pred)
    return {
        "accuracy": accuracy(y_true, y_pred),
        "precision": precision(y_true, y_pred),
        "recall": recall(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "support": int(y_true.size),
    }


def _validate_inputs(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if y_true.shape != y_pred.shape:
        raise ValueError("Shapes of y_true and y_pred must match.")

    if y_true.ndim != 1:
        raise ValueError("Inputs must be one-dimensional.")

    if y_true.size == 0:
        raise ValueError("Inputs cannot be empty.")

    if not np.isin(y_true, [0, 1]).all():
        raise ValueError("y_true must contain only 0 and 1.")

    if not np.isin(y_pred, [0, 1]).all():
        raise ValueError("y_pred must contain only 0 and 1.")

    return y_true, y_pred

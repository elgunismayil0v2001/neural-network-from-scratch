from abc import ABC, abstractmethod
import numpy as np

class LossFunction(ABC):
    @abstractmethod
    def forward(self, y_true, y_pred):
        pass

    @abstractmethod
    def backward(self, y_true, y_pred):
        pass


class MeanSquaredError(LossFunction):
    def forward(self, y_true, y_pred):
        """
        Compute the Mean Squared Error loss.

        Parameters:
        y_true (numpy.ndarray): True labels of shape (batch_size, output_size).
        y_pred (numpy.ndarray): Predicted labels of shape (batch_size, output_size).

        Returns:
        float: Mean Squared Error loss.
        """
        if y_true.shape != y_pred.shape:
            raise ValueError(f"Shapes of y_true {y_true.shape} and y_pred {y_pred.shape} must match.")
        return np.mean((y_true - y_pred) ** 2)

    def backward(self, y_true, y_pred):
        """
        Compute the gradient of the Mean Squared Error loss with respect to predictions.

        Parameters:
        y_true (numpy.ndarray): True labels of shape (batch_size, output_size).
        y_pred (numpy.ndarray): Predicted labels of shape (batch_size, output_size).

        Returns:
        numpy.ndarray: Gradient of the loss with respect to predictions.
        """
        if y_true.shape != y_pred.shape:
            raise ValueError(f"Shapes of y_true {y_true.shape} and y_pred {y_pred.shape} must match.")
        return (2 / y_true.size) * (y_pred - y_true)


class BinaryCrossEntropy(LossFunction):
    def forward(self, y_true, y_pred):
        """
        Compute the Binary Cross-Entropy loss.

        Parameters:
        y_true (numpy.ndarray): True labels of shape (batch_size, 1).
        y_pred (numpy.ndarray): Predicted probabilities of shape (batch_size, 1).

        Returns:
        float: Binary Cross-Entropy loss.
        """
        if y_true.shape != y_pred.shape:
            raise ValueError(f"Shapes of y_true {y_true.shape} and y_pred {y_pred.shape} must match.")
        epsilon = 1e-15
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))

    def backward(self, y_true, y_pred):
        """
        Compute the gradient of the Binary Cross-Entropy loss with respect to predictions.

        Parameters:
        y_true (numpy.ndarray): True labels of shape (batch_size, 1).
        y_pred (numpy.ndarray): Predicted probabilities of shape (batch_size, 1).

        Returns:
        numpy.ndarray: Gradient of the loss with respect to predictions.
        """
        if y_true.shape != y_pred.shape:
            raise ValueError(f"Shapes of y_true {y_true.shape} and y_pred {y_pred.shape} must match.")
        epsilon = 1e-15
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        return (
            -y_true / y_pred
            + (1 - y_true) / (1 - y_pred)
        ) / y_true.size
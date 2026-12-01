from abc import ABC, abstractmethod
from math import isfinite
import numpy as np

class Optimizer(ABC):
    @abstractmethod
    def update(self, params, grads):
        pass


class SGD(Optimizer):
    def __init__(self, learning_rate=0.01):
        if not isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("Learning rate must be a positive finite number.")
        self.learning_rate = learning_rate

    def update(self, params, grads):
        """
        Update parameters using Stochastic Gradient Descent.

        Parameters:
        params (list): List of parameters (weights and biases) to be updated.
        grads (list): List of gradients corresponding to the parameters.
        """

        if len(params) != len(grads):
            raise ValueError("The number of parameters and gradients must match.")
        for param, grad in zip(params, grads):
            param -= self.learning_rate * grad


class Momentum(Optimizer):
    def __init__(self, learning_rate=0.01, momentum=0.9):
        if not isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("Learning rate must be a positive finite number.")
        if not isfinite(momentum) or not (0 <= momentum < 1):
            raise ValueError("Momentum must be a finite number in the range [0, 1).")
        self.learning_rate = learning_rate
        self.momentum = momentum
        self.velocity = None

    def update(self, params, grads):
        """
        Update parameters using Momentum optimization.

        Parameters:
        params (list): List of parameters (weights and biases) to be updated.
        grads (list): List of gradients corresponding to the parameters.
        """

        if len(params) != len(grads):
            raise ValueError("The number of parameters and gradients must match.")

        if self.velocity is None:
            self.velocity = [np.zeros_like(param) for param in params]

        for i in range(len(params)):
            self.velocity[i] = self.momentum * self.velocity[i] - self.learning_rate * grads[i]
            params[i] += self.velocity[i]



class RMSProp(Optimizer):
    def __init__(self, learning_rate=0.001, beta=0.9, epsilon=1e-8):
        if not isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("Learning rate must be a positive finite number.")
        if not isfinite(beta) or not (0 <= beta < 1):
            raise ValueError("Beta must be a finite number in the range [0, 1).")
        if not isfinite(epsilon) or epsilon <= 0:
            raise ValueError("Epsilon must be a positive finite number.")

        self.learning_rate = learning_rate
        self.beta = beta
        self.epsilon = epsilon
        self.squared_gradients = None

    def update(self, params, grads):
        """
        Update parameters using RMSProp optimization.

        Parameters:
        params (list): List of parameters (weights and biases) to be updated.
        grads (list): List of gradients corresponding to the parameters.
        """

        if len(params) != len(grads):
            raise ValueError("The number of parameters and gradients must match.")

        if self.squared_gradients is None:
            self.squared_gradients = [np.zeros_like(param) for param in params]

        for i in range(len(params)):
            self.squared_gradients[i] = self.beta * self.squared_gradients[i] + (1 - self.beta) * (grads[i] ** 2)
            params[i] -= self.learning_rate * grads[i] / (np.sqrt(self.squared_gradients[i]) + self.epsilon)


class Adam(Optimizer):
    def __init__(self, learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8):
        if not isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("Learning rate must be a positive finite number.")
        if not isfinite(beta1) or not (0 <= beta1 < 1):
            raise ValueError("Beta1 must be a finite number in the range [0, 1).")
        if not isfinite(beta2) or not (0 <= beta2 < 1):
            raise ValueError("Beta2 must be a finite number in the range [0, 1).")
        if not isfinite(epsilon) or epsilon <= 0:
            raise ValueError("Epsilon must be a positive finite number.")

        self.learning_rate = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.m = None
        self.v = None
        self.t = 0

    def update(self, params, grads):
        """
        Update parameters using Adam optimization.

        Parameters:
        params (list): List of parameters (weights and biases) to be updated.
        grads (list): List of gradients corresponding to the parameters.
        """

        if len(params) != len(grads):
            raise ValueError("The number of parameters and gradients must match.")

        if self.m is None:
            self.m = [np.zeros_like(param) for param in params]
            self.v = [np.zeros_like(param) for param in params]

        self.t += 1

        for i in range(len(params)):
            self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * grads[i]
            self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * (grads[i] ** 2)

            m_hat = self.m[i] / (1 - self.beta1 ** self.t)
            v_hat = self.v[i] / (1 - self.beta2 ** self.t)

            params[i] -= self.learning_rate * m_hat / (np.sqrt(v_hat) + self.epsilon)

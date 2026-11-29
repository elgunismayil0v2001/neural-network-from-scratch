from abc import ABC, abstractmethod
import numpy as np

class ActivationFunction(ABC):
    @abstractmethod
    def forward(self, x):
        pass

    @abstractmethod
    def backward(self, x):
        pass


class ReLU(ActivationFunction):
    def forward(self, x):
        self.mask = (x > 0).astype(float)
        return np.maximum(0, x)

    def backward(self, dA):
        return dA * self.mask

class Sigmoid(ActivationFunction):
    def forward(self, x):
        self.output = 1 / (1 + np.exp(-x))
        return self.output

    def backward(self, dA):
        return dA * self.output * (1 - self.output)

class Tanh(ActivationFunction):
    def forward(self, x):
        self.output = np.tanh(x)
        return self.output

    def backward(self, dA):
        return dA * (1 - self.output ** 2)

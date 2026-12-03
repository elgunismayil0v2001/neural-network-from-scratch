import numpy as np
from neural_network.layers import Dense


class Sequential:
    def __init__(self):
        self.layers = []

    def add(self, layer):
        """Add a layer to the Sequential model. """
        self.layers.append(layer)

    def forward(self, X):
        for layer in self.layers:
            X = layer.forward(X)
        return X

    def backward(self, dZ):
        for layer in reversed(self.layers):
            dZ = layer.backward(dZ)
        return dZ
    
    def get_params_and_grads(self):
        params = []
        grads = []
        for layer in self.layers:
            if isinstance(layer, Dense):
                params.append(layer.weights)
                params.append(layer.biases)
                grads.append(layer.dW)
                grads.append(layer.db)
        return params, grads
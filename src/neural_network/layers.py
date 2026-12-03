import re

import numpy as np
class Dense:
    def __init__(self,input_size : int, output_size : int, initialize_weights = "Random", seed : int = None):
        """
        Initialize a Dense layer with random weights and biases.

        Parameters:
        input_size (int): Number of input features.
        output_size (int): Number of output features.
        initialize_weights (str): Method to initialize weights. Options are "Random", "Xavier with Uniform", "Xavier with Normal", "He with Uniform", "He with Normal".
        seed (int): Seed for the random number generator.
        """
        self.input_size = input_size
        self.output_size = output_size
        rng = np.random.default_rng(seed)
        self.weights = self.initialize_weights(input_size, output_size, initialize_weights, rng)
        self.biases = np.zeros((1, output_size))
        
        if input_size <= 0 or output_size <= 0:
            raise ValueError("Input and output sizes must be positive integers.")
        
        
    def forward(self, X : np.ndarray) -> np.ndarray:
        """
        Perform the forward pass of the Dense layer.

        Parameters:
        X (numpy.ndarray): Input data of shape (batch_size, input_size).

        Returns:
        numpy.ndarray: Output data of shape (batch_size, output_size).
        """
        
        if X.ndim != 2 or X.shape[1] != self.input_size:
            raise ValueError(f"Input data must be of shape (batch_size, {self.input_size}).")
        self.input = X
        return X @ self.weights + self.biases
    
    
    def backward(self, dZ : np.ndarray) -> np.ndarray:
        """
        Perform the backward pass of the Dense layer.

        Parameters:
        dZ (numpy.ndarray): Gradient of the loss with respect to the output of this layer.

        Returns:
        numpy.ndarray: Gradient of the loss with respect to the input of this layer.
        """
        
        if dZ.ndim != 2 or dZ.shape[1] != self.output_size:
            raise ValueError(f"dZ must be of shape (batch_size, {self.output_size}).")
        
        self.dW = self.input.T @ dZ
        self.db = np.sum(dZ, axis=0, keepdims=True)
        return dZ @ self.weights.T
    
    
    def initialize_weights(self, input_size : int, output_size : int, initialize_weights : str, rng : np.random.Generator):
        """
        Initialize the weights and biases of the Dense layer.

        Parameters:
        input_size (int): Number of input features.
        output_size (int): Number of output features.
        initialize_weights (str): Method to initialize weights. Options are "Random", "Xavier with Uniform", "Xavier with Normal", "He with Uniform", "He with Normal".
        rng (numpy.random.Generator): Random number generator.
            """
        
        if initialize_weights == "Random":
            return rng.standard_normal((self.input_size, self.output_size)) * 0.01
        elif initialize_weights == "Xavier with Uniform":
            limit = np.sqrt(6 / (self.input_size + self.output_size))
            return rng.uniform(-limit, limit, (self.input_size, self.output_size))
        elif initialize_weights == "Xavier with Normal":
            stddev = np.sqrt(2 / (self.input_size + self.output_size))
            return rng.normal(0, stddev, (self.input_size, self.output_size))
        elif initialize_weights == "He with Uniform":
            limit = np.sqrt(6 / self.input_size)
            return rng.uniform(-limit, limit, (self.input_size, self.output_size))
        elif initialize_weights == "He with Normal":
            stddev = np.sqrt(2 / self.input_size)
            return rng.normal(0, stddev, (self.input_size, self.output_size))
        else:
            raise ValueError("Invalid weight initialization method. Choose from 'Random', 'Xavier with Uniform', 'Xavier with Normal', 'He with Uniform', or 'He with Normal'.")
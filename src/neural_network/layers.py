import numpy as np


class Dense:
    """A fully connected layer with configurable weight initialization."""

    def __init__(
        self,
        input_size: int,
        output_size: int,
        initialize_weights: str = "Random",
        seed: int | None = None,
    ):
        if not isinstance(input_size, int) or input_size <= 0:
            raise ValueError("input_size must be a positive integer.")
        if not isinstance(output_size, int) or output_size <= 0:
            raise ValueError("output_size must be a positive integer.")

        self.input_size = input_size
        self.output_size = output_size
        init_seed = seed if seed is not None else np.random.randint(0, 2**32)
        rng = np.random.default_rng(init_seed)
        self.weights = self.initialize_weights(
            input_size, output_size, initialize_weights, rng
        )
        self.biases = np.zeros((1, output_size))
        self.dW = np.zeros_like(self.weights)
        self.db = np.zeros_like(self.biases)

    def forward(self, X: np.ndarray) -> np.ndarray:
        """Compute ``X @ weights + biases`` for a 2D batch."""
        X = np.asarray(X)
        if X.ndim != 2 or X.shape[1] != self.input_size:
            raise ValueError(
                f"Input data must be of shape (batch_size, {self.input_size})."
            )
        self.input = X
        return X @ self.weights + self.biases

    def backward(self, dZ: np.ndarray) -> np.ndarray:
        """Store parameter gradients and return the input gradient."""
        dZ = np.asarray(dZ)
        if dZ.ndim != 2 or dZ.shape[1] != self.output_size:
            raise ValueError(f"dZ must be of shape (batch_size, {self.output_size}).")
        if not hasattr(self, "input") or self.input.shape[0] != dZ.shape[0]:
            raise ValueError("Run forward before backward with a matching batch.")

        self.dW = self.input.T @ dZ
        self.db = np.sum(dZ, axis=0, keepdims=True)
        return dZ @ self.weights.T

    def initialize_weights(
        self,
        input_size: int,
        output_size: int,
        initialize_weights: str,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Initialize weights using Random, Xavier, or He scaling."""
        shape = (input_size, output_size)
        if initialize_weights == "Random":
            return rng.standard_normal(shape) * 0.01
        if initialize_weights == "Xavier with Uniform":
            limit = np.sqrt(6 / (input_size + output_size))
            return rng.uniform(-limit, limit, shape)
        if initialize_weights == "Xavier with Normal":
            stddev = np.sqrt(2 / (input_size + output_size))
            return rng.normal(0, stddev, shape)
        if initialize_weights == "He with Uniform":
            limit = np.sqrt(6 / input_size)
            return rng.uniform(-limit, limit, shape)
        if initialize_weights == "He with Normal":
            stddev = np.sqrt(2 / input_size)
            return rng.normal(0, stddev, shape)
        raise ValueError(
            "Invalid weight initialization method. Choose from 'Random', "
            "'Xavier with Uniform', 'Xavier with Normal', 'He with Uniform', "
            "or 'He with Normal'."
        )


class Dropout:
    """Inverted dropout, active during training and an identity during eval."""

    def __init__(self, rate: float = 0.5, seed: int | None = None):
        if not np.isfinite(rate) or not 0 <= rate < 1:
            raise ValueError("Dropout rate must be finite and in the range [0, 1).")
        self.rate = float(rate)
        init_seed = seed if seed is not None else np.random.randint(0, 2**32)
        self.rng = np.random.default_rng(init_seed)
        self.training = True
        self.mask = None

    def train(self):
        self.training = True
        return self

    def eval(self):
        self.training = False
        self.mask = None
        return self

    def forward(self, X: np.ndarray) -> np.ndarray:
        if not self.training or self.rate == 0:
            self.mask = None
            return X
        self.mask = self.rng.random(X.shape) >= self.rate
        return X * self.mask / (1 - self.rate)

    def backward(self, dA: np.ndarray) -> np.ndarray:
        if not self.training or self.rate == 0:
            return dA
        if self.mask is None:
            raise ValueError("Run forward before backward.")
        return dA * self.mask / (1 - self.rate)

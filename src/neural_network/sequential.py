from pathlib import Path

import numpy as np

from neural_network.layers import Dense


class Sequential:
    """A simple ordered stack of layers."""

    def __init__(self):
        self.layers = []
        self.training = True

    def add(self, layer):
        """Append a layer to the model."""
        self.layers.append(layer)
        if hasattr(layer, "train") and hasattr(layer, "eval"):
            layer.train() if self.training else layer.eval()

    def forward(self, X):
        for layer in self.layers:
            X = layer.forward(X)
        return X

    def backward(self, dZ):
        for layer in reversed(self.layers):
            dZ = layer.backward(dZ)
        return dZ

    def train(self):
        """Enable training behavior, such as dropout, for all layers."""
        self.training = True
        for layer in self.layers:
            if hasattr(layer, "train"):
                layer.train()
        return self

    def eval(self):
        """Disable training-only behavior, such as dropout, for all layers."""
        self.training = False
        for layer in self.layers:
            if hasattr(layer, "eval"):
                layer.eval()
        return self

    def get_params_and_grads(self):
        params = []
        grads = []
        for layer in self.layers:
            if isinstance(layer, Dense):
                params.extend((layer.weights, layer.biases))
                grads.extend((layer.dW, layer.db))
        return params, grads

    def l2_penalty(self):
        """Return half the squared L2 norm of all dense weights."""
        return 0.5 * sum(
            float(np.sum(layer.weights**2))
            for layer in self.layers
            if isinstance(layer, Dense)
        )

    def add_l2_gradients(self, coefficient: float):
        """Add the derivative of ``coefficient * l2_penalty`` to dW."""
        for layer in self.layers:
            if isinstance(layer, Dense):
                layer.dW += coefficient * layer.weights

    def state_dict(self):
        """Return copies of all trainable parameters in layer order."""
        params, _ = self.get_params_and_grads()
        return [param.copy() for param in params]

    def load_state_dict(self, state):
        """Load parameter arrays after validating count and shapes."""
        params, _ = self.get_params_and_grads()
        arrays = [np.asarray(value) for value in state]
        if len(arrays) != len(params):
            raise ValueError(
                f"Expected {len(params)} parameter arrays, received {len(arrays)}."
            )
        for index, (param, value) in enumerate(zip(params, arrays)):
            if value.shape != param.shape:
                raise ValueError(
                    f"Parameter {index} has shape {value.shape}; expected {param.shape}."
                )
        for param, value in zip(params, arrays):
            np.copyto(param, value, casting="same_kind")
        for layer in self.layers:
            if isinstance(layer, Dense):
                layer.dW.fill(0)
                layer.db.fill(0)

    def save_parameters(self, path):
        """Save only the model's parameter arrays to a compressed NPZ file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        params, _ = self.get_params_and_grads()
        with path.open("wb") as output:
            np.savez_compressed(
                output,
                **{f"parameter_{index}": value for index, value in enumerate(params)},
            )

    def load_parameters(self, path):
        """Load parameters saved by :meth:`save_parameters`."""
        with np.load(path, allow_pickle=False) as archive:
            keys = sorted(
                archive.files,
                key=lambda key: int(key.removeprefix("parameter_")),
            )
            if keys != [f"parameter_{index}" for index in range(len(keys))]:
                raise ValueError("Parameter file has unexpected array names.")
            self.load_state_dict([archive[key] for key in keys])

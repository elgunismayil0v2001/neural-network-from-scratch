import json
from dataclasses import asdict, dataclass, field
from math import isfinite
from pathlib import Path

from neural_network.optimizers import Adam, Momentum, RMSProp, SGD


@dataclass
class TrainingConfig:
    """Serializable options for a training run."""

    epochs: int = 1000
    batch_size: int = 32
    learning_rate: float = 0.001
    optimizer: str = "adam"
    optimizer_params: dict = field(default_factory=dict)
    seed: int | None = None
    l2: float = 0.0
    early_stopping_patience: int | None = None
    min_delta: float = 0.0
    restore_best_weights: bool = True

    def __post_init__(self):
        if not isinstance(self.epochs, int) or self.epochs <= 0:
            raise ValueError("epochs must be positive.")
        if not isinstance(self.batch_size, int) or self.batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        if not isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive.")
        if not isinstance(self.optimizer, str) or self.optimizer.lower() not in {
            "sgd", "momentum", "rmsprop", "adam"
        }:
            raise ValueError("optimizer must be sgd, momentum, rmsprop, or adam.")
        if not isfinite(self.l2) or self.l2 < 0:
            raise ValueError("l2 must be finite and non-negative.")
        if self.early_stopping_patience is not None and (
            not isinstance(self.early_stopping_patience, int)
            or self.early_stopping_patience <= 0
        ):
            raise ValueError("early_stopping_patience must be positive or None.")
        if not isfinite(self.min_delta) or self.min_delta < 0:
            raise ValueError("min_delta must be finite and non-negative.")
        if not isinstance(self.optimizer_params, dict):
            raise ValueError("optimizer_params must be a dictionary.")
        if "learning_rate" in self.optimizer_params:
            raise ValueError("Set learning_rate on TrainingConfig, not optimizer_params.")

    def build_optimizer(self):
        optimizer_types = {
            "sgd": SGD,
            "momentum": Momentum,
            "rmsprop": RMSProp,
            "adam": Adam,
        }
        options = {"learning_rate": self.learning_rate, **self.optimizer_params}
        return optimizer_types[self.optimizer.lower()](**options)

    def training_options(self):
        """Return keyword arguments accepted by ``train_neural_network``."""
        return {
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "seed": self.seed,
            "l2": self.l2,
            "early_stopping_patience": self.early_stopping_patience,
            "min_delta": self.min_delta,
            "restore_best_weights": self.restore_best_weights,
        }

    def to_dict(self):
        return asdict(self)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))

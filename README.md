# Neural Network From Scratch

A small binary-classification framework built with NumPy. It includes dense and
dropout layers, activation and loss functions, four optimizers, mini-batch
training, validation, early stopping, parameter persistence, evaluation
metrics, visualizations, and reproducible experiment helpers.

## Install

Python 3.10 or newer is required.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,plots]"
```

The plotting functions load Matplotlib only when called. Install the `plots`
extra to use them. Run the tests with:

```bash
pytest
```

## A small model

```python
import numpy as np

from neural_network import Dense, ReLU, Sequential, Sigmoid
from neural_network import TrainingConfig, train_neural_network

model = Sequential()
model.add(Dense(2, 8, "He with Normal", seed=10))
model.add(ReLU())
model.add(Dense(8, 1, "Xavier with Normal", seed=11))
model.add(Sigmoid())

X_train = np.array([[0.1, 0.2], [0.8, 0.9], [0.2, 0.1], [0.9, 0.8]])
y_train = np.array([[0.0], [1.0], [0.0], [1.0]])
config = TrainingConfig(epochs=200, batch_size=2, learning_rate=0.01, seed=12)

model, train_loss, validation_loss = train_neural_network(
    model,
    X_train,
    y_train,
    X_train,
    y_train,
    config.build_optimizer(),
    **config.training_options(),
)
```

`Sequential` runs layers in insertion order. `Dense` supports Random, Xavier,
and He initialization. Seed each initialized layer and pass a seed to training
to reproduce initialization and batch ordering. `Dropout(rate, seed=...)` can
be placed between hidden layers; it is active in training mode and becomes an
identity during evaluation.

`make_two_moons(n_samples, noise, seed)` creates a reproducible, noisy,
two-feature binary dataset without requiring scikit-learn.

## Architecture and mathematics

For a batch matrix $A$, a dense layer computes

\[
Z = AW + b,
\]

where $W \in \mathbb{R}^{d_{in} \times d_{out}}$ and the bias $b$ is
broadcast across samples. ReLU applies \(\max(0, Z)\) elementwise. The sigmoid
output layer maps each logit to a probability:

\[
\sigma(z) = \frac{1}{1 + e^{-z}}.
\]

For binary labels $y_i \in \{0,1\}$, binary cross entropy averages the
negative log likelihood over all output elements:

\[
L = -\frac{1}{N}\sum_{i=1}^{N}
\left[y_i \log(p_i) + (1-y_i)\log(1-p_i)\right].
\]

Backpropagation applies the chain rule from the loss through each activation
and dense layer. A dense layer accumulates \(dW = A^T dZ\) and
\(db = \sum_i dZ_i\); the loss derivative is averaged over the batch.

The optimizers update those gradients as follows:

- SGD subtracts the learning rate times the current gradient.
- Momentum accumulates a moving velocity of past updates.
- RMSProp scales each update by an exponential average of squared gradients.
- Adam combines first and second gradient moments with bias correction.

L2 regularization adds \(\frac{\lambda}{2}\sum W^2\) to the loss and
\(\lambda W\) to each weight gradient. Biases are not regularized. Dropout
uses an inverted Bernoulli mask during training, scaling retained activations
by \(1/(1-p)\) so evaluation needs no rescaling.

## Evaluation

`evaluate_neural_network` reports loss for a dataset. For a held-out test set,
`evaluate_classifier` returns loss, accuracy, precision, recall, F1, the
confusion matrix, labels, and probabilities:

```python
from neural_network import evaluate_classifier

test_report = evaluate_classifier(model, X_test, y_test)
print(test_report["accuracy"], test_report["f1"])
```

The confusion matrix is arranged with true labels as rows and predicted labels
as columns. `classification_report(y_true, y_pred)` returns the four summary
metrics and sample count without running a model.

Plot helpers return `(figure, axes)` and do not display windows unless
`show=True`:

```python
from neural_network.visualization import (
    plot_confusion_matrix,
    plot_decision_boundary,
    plot_loss_curves,
)

plot_confusion_matrix(test_report["y_true"], test_report["y_pred"])
plot_decision_boundary(model, X_test, y_test)  # requires two input features
plot_loss_curves(train_loss, validation_loss)
```

## Training controls and saved models

`TrainingConfig` stores epochs, batch size, optimizer settings, seed, L2
coefficient, and early-stopping options. It can be saved to and loaded from
JSON; see [examples/training_config.json](examples/training_config.json).
Early stopping monitors validation loss and can restore the best parameters.
The training function returns histories only for epochs that actually ran.

Save parameters after building the matching architecture, then load them into
another model with the same layer sizes:

```python
model.save_parameters("artifacts/model.npz")
model.load_parameters("artifacts/model.npz")
```

Parameter files use NumPy's compressed NPZ format and are loaded with pickle
disabled. They store weights and biases, not architecture, optimizer state, or
training history.

## Experiments and results

Run the reproducible XOR experiment matrix after installing the plotting extra:

```bash
python examples/run_experiments.py
```

The script compares hidden-layer widths and depth, optimizers, learning rates,
batch sizes, L2, dropout, and early stopping. It also compares underfit, reference,
and high-capacity models on a small training set with deliberately noisy
training labels. The noisy-label run makes overfitting visible as training
loss falls while validation loss rises. The held-out test split is only used
for final reports.

The committed run is recorded in
[results/experiment_results.json](results/experiment_results.json). Its plots
are available here:

![Training and validation loss](results/loss_curves.png)

![Held-out confusion matrix](results/confusion_matrix.png)

![Two-feature decision boundary](results/decision_boundary.png)

![Experiment comparisons](results/experiment_comparison.png)

![Underfitting and overfitting comparison](results/capacity_comparison.png)

Each experiment record also includes elapsed training time and approximate
training samples per second. Those throughput values depend on the machine,
Python build, and NumPy backend; they are examples for comparison on one setup,
not portable performance claims.

Experiment values depend on the saved seeds and the NumPy/BLAS environment;
use the script to regenerate the JSON and plots after code changes.

### Two-moons benchmark

Run a second benchmark on the nonlinear two-moons dataset:

```bash
python examples/run_two_moons_experiment.py
```

It compares three hidden-layer layouts, selects the best validation loss, and
writes test metrics, model parameters, and diagnostic plots. The saved run
achieved 98.9% test accuracy with noise 0.18 and seed 2026. Use `--smoke` to
run the same code path with a tiny dataset and one short training run.

GitHub Actions runs the test suite on Python 3.10 through 3.13 and smoke-tests
the two-moons example on each version in
[.github/workflows/ci.yml](.github/workflows/ci.yml).

The current two-moons run is saved in
[results/two_moons_results.json](results/two_moons_results.json), with model
parameters in `results/two_moons_model.npz`:

![Two-moons training and validation loss](results/two_moons_loss_curves.png)

![Two-moons confusion matrix](results/two_moons_confusion_matrix.png)

![Two-moons decision boundary](results/two_moons_decision_boundary.png)

## Project layout

```text
src/neural_network/   NumPy layers, losses, optimizers, training, evaluation
tests/                Unit, integration, visualization, and end-to-end tests
examples/             Runnable experiment matrices and config example
results/              Saved JSON results, model parameters, and portfolio plots
.github/workflows/    Test and example smoke-test CI
```

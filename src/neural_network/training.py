
from neural_network.data import create_batch
from neural_network.loss import BinaryCrossEntropy, LossFunction


def train_neural_network(
    model,
    X_train,
    y_train,
    X_val,
    y_val,
    optimizer,
    epochs=1000,
    batch_size=32
):
    train_history = []
    val_history = []
    loss_function = BinaryCrossEntropy()

    for epoch in range(epochs):
        epoch_loss = 0.0
        number_of_samples = 0

        batches = create_batch(X_train, y_train, batch_size)

        for X_batch, y_batch in batches:

            # 1. Forward propagation
            predictions = model.forward(X_batch)

            # 2. Calculate loss
            loss = loss_function.forward(y_batch, predictions)

            # 3. Calculate loss gradient
            gradient = loss_function.backward(y_batch, predictions)

            # 4. Backpropagation
            model.backward(gradient)

            # 5. Collect parameters and gradients
            params, grads = model.get_params_and_grads()

            # 6. Update parameters
            optimizer.update(params, grads)

            epoch_loss += loss * len(X_batch)
            number_of_samples += len(X_batch)

        average_loss = epoch_loss / number_of_samples
        train_history.append(average_loss)
        val_loss = evaluate_neural_network(model, X_val, y_val, loss_function)
        val_history.append(val_loss)

        if epoch % 100 == 0:
            print(f"Epoch {epoch}, Loss: {average_loss:.6f}")

    return model, train_history, val_history



def evaluate_neural_network(model, X_val, y_val, loss_function: LossFunction = None):
    if loss_function is None:
        loss_function = BinaryCrossEntropy()

    # 1. Forward propagation
    predictions = model.forward(X_val)

    # 2. Calculate loss
    loss = loss_function.forward(y_val, predictions)

    return loss





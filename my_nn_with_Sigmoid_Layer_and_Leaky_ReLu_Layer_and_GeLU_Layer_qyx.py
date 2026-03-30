import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

def load_mnist_from_csv(train_csv_path, test_csv_path, val_split=0.1):
    train_data = pd.read_csv(train_csv_path)

    test_data = pd.read_csv(test_csv_path)

    y_train_full = train_data.iloc[:, 0].to_numpy(np.int64)
    X_train_full = train_data.iloc[:, 1:].to_numpy(np.float32) / 255.0

    y_test = test_data.iloc[:, 0].to_numpy(np.int64)
    X_test = test_data.iloc[:, 1:].to_numpy(np.float32) / 255.0

    n_val = int(len(X_train_full) * val_split)

    np.random.seed(42)
    val_indices = np.random.choice(len(X_train_full), n_val, replace=False)

    train_mask = np.ones(len(X_train_full), dtype=bool)
    train_mask[val_indices] = False

    X_val = X_train_full[val_indices]
    y_val = y_train_full[val_indices]

    X_train = X_train_full[train_mask]
    y_train = y_train_full[train_mask]

    print(f"Training data shape: {X_train.shape}")
    print(f"Training labels shape: {y_train.shape}")
    print(f"Validation data shape: {X_val.shape}")
    print(f"Validation labels shape: {y_val.shape}")
    print(f"Test data shape: {X_test.shape}")
    print(f"Test labels shape: {y_test.shape}")

    return X_train, y_train, X_val, y_val, X_test, y_test


class Layer:
    def __init__(self):
        pass

    def forward(self, input):
        return input

    def backward(self, grad_output):
        return grad_output


class Sigmoid(Layer):
    def forward(self, input):
        self.input = input
        return 1 / (1 + np.exp(-input))

    def backward(self, grad_output):
        sig = 1 / (1 + np.exp(-self.input))
        return grad_output * sig * (1 - sig)


class LeakyReLU(Layer):
    def __init__(self, alpha=0.01):
        self.alpha = alpha

    def forward(self, input):
        self.input = input
        return np.where(input > 0, input, self.alpha * input)

    def backward(self, grad_output):
        grad = np.where(self.input > 0, 1.0, self.alpha)
        return grad_output * grad


class GeLU(Layer):
    def forward(self, input):
        self.input = input
        sqrt_2_over_pi = np.sqrt(2 / np.pi)
        return 0.5 * input * (1 + np.tanh(sqrt_2_over_pi * (input + 0.044715 * input ** 3)))

    def backward(self, grad_output):
        x = self.input
        sqrt_2_over_pi = np.sqrt(2 / np.pi)
        tanh_term = np.tanh(sqrt_2_over_pi * (x + 0.044715 * x ** 3))
        sech_sq = 1 - tanh_term ** 2
        grad = 0.5 * (1 + tanh_term) + 0.5 * x * sech_sq * sqrt_2_over_pi * (1 + 3 * 0.044715 * x ** 2)
        return grad_output * grad


class ReLU(Layer):
    def forward(self, input):
        self.input = input
        return np.maximum(0, input)

    def backward(self, grad_output):
        relu_grad = self.input > 0
        return grad_output * relu_grad


class Dense(Layer):
    def __init__(self, input_units, output_units, learning_rate=0.1):
        self.learning_rate = learning_rate

        # He initialization: variance proportional to 2/input_units
        self.weights = np.random.randn(input_units, output_units) * np.sqrt(
            2.0 / input_units
        )
        self.biases = np.zeros(output_units)

    def forward(self, input):
        self.input = input
        return np.dot(input, self.weights) + self.biases

    def backward(self, grad_output):
        # Gradient of loss w.r.t. weights: input^T · grad_output
        grad_weights = np.dot(self.input.T, grad_output)

        # Gradient of loss w.r.t. biases: sum grad_output over batch dimension
        grad_biases = np.sum(grad_output, axis=0)

        # Gradient of loss w.r.t. input: grad_output · weights^T
        grad_input = np.dot(grad_output, self.weights.T)

        # Update parameters using gradient descent
        self.weights = self.weights - self.learning_rate * grad_weights
        self.biases = self.biases - self.learning_rate * grad_biases

        return grad_input


def softmax_crossentropy_with_logits(logits, labels):
    # Create one-hot vectors from labels
    batch_size = logits.shape[0]
    one_hot_labels = np.zeros_like(logits)
    one_hot_labels[np.arange(batch_size), labels] = 1

    # Compute softmax (with numeric stability)
    exp_logits = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    softmax_probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)

    # Compute cross-entropy loss
    loss = -np.sum(one_hot_labels * np.log(softmax_probs + 1e-9)) / batch_size

    # Gradient of cross-entropy loss w.r.t. logits
    grad = (softmax_probs - one_hot_labels) / batch_size

    return loss, grad


def softmax(logits):
    exp_logits = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    return exp_logits / np.sum(exp_logits, axis=1, keepdims=True)


def forward(network, X):
    activations = []
    input = X

    for layer in network:
        input = layer.forward(input)
        activations.append(input)

    return activations


def predict(network, X):
    """Get predictions from the network"""
    # Get the output of the last layer
    logits = forward(network, X)[-1]
    # Return the class with highest score
    probs = softmax(logits)
    return np.argmax(probs, axis=-1)


def train(network, X, y):
    """Train the network on a batch of examples"""
    # Forward pass
    activations = forward(network, X)
    logits = activations[-1]

    # Compute loss and initial gradient
    loss, grad_logits = softmax_crossentropy_with_logits(logits, y)

    # Backward pass (backpropagation)
    grad_output = grad_logits
    for i in range(len(network))[::-1]:  # Reversed order
        layer = network[i]
        grad_output = layer.backward(grad_output)

    return loss


def train_mnist_network(
    X_train, y_train, X_val, y_val, activation="leaky_relu", num_epochs=200
):
    # Select activation layer
    if activation == "sigmoid":
        act_layer = Sigmoid
    elif activation == "leaky_relu":
        act_layer = LeakyReLU
    elif activation == "gelu":
        act_layer = GeLU
    elif activation == "relu":
        act_layer = ReLU
    else:
        raise ValueError("Unsupported activation function")

    # Initialize the network
    network = [
        Dense(784, 64),
        act_layer(),
        Dense(64, 32),
        act_layer(),
        Dense(32, 10),
    ]

    print("\n======================================")
    print(f"Training Network with Activation: {activation}")
    print("======================================")
    for i, layer in enumerate(network):
        if isinstance(layer, Dense):
            print(
                f"Layer {i}: Dense ({layer.weights.shape[0]} -> {layer.weights.shape[1]})"
            )
        else:
            print(f"Layer {i}: {layer.__class__.__name__}")

    print(f"\nTraining on {len(X_train)} examples...")

    # Training loop
    for epoch in range(num_epochs):
        loss = train(network, X_train, y_train)

        train_predictions = predict(network, X_train)
        train_accuracy = np.mean(train_predictions == y_train)

        val_predictions = predict(network, X_val)
        val_accuracy = np.mean(val_predictions == y_val)

        print(
            f"Epoch {epoch+1:3d}/{num_epochs} - Loss: {loss:.4f}, Train Acc: {train_accuracy:.4f}, Val Acc: {val_accuracy:.4f}"
        )
    
    return network


if __name__ == "__main__":
    X_train, y_train, X_val, y_val, X_test, y_test = load_mnist_from_csv(
        "./mnist_train.csv", "./mnist_test.csv", val_split=0.1
    )
    
    # Run all three required activations
    train_mnist_network(X_train, y_train, X_val, y_val, activation="sigmoid", num_epochs=50)
    train_mnist_network(X_train, y_train, X_val, y_val, activation="leaky_relu", num_epochs=50)
    train_mnist_network(X_train, y_train, X_val, y_val, activation="gelu", num_epochs=50)
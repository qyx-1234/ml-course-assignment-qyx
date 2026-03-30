import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, mean_squared_error
from matplotlib.colors import ListedColormap


class MyOwnLinearRegression:
    def __init__(self, learning_rate=0.0001, n_iters=30000, penalty=None, l1_ratio=0.5, alpha=0.01):
        self.lr = learning_rate
        self.n_iters = n_iters
        self.penalty = penalty  # None, 'l1', 'l2', 'elasticnet'
        self.l1_ratio = l1_ratio
        self.alpha = alpha
        self.weights = None
        self.bias = None

    def fit(self, X, y):
        n_samples, n_features = X.shape

        # init parameters
        self.weights = np.zeros(n_features)
        self.bias = 0

        # gradient descent
        for _ in range(self.n_iters):
            y_predicted = np.dot(X, self.weights) + self.bias

            # compute gradients
            dw = (1 / n_samples) * np.dot(X.T, (y_predicted - y))
            db = (1 / n_samples) * np.sum(y_predicted - y)

            # add regularization
            if self.penalty == 'l2':
                dw += self.alpha * self.weights
            elif self.penalty == 'l1':
                dw += self.alpha * np.sign(self.weights)
            elif self.penalty == 'elasticnet':
                dw += self.alpha * (self.l1_ratio * np.sign(self.weights) + (1 - self.l1_ratio) * self.weights)

            # update parameters
            self.weights -= self.lr * dw
            self.bias -= self.lr * db

    def predict(self, X):
        y_predicted = np.dot(X, self.weights) + self.bias
        return y_predicted


class MyOwnLinearRegressionSGD:
    def __init__(self, learning_rate=0.001, n_iters=1000, penalty=None, l1_ratio=0.5, alpha=0.01):
        self.lr = learning_rate
        self.n_iters = n_iters
        self.penalty = penalty
        self.l1_ratio = l1_ratio
        self.alpha = alpha
        self.weights = None
        self.bias = None

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0

        for _ in range(self.n_iters):
            # SGD: shuffle data
            idx = np.random.permutation(n_samples)
            X_shuffled = X[idx]
            y_shuffled = y[idx]

            for i in range(n_samples):
                xi = X_shuffled[i:i+1]
                yi = y_shuffled[i:i+1]

                y_predicted = np.dot(xi, self.weights) + self.bias

                dw = (1 / n_samples) * np.dot(xi.T, (y_predicted - yi))
                db = (1 / n_samples) * np.sum(y_predicted - yi)

                if self.penalty == 'l2':
                    dw += self.alpha * self.weights
                elif self.penalty == 'l1':
                    dw += self.alpha * np.sign(self.weights)
                elif self.penalty == 'elasticnet':
                    dw += self.alpha * (self.l1_ratio * np.sign(self.weights) + (1 - self.l1_ratio) * self.weights)

                self.weights -= self.lr * dw
                self.bias -= self.lr * db

    def predict(self, X):
        return np.dot(X, self.weights) + self.bias


class LogisticRegressionGD:
    def __init__(self, learning_rate=0.001, n_iters=1000, penalty=None, l1_ratio=0.5, alpha=0.01):
        self.lr = learning_rate
        self.n_iters = n_iters
        self.penalty = penalty
        self.l1_ratio = l1_ratio
        self.alpha = alpha
        self.weights = None
        self.bias = None

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0

        for _ in range(self.n_iters):
            linear_model = np.dot(X, self.weights) + self.bias
            y_predicted = self._sigmoid(linear_model)

            dw = (1 / n_samples) * np.dot(X.T, (y_predicted - y))
            db = (1 / n_samples) * np.sum(y_predicted - y)

            if self.penalty == 'l2':
                dw += self.alpha * self.weights
            elif self.penalty == 'l1':
                dw += self.alpha * np.sign(self.weights)
            elif self.penalty == 'elasticnet':
                dw += self.alpha * (self.l1_ratio * np.sign(self.weights) + (1 - self.l1_ratio) * self.weights)

            self.weights -= self.lr * dw
            self.bias -= self.lr * db

    def predict(self, X):
        linear_model = np.dot(X, self.weights) + self.bias
        y_predicted = self._sigmoid(linear_model)
        return np.array([1 if i > 0.5 else 0 for i in y_predicted])

    def _sigmoid(self, x):
        return 1 / (1 + np.exp(-x))


class LogisticRegressionSGD:
    def __init__(self, learning_rate=0.01, n_iters=1000, penalty=None, l1_ratio=0.5, alpha=0.01):
        self.lr = learning_rate
        self.n_iters = n_iters
        self.penalty = penalty
        self.l1_ratio = l1_ratio
        self.alpha = alpha
        self.weights = None
        self.bias = None

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0

        for _ in range(self.n_iters):
            idx = np.random.permutation(n_samples)
            X_shuffled = X[idx]
            y_shuffled = y[idx]

            for i in range(n_samples):
                xi = X_shuffled[i:i+1]
                yi = y_shuffled[i:i+1]

                linear_model = np.dot(xi, self.weights) + self.bias
                y_predicted = self._sigmoid(linear_model)

                dw = (1 / n_samples) * np.dot(xi.T, (y_predicted - yi))
                db = (1 / n_samples) * np.sum(y_predicted - yi)

                if self.penalty == 'l2':
                    dw += self.alpha * self.weights
                elif self.penalty == 'l1':
                    dw += self.alpha * np.sign(self.weights)
                elif self.penalty == 'elasticnet':
                    dw += self.alpha * (self.l1_ratio * np.sign(self.weights) + (1 - self.l1_ratio) * self.weights)

                self.weights -= self.lr * dw
                self.bias -= self.lr * db

    def predict(self, X):
        linear_model = np.dot(X, self.weights) + self.bias
        y_predicted = self._sigmoid(linear_model)
        return np.array([1 if i > 0.5 else 0 for i in y_predicted])

    def _sigmoid(self, x):
        return 1 / (1 + np.exp(-x))


def run_my_own_logistic_regression():
    data = pd.read_csv("Social_Network_Ads.csv")
    X_raw = data[["Age", "EstimatedSalary"]].values
    y = data["Purchased"].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.25, random_state=0
    )
    X_train_raw, X_test_raw, _, _ = train_test_split(
        X_raw, y, test_size=0.25, random_state=0
    )

    # Train GD + L2
    model = LogisticRegressionGD(learning_rate=0.01, n_iters=1000, penalty='l2', alpha=0.01)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    print("Logistic Regression (GD + L2) Accuracy:", accuracy_score(y_test, y_pred))

    # Train SGD + L2
    model_sgd = LogisticRegressionSGD(learning_rate=0.01, n_iters=100, penalty='l2', alpha=0.01)
    model_sgd.fit(X_train, y_train)
    y_pred_sgd = model_sgd.predict(X_test)
    print("Logistic Regression (SGD + L2) Accuracy:", accuracy_score(y_test, y_pred_sgd))

    # Visualization
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    cmap = ListedColormap(("red", "green"))
    colors = ["red", "green"]

    ax = axes[0]
    X_set, y_set = X_test, y_test
    x_min, x_max = X_set[:, 0].min() - 1, X_set[:, 0].max() + 1
    y_min, y_max = X_set[:, 1].min() - 1, X_set[:, 1].max() + 1
    X1, X2 = np.meshgrid(np.linspace(x_min, x_max, 300), np.linspace(y_min, y_max, 300))
    grid = np.c_[X1.ravel(), X2.ravel()]
    Z = model.predict(grid).reshape(X1.shape)
    ax.contourf(X1, X2, Z, alpha=0.75, cmap=cmap)
    for i, label in enumerate(np.unique(y_set)):
        ax.scatter(X_set[y_set == label, 0], X_set[y_set == label, 1], color=colors[i], label=label)
    ax.set_title("Scaled Features (GD + L2)")
    ax.set_xlabel("Age (Standardized)")
    ax.set_ylabel("Estimated Salary (Standardized)")
    ax.legend()

    ax = axes[1]
    X_set, y_set = X_test_raw, y_test
    x_min, x_max = X_set[:, 0].min() - 5, X_set[:, 0].max() + 5
    y_min, y_max = X_set[:, 1].min() - 10000, X_set[:, 1].max() + 10000
    X1, X2 = np.meshgrid(np.linspace(x_min, x_max, 300), np.linspace(y_min, y_max, 300))
    grid_raw = np.c_[X1.ravel(), X2.ravel()]
    grid_scaled = scaler.transform(grid_raw)
    Z = model.predict(grid_scaled).reshape(X1.shape)
    ax.contourf(X1, X2, Z, alpha=0.75, cmap=cmap)
    for i, label in enumerate(np.unique(y_set)):
        ax.scatter(X_set[y_set == label, 0], X_set[y_set == label, 1], color=colors[i], label=label)
    ax.set_title("Original Features (GD + L2)")
    ax.set_xlabel("Age")
    ax.set_ylabel("Estimated Salary")
    ax.legend()

    plt.tight_layout()
    plt.show()


def run_my_own_linear_regression():
    dataset = pd.read_csv("Salary_Data.csv")
    X = dataset.iloc[:, :-1].values
    y = dataset.iloc[:, -1].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=1 / 3, random_state=0
    )

    # Train GD + L2
    model = MyOwnLinearRegression(penalty='l2', alpha=0.01)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    print("Linear Regression (GD + L2) MSE:", mean_squared_error(y_test, y_pred))

    # Train SGD + L2
    model_sgd = MyOwnLinearRegressionSGD(penalty='l2', alpha=0.01)
    model_sgd.fit(X_train, y_train)
    y_pred_sgd = model_sgd.predict(X_test)
    print("Linear Regression (SGD + L2) MSE:", mean_squared_error(y_test, y_pred_sgd))

    # Visualization
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))

    ax = axes[0]
    ax.scatter(X_train, y_train, color="red")
    X_line = np.linspace(X_train.min(), X_train.max(), 100).reshape(-1, 1)
    y_line = model.predict(X_line)
    ax.plot(X_line, y_line, color="blue")
    ax.set_title("Salary vs Experience (Training set, GD + L2)")
    ax.set_xlabel("Years of Experience")
    ax.set_ylabel("Salary")

    ax = axes[1]
    ax.scatter(X_test, y_test, color="red")
    ax.plot(X_line, y_line, color="blue")
    ax.set_title("Salary vs Experience (Test set, GD + L2)")
    ax.set_xlabel("Years of Experience")
    ax.set_ylabel("Salary")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    run_my_own_linear_regression()
    run_my_own_logistic_regression()
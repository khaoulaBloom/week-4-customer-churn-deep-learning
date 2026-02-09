import numpy as np
from src.activations import relu, relu_derivative, sigmoid

class NeuralNetwork:
    def __init__(self):
        np.random.seed(42)

        self.W1 = np.random.randn(4, 8) * 0.1
        self.b1 = np.zeros((1, 8))

        self.W2 = np.random.randn(8, 4) * 0.1
        self.b2 = np.zeros((1, 4))

        self.W3 = np.random.randn(4, 1) * 0.1
        self.b3 = np.zeros((1, 1))

    def forward(self, X):
        self.Z1 = X @ self.W1 + self.b1
        self.A1 = relu(self.Z1)

        self.Z2 = self.A1 @ self.W2 + self.b2
        self.A2 = relu(self.Z2)

        self.Z3 = self.A2 @ self.W3 + self.b3
        self.output = sigmoid(self.Z3)

        return self.output

    def backward(self, X, y, lr):
        dZ3 = self.output - y
        dW3 = self.A2.T @ dZ3
        db3 = dZ3.sum(axis=0, keepdims=True)

        dA2 = dZ3 @ self.W3.T
        dZ2 = dA2 * relu_derivative(self.Z2)
        dW2 = self.A1.T @ dZ2
        db2 = dZ2.sum(axis=0, keepdims=True)

        dA1 = dZ2 @ self.W2.T
        dZ1 = dA1 * relu_derivative(self.Z1)
        dW1 = X.T @ dZ1
        db1 = dZ1.sum(axis=0, keepdims=True)

        self.W3 -= lr * dW3
        self.b3 -= lr * db3
        self.W2 -= lr * dW2
        self.b2 -= lr * db2
        self.W1 -= lr * dW1
        self.b1 -= lr * db1
